"""Compare downstream responses to archived INT8 and FP8 L0 order interventions."""

import argparse
import json
from pathlib import Path

import activation_slices as slices
import torch
from gpqa_block_updates import RESIDUALS, split_update
from gpqa_dense1_trace import hidden, split as split_dense1
from gpqa_long_prefill import digest
from gpqa_route_detail import checked, pre_row, rms
from gpqa_router_upstream import projection


def expert_outputs(path, layer, pos, sha):
    def row(key):
        return pre_row(path, f"L{layer}_moe.{key}", pos, sha)

    ids, weights = row("route_ids"), checked(row("route_weights")).double()
    if (
        ids.shape != (12,)
        or ids.is_floating_point()
        or len(set(ids.tolist())) != 12
        or ids.min() < 0
        or ids.max() >= 896
        or weights.shape != ids.shape
    ):
        raise ValueError(f"L{layer}: invalid route")
    source = hidden(row("input"))
    return {
        i: (w, source if i >= 768 else hidden(row(f"expert{i}.w2")))
        for i, w in zip(ids.tolist(), weights, strict=True)
    }


def expert_split(before, after, branches, update):
    # Split the common experts' w*y product symmetrically between its endpoints.
    terms = {
        key: update.new_zeros(update.shape)
        for key in ("removed", "added", "common_weights", "common_outputs")
    }
    for i in before.keys() - after.keys():
        w, y = before[i]
        terms["removed"] -= w * y
    for i in after.keys() - before.keys():
        w, y = after[i]
        terms["added"] += w * y
    for i in sorted(before.keys() & after.keys()):
        w0, y0 = before[i]
        w1, y1 = after[i]
        terms["common_weights"] += (w1 - w0) * (y0 + y1) / 2
        terms["common_outputs"] += (y1 - y0) * (w0 + w1) / 2
    branch_delta = branches[1] - branches[0]
    terms["closure"] = branch_delta - sum(terms.values())
    return {
        "removed": sorted(before.keys() - after.keys()),
        "added": sorted(after.keys() - before.keys()),
        "endpoint_error_rms": [
            rms(branch - sum(w * y for w, y in experts.values()))
            for branch, experts in zip(branches, (before, after), strict=True)
        ],
        "branch_shift_rms": rms(branch_delta),
        "along_branch_shift": projection(terms, branch_delta),
        "along_layer_update_shift": projection(terms, update),
    }


def dense_rows(path, key, pos, sha, width=None):
    rows = []
    for tp in range(8):
        file = slices.matrix_path(path, key, tp)
        data = torch.load(file, map_location="cpu", weights_only=True)
        shape = data["shape"]
        if width is None:
            width = shape[-1]
        if (
            data["identity"]["input_hash"] != sha
            or data["mode"] != "EXTEND"
            or shape != [pos + 1, width]
            or width < 30
            or data["rows"].count(pos) != 1
        ):
            raise ValueError(f"{file}: wrong dense layout or token row")
        rows.append(hidden(data["tensor"][data["rows"].index(pos)]))
    return torch.stack(rows), width


def dense_stages(paths, layer, pos, sha, index):
    prefix = f"L{layer}_"
    mlp = f"mlps.{index}."
    stages = {}
    widths = {}
    for stage, width in (
        (f"dense{index}.input", 8192),
        (mlp + "gate_up_proj", None),
        (mlp + "act_fn", None),
        (mlp + "down_proj", 8192),
    ):
        p, width = dense_rows(paths[0], prefix + stage, pos, sha, width)
        m, _ = dense_rows(paths[1], prefix + stage, pos, sha, width)
        widths[stage] = width
        if stage.endswith(".input"):
            if any(not torch.equal(x, x[:1].expand_as(x)) for x in (p, m)):
                raise ValueError(f"{stage}: expected replicated sampled input")
            p, m = p[:1], m[:1]
        if stage.endswith(".down_proj"):
            for path, value in zip(paths, (p, m), strict=True):
                output, _ = dense_rows(
                    path, prefix + f"dense{index}.output", pos, sha, 8192
                )
                if not torch.equal(value, output):
                    raise ValueError(
                        f"{path}: down projection differs from local dense output"
                    )
        base = rms(p)
        shift = rms(m - p)
        stages[stage] = {
            "natural_rms": base,
            "shift_rms": shift,
            "relative_l2": shift / base if base else None,
        }
    if widths[mlp + "gate_up_proj"] != 2 * widths[mlp + "act_fn"]:
        raise ValueError(
            f"L{layer} dense{index}: inconsistent gate/up and activation widths"
        )
    return stages


def dense_response(before, after, paths, layer, pos, sha, index):
    key = f"L{layer}_dense{index}.output"
    p, m = (dense_rows(path, key, pos, sha, 8192)[0] for path in paths)
    shifts = m - p

    summed = shifts.sum(0)
    delta = {k: after[k] - before[k] for k in before}
    if index == 0:
        parent = delta["attn1.input.residual"] - delta["moe.input.residual"]
        terms = {"local_sum": summed, "boundary_minus_local_sum": parent - summed}
    else:
        observed = split_dense1(delta)
        parent = (
            delta["layer.output"]
            - delta["dense1.input.residual"]
            - delta["moe.branch_with_identity"]
        )
        terms = {
            "local_sum": summed,
            "branch_minus_moe_minus_local_sum": observed["branch_minus_moe"] - summed,
            "residual_move": observed["residual_move"],
            "output_minus_branch_residual": observed["output_minus_branch_residual"],
        }
    return {
        "channels": 30,
        "partial_shift_rms_by_tp": [rms(x) for x in shifts],
        "parent_shift_rms": rms(parent),
        "closure_rms": rms(sum(terms.values()) - parent),
        "along_parent_shift": projection(terms, parent),
        "along_layer_update_shift": projection(
            terms, delta["layer.output"] - delta["layer.input"]
        ),
    }


def summarize(report, label, experts=False, dense=False, stages_requested=False):
    p = Path(report["natural"])
    arm = report["arms"]["decode_order"]
    m = Path(arm["path"])
    ids = slices.read(p / "request.json")["input_ids"]
    sha = digest(ids)
    if (
        sha != report["prefix_sha256"]
        or slices.read(m / "request.json")["input_ids"] != ids
        or not Path(report["decode"]).name.startswith(f"lcdecode-{label}-")
    ):
        raise ValueError(f"{label}: inconsistent replay identity")
    widths = arm["full_width"]
    residual = widths["L0_moe.input.residual"]
    seed = residual["intervention_rms"]
    if (
        seed <= 0
        or residual["matched_gap_rms"] != 0
        or any(
            report[k] != 0
            for k in ("partial_gap_rms", "incoming_gap_rms", "decode_tree_error_rms")
        )
    ):
        raise ValueError(f"{label}: L0 intervention did not isolate the residual")
    for layer in range(8):
        key = f"L{layer}_layer.output"
        out = widths[key]
        route = arm["routes"][str(layer)]
        print(
            "LAYER",
            label,
            layer,
            json.dumps(
                {
                    "output_shift_over_L0_residual_shift": out["intervention_rms"]
                    / seed,
                    "remaining_output_gap_ratio": out["remaining_ratio"],
                    "removed": route["natural_to_matched_removed"],
                    "added": route["natural_to_matched_added"],
                    "remaining_weight_gap_ratio": route["route_weight_distances"][
                        "remaining_ratio"
                    ],
                }
            ),
        )
        if layer not in (1, 2, 7):
            continue
        stages = ("layer.input", "layer.output", "moe.branch_with_identity", *RESIDUALS)
        if dense and layer in (1, 2):
            stages += ("layer.branch", "layer.residual")
        before, after = (
            {
                k: hidden(pre_row(path, f"L{layer}_{k}", len(ids) - 1, sha))
                for k in stages
            }
            for path in (p, m)
        )
        terms = split_update(before, after)
        print(
            "SAMPLED",
            label,
            layer,
            json.dumps(
                {
                    "channels": 30,
                    "incoming_shift_rms": rms(
                        after["layer.input"] - before["layer.input"]
                    ),
                    "terms_along_update_shift": {
                        k: {"shift_rms": t["delta_rms"], "projection": t["projection"]}
                        for k, t in terms.items()
                    },
                }
            ),
        )
        if dense and layer in (1, 2):
            for index in (0, 1):
                row = dense_response(
                    before, after, (p, m), layer, len(ids) - 1, sha, index
                )
                print("DENSE_SPLIT", label, layer, index, json.dumps(row))
        if stages_requested and layer in (1, 2):
            for index in (0, 1):
                row = dense_stages((p, m), layer, len(ids) - 1, sha, index)
                print("DENSE_STAGES", label, layer, index, json.dumps(row))
        if experts and layer in (2, 7):
            update = (after["layer.output"] - after["layer.input"]) - (
                before["layer.output"] - before["layer.input"]
            )
            split = expert_split(
                expert_outputs(p, layer, len(ids) - 1, sha),
                expert_outputs(m, layer, len(ids) - 1, sha),
                (before["moe.branch_with_identity"], after["moe.branch_with_identity"]),
                update,
            )
            if (
                split["removed"] != route["natural_to_matched_removed"]
                or split["added"] != route["natural_to_matched_added"]
            ):
                raise ValueError(f"L{layer}: expert rows disagree with replay report")
            print("EXPERT_SPLIT", label, layer, json.dumps(split))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for label in ("int8", "fp8"):
        cli.add_argument(
            f"--{label}", type=Path, required=True, help="replay run directory"
        )
    cli.add_argument(
        "--experts", action="store_true", help="Decompose sampled L2/L7 MoE shifts"
    )
    cli.add_argument(
        "--dense",
        action="store_true",
        help="Compare TP8 dense output partials with L1/L2 boundaries",
    )
    cli.add_argument(
        "--dense-stages",
        action="store_true",
        help="Trace the sampled L1/L2 dense input, gate/up, SiLU product and down projection in the two prefills",
    )
    args = cli.parse_args()
    reports = {
        k: slices.read(getattr(args, k) / "order_replay.json") for k in ("int8", "fp8")
    }
    if any(reports["int8"][k] != reports["fp8"][k] for k in ("prefix_sha256", "tree")):
        raise ValueError("expected identical token history and intervention tree")
    for label, report in reports.items():
        summarize(report, label, args.experts, args.dense, args.dense_stages)


if __name__ == "__main__":
    main()
