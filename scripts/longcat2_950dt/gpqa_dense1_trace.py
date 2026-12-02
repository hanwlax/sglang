"""Localize the archived dense1-and-merge term at the two early blocks."""

import argparse
import json
from pathlib import Path

import activation_slices as slices
import torch
from gpqa_block_updates import EARLY_LAYERS, FIELDS, paired_capture
from gpqa_long_prefill import LENGTHS, digest, fixed, publish
from gpqa_route_detail import checked, pre_row, rms
from gpqa_router_upstream import compare, projection

BOUNDARIES = (
    "layer.branch",
    "layer.residual",
    "layer.output",
    "moe.branch_with_identity",
    "dense1.input.residual",
)
LOCAL = ("dense1.input", "mlps.1.gate_up_proj", "mlps.1.act_fn", "mlps.1.down_proj")


def hidden(x):
    if x.shape != (30,) or not x.is_floating_point() or x.element_size() < 2:
        raise ValueError("expected a 30-channel floating activation row")
    return checked(x).double()


def split(side):
    branch, residual, output, moe, after_attn1 = (side[k] for k in BOUNDARIES)
    return {
        "branch_minus_moe": branch - moe,
        "residual_move": residual - after_attn1,
        "output_minus_branch_residual": output - branch - residual,
    }


def local_pair(pre, rank, key, pos, sha):
    # Column-parallel gate/activation and row-parallel down partials are local
    # to a weight shard. Only pair the same TP rank and the same logical row.
    tp = rank["tp"]
    path = slices.matrix_path(pre, key, tp)
    if not path.exists() or key not in rank["matrices"]:
        return {"status": f"no_paired_tp{tp}_row"}
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["mode"] != "EXTEND" or data["identity"]["input_hash"] != sha:
        raise ValueError(f"wrong provenance: {path}")
    if pos not in data["rows"]:
        return {"status": f"no_paired_tp{tp}_row"}
    if data["shape"][1:] != rank["shapes"][key][1:]:
        return {"status": "different_channel_layout"}
    p = data["tensor"][data["rows"].index(pos)]
    d = rank["matrices"][key]
    if min(p.element_size(), d.element_size()) < 2 or not (
        p.is_floating_point() and d.is_floating_point()
    ):
        return {"status": "encoded_activation"}
    return compare(hidden(p), hidden(d))


def trace(pre, rank, layer, pos, sha):
    prefix = f"L{layer}_"
    p = {k: hidden(pre_row(pre, prefix + k, pos, sha)) for k in BOUNDARIES}
    d = {k: hidden(rank["matrices"][prefix + k]) for k in BOUNDARIES}
    a, b = split(p), split(d)

    def parent(s):
        return (
            s["layer.output"]
            - s["dense1.input.residual"]
            - s["moe.branch_with_identity"]
        )

    target = parent(d) - parent(p)
    terms = {k: b[k] - a[k] for k in a}
    report = {
        "parent_rms": rms(target),
        "closure_rms": rms(sum(terms.values()) - target),
        "terms": projection(terms, target),
        "tp0": {k: local_pair(pre, rank, prefix + k, pos, sha) for k in LOCAL},
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    work = parser.parse_args().work
    ids = fixed(work)
    report = []
    for n in LENGTHS:
        sha = digest(ids[:n])
        configs = []
        points = []
        for label in ("int8", "fp8"):
            pre, dec, ranks, info = paired_capture(work, ids[:n], label)
            rank = ranks[0]
            config = {k: info.get(k) for k in FIELDS}
            config.update(
                graph_bs=rank["graph_bs"], attention_variant=rank["attention_variant"]
            )
            configs.append(config)
            for layer in EARLY_LAYERS:
                row = trace(pre, rank, layer, n - 1, sha)
                points.append(
                    dict(
                        position=n - 1,
                        layer=layer,
                        label=label,
                        prefix_sha256=sha,
                        model=info["model_path"],
                        prefill=str(pre),
                        decode=str(dec),
                        config=config,
                        **row,
                    )
                )
        if configs[0] != configs[1]:
            raise ValueError(f"INT8/FP8 deployment mismatch at {n - 1}")
        for row in points:
            print(
                "DENSE1",
                row["position"],
                row["label"],
                row["layer"],
                json.dumps(
                    {k: row[k] for k in ("parent_rms", "terms", "tp0")}, allow_nan=False
                ),
            )
        report.extend(points)
    target = work / "fixed_decode" / "dense1_trace.json"
    publish(target, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", target)


if __name__ == "__main__":
    main()
