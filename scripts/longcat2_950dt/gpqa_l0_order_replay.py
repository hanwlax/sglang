"""Replay one prefill row with the fitted decode sum before the L0 MoE boundary."""

import argparse
import json
import uuid
from pathlib import Path

import activation_slices as slices
import gpqa_fixed_decode as decode
import torch
from gpqa_l0_dense_wide import dense_report
from gpqa_l0_order_holdout import predict
from gpqa_long_prefill import LENGTHS, digest, fixed, publish
from gpqa_o_proj_downstream import distances, routing
from gpqa_route_detail import pre_row, rms

PARTIAL = "L0_attn0.local_output"
INCOMING = "L0_attn0.input.residual"
RESIDUAL = "L0_moe.input.residual"
NORM = "L0_moe.input"
BOUNDARIES = (INCOMING, RESIDUAL, NORM, *(f"L{i}_layer.output" for i in range(8)))


def wide(x):
    if x.shape != (8192,) or x.dtype != torch.bfloat16 or not torch.isfinite(x).all():
        raise ValueError("expected a full, finite BF16 hidden row")
    return x


def partials(path, key, pos, sha):
    values = []
    for tp in range(8):
        rec = torch.load(
            slices.matrix_path(path, key + ".wide", tp),
            map_location="cpu",
            weights_only=True,
        )
        if (
            rec["identity"]["input_hash"] != sha
            or rec["mode"] != "EXTEND"
            or rec["shape"] != [pos + 1, 8192]
            or rec["rows"] != [pos]
        ):
            raise ValueError(f"{path} TP{tp}: wrong attention partial")
        values.append(wide(rec["tensor"][0]))
    return torch.stack(values)


def replay(args):
    ids = fixed(args.work)[: args.tokens]
    pos, sha = len(ids) - 1, digest(ids)
    args.ids, args.tp = args.work / "prefix.json", 8
    prior = slices.read(args.transfer)
    common = prior["common_decode"]
    if (
        common["count"] != 1
        or prior["cases"][f"{args.label}_{len(ids)}"]["prefix_sha256"] != sha
    ):
        raise ValueError("expected a unique decode tree for the same fixed history")
    tree = common["first_8_trees"][0]
    out = args.work / ("l0_order_replay_" + uuid.uuid4().hex[:12])
    out.mkdir()
    print("RUN", out, flush=True)
    decode.capture(args, ids, out, lengths=(len(ids),))
    dec = Path((out / f"{args.label}-{len(ids)}.path").read_text().strip())
    ranks, info, tokens = decode.verify(dec, args.label, ids)
    if ranks[0]["graph_bs"] != 8 or any("worker_pid" not in rank for rank in ranks):
        raise ValueError(
            "restart the probe launcher with LONGCAT_CAPTURE_DENSE1_MATCH=l0_order"
        )
    dec_parts = torch.stack([wide(r["matrices"][PARTIAL + ".wide"]) for r in ranks])
    matrices = ranks[0]["matrices"]
    d = {k: wide(matrices[k + ".wide"]) for k in BOUNDARIES}

    def capture(sent=None, *, native=False):
        spec = (
            None
            if sent is None
            else {"stage": "l0_order", "prefix_sha256": sha, "outputs_by_tp": sent}
        )
        path = slices.capture(
            args,
            dense1_match=spec,
            wide_l2_dense1=args.wide_l2_dense1,
            native_l2_gate=native and bool(args.native_l2_gate),
            native_l2_down=native and bool(args.native_l2_down),
        )
        if slices.read(path / "server.json")["model_path"] != info["model_path"] or any(
            slices.read(path / f"DONE_TP{i}.json").get("worker_pid")
            != rank["worker_pid"]
            for i, rank in enumerate(ranks)
        ):
            raise ValueError("model or worker changed during replay")
        values = {k: wide(pre_row(path, k + ".wide", pos, sha)) for k in BOUNDARIES}
        return path, values

    natural, p = capture(native=True)
    x = partials(natural, PARTIAL, pos, sha)
    total = predict(tree, x.float()).bfloat16()
    expected = (total.float() + p[INCOMING].float()).bfloat16()
    sent = torch.zeros_like(x)
    sent[0] = total
    report = {
        "prefix_sha256": sha,
        "decode": str(dec),
        "natural": str(natural),
        "tokens": tokens,
        "tree": tree,
        "partial_gap_rms": rms(x.float() - dec_parts.float()),
        "incoming_gap_rms": rms(p[INCOMING].float() - d[INCOMING].float()),
        "decode_tree_error_rms": rms(
            (predict(tree, dec_parts.float()) + d[INCOMING].float()).bfloat16().float()
            - d[RESIDUAL].float()
        ),
        "arms": {},
    }
    print(
        "ENDPOINT",
        json.dumps(
            {
                k: report[k]
                for k in (
                    "partial_gap_rms",
                    "incoming_gap_rms",
                    "decode_tree_error_rms",
                )
            }
        ),
        flush=True,
    )
    for name, override in (("control", x), ("decode_order", sent)):
        path, m = capture(override, native=name == "decode_order")
        if (
            not torch.equal(
                partials(path, "L0_attn0.original_local_output", pos, sha), x
            )
            or not torch.equal(partials(path, PARTIAL, pos, sha), override)
            or not torch.equal(m[INCOMING], p[INCOMING])
        ):
            raise ValueError(f"{name}: target-row inputs or replacement differ")
        if name == "control" and any(not torch.equal(m[k], p[k]) for k in BOUNDARIES):
            raise ValueError("no-op control differs in full-width boundary rows")
        if name == "decode_order" and not torch.equal(m[RESIDUAL], expected):
            raise ValueError(
                "live residual does not reproduce the full decode-order prediction"
            )
        gaps = {
            k: distances(p[k].double(), m[k].double(), d[k].double())
            for k in BOUNDARIES
        }
        routes = {}

        def triples(key, arm_path=path):
            return (
                pre_row(natural, key, pos, sha),
                pre_row(arm_path, key, pos, sha),
                matrices[key],
            )

        for layer in range(8):
            r = routing(triples, layer)
            if name == "control" and (
                r["natural_to_matched_added"]
                or r["natural_to_matched_removed"]
                or r["route_weight_distances"]["intervention_rms"]
            ):
                raise ValueError(f"no-op L{layer} route differs")
            routes[layer] = r
        row = {"path": str(path), "full_width": gaps, "routes": routes}
        report["arms"][name] = row
        print(
            "ARM",
            name,
            json.dumps(
                {
                    k: gaps[k]
                    for k in (
                        RESIDUAL,
                        NORM,
                        "L0_layer.output",
                        "L2_layer.output",
                        "L4_layer.output",
                        "L7_layer.output",
                    )
                }
            ),
            flush=True,
        )
        if name == "decode_order":
            for layer in (2, 3, 4):
                print("ROUTE", layer, json.dumps(routes[layer]), flush=True)
    if args.wide_l2_dense1:
        paths = [
            natural,
            *(
                Path(report["arms"][name]["path"])
                for name in ("control", "decode_order")
            ),
        ]
        report["l2_dense1_wide"] = dense_report(paths, pos, sha)
        print("DENSE_WIDE", args.label, json.dumps(report["l2_dense1_wide"]))
    dest = out / "order_replay.json"
    publish(dest, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", dest)
    if args.native_l2_gate:
        from gpqa_l2_gate_native import analyze

        analyze(out, args.native_l2_gate)
    if args.native_l2_down:
        from gpqa_l2_down_native import analyze

        analyze(out, args.native_l2_down)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--transfer", type=Path, required=True)
    cli.add_argument("--label", choices=("int8", "fp8"), default="fp8")
    cli.add_argument("--tokens", type=int, choices=LENGTHS, default=4096)
    cli.add_argument("--url", default="http://127.0.0.1:10086")
    cli.add_argument("--timeout", type=int, default=3600)
    cli.add_argument(
        "--wide-l2-dense1",
        action="store_true",
        help="Capture all channels of the L2 dense1 target row during prefill replay.",
    )
    probes = cli.add_mutually_exclusive_group()
    probes.add_argument(
        "--native-l2-down",
        type=Path,
        metavar="BASELINE_RUN",
        help="Capture L2 dense1 down_proj operands and compare against a prior wide replay.",
    )
    probes.add_argument(
        "--native-l2-gate",
        type=Path,
        metavar="BASELINE_RUN",
        help="Capture actual L2 gate/up GEMM operands and compare with this prior wide FP8 replay.",
    )
    args = cli.parse_args()
    if args.native_l2_down:
        if args.label != "fp8" or args.tokens != 2048:
            cli.error("--native-l2-down requires --label fp8 --tokens 2048")
        if not (args.native_l2_down / "order_replay.json").is_file():
            cli.error("baseline run must contain order_replay.json")
        args.wide_l2_dense1 = True
    if args.native_l2_gate:
        if args.label != "fp8" or args.tokens != 2048:
            cli.error("--native-l2-gate requires --label fp8 --tokens 2048")
        if not (args.native_l2_gate / "gate_up_reference.json").is_file():
            cli.error("baseline run must contain gate_up_reference.json")
        args.wide_l2_dense1 = True
    replay(args)


if __name__ == "__main__":
    main()
