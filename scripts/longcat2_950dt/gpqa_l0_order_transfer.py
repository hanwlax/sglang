"""Check frozen prefill trees and common decode orders on archived INT8/FP8 pairs."""

import argparse
import json
from pathlib import Path

import activation_slices as slices
import torch
from gpqa_block_updates import paired_capture
from gpqa_l0_order_holdout import POSITIONS, predict, prefill_window, tree_at
from gpqa_l0_reduction_orders import bf16, sum_orders
from gpqa_long_prefill import LENGTHS, digest, fixed, publish
from gpqa_route_detail import rms


def survivors(report):
    if (
        report["holdout_positions"] != POSITIONS[:-1]
        or report["channels_per_row"] != 30
    ):
        raise ValueError("unexpected holdout")
    result = {}
    for side in ("old", "new"):
        choices = [
            c["tree"]
            for c in report[side]
            if c["tested_on"][side]["fit_row_exact"]
            and c["tested_on"][side]["holdout_exact_channels"] == 570
        ]
        if len(choices) != 1:
            raise ValueError(f"{side}: expected a unique surviving prefill tree")
        result[side] = choices[0]
    return result


def decode_row(rank, key):
    row = rank["matrices"][key]
    if (
        row.shape != (30,)
        or not row.is_floating_point()
        or not torch.isfinite(row).all()
        or not torch.equal(row.double(), row.bfloat16().double())
    ):
        raise ValueError(f"TP{rank['tp']}: invalid BF16 sample at {key}")
    return row.float()


def score(tree, operands):
    partials, incoming, observed = operands
    delta = bf16(predict(tree, partials) + incoming) - observed
    exact = delta == 0
    return {
        "exact_channels": int(exact.sum()),
        "channels": exact.numel(),
        "exact_rows": int(exact.reshape(-1, 30).all(1).sum()),
        "rms": rms(delta),
    }


def measure(work, ids, label, trees, training_paths):
    pre, dec, ranks, info = paired_capture(work, ids, label)
    if ranks[0]["graph_bs"] != 8:
        raise ValueError(f"{dec}: expected TP8 graph batch 8")
    positions = list(range(len(ids) - 20, len(ids)))
    p = prefill_window(pre, digest(ids), positions)
    key = "L0_attn0.local_output"
    if any(rank["shapes"][key] != [8, 8192] for rank in ranks):
        raise ValueError(f"{dec}: different decode partial layout")
    d = (
        torch.stack([decode_row(rank, key) for rank in ranks]),
        decode_row(ranks[0], "L0_attn0.input.residual"),
        decode_row(ranks[0], "L0_moe.input.residual"),
    )
    sums = sum_orders(d[0])
    exact = (bf16(sums + d[1]) == d[2]).all(1)
    result = {
        "model_path": info["model_path"],
        "prefill": str(pre),
        "decode": str(dec),
        "reused_fit_archive": pre.resolve() in training_paths,
        "prefix_sha256": digest(ids),
        "positions": [positions[0], positions[-1]],
        "decode_position": positions[-1],
        "prefill_tree_on_prefill": {
            side: score(tree, p) for side, tree in trees.items()
        },
        "prefill_tree_on_decode": {
            side: score(tree, d) for side, tree in trees.items()
        },
        "decode_exact_trees": int(exact.sum()),
    }
    return result, exact


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--holdout", type=Path, required=True)
    args = cli.parse_args()
    report = slices.read(args.holdout)
    trees = survivors(report)
    training_paths = {Path(path).resolve() for path in report["prefills"].values()}
    history = fixed(args.work)
    for path in training_paths:
        if slices.read(path / "request.json")["input_ids"] != history:
            raise ValueError(f"{path}: fitted on another history")
    out = {"holdout": str(args.holdout), "prefill_trees": trees, "cases": {}}
    common = None
    for n in LENGTHS:
        for label in ("int8", "fp8"):
            row, exact = measure(args.work, history[:n], label, trees, training_paths)
            out["cases"][f"{label}_{n}"] = row
            print("TRANSFER", label, n, json.dumps(row, allow_nan=False), flush=True)
            common = exact if common is None else common & exact
    matches = common.nonzero().flatten().tolist()
    out["common_decode"] = {
        "count": len(matches),
        "first_8_trees": [tree_at(255, i) for i in matches[:8]],
    }
    print("COMMON_DECODE", json.dumps(out["common_decode"]))
    dest = args.holdout.with_name(args.holdout.stem + "_transfer.json")
    publish(dest, json.dumps(out, indent=2, allow_nan=False) + "\n")
    print("REPORT", dest)


if __name__ == "__main__":
    main()
