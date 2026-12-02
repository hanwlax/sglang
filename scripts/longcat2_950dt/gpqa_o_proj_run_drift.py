"""Compare two archived FP8 TP8 natural runs through the first block, on CPU."""

import argparse
import json
from pathlib import Path

import activation_slices as slices
import gpqa_fixed_decode as decode
import torch
from gpqa_block_updates import FIELDS
from gpqa_dense1_trace import hidden
from gpqa_l0_tp_sum import partial
from gpqa_long_prefill import digest, publish
from gpqa_o_proj_scale_routes import rows
from gpqa_o_proj_tp8 import check_rows
from gpqa_route_detail import pre_row, rms


def collect(run):
    capture = slices.read(run / "o_proj_tp8.json")
    group = capture["groups"]["natural"]
    pre = Path(group["prefill"])
    history = slices.read(pre / "request.json")["input_ids"]
    sha = digest(history)
    pos = len(history) - 1
    if (pos, history[-1], sha, group["selected"]) != (
        4095,
        444,
        capture["prefix_sha256"],
        [],
    ):
        raise ValueError(f"{run}: expected natural fixed-prefix prefill")
    ranks, info, tokens = decode.verify(Path(capture["decode"]), "fp8", history)
    if (
        info["model_path"] != slices.read(pre / "server.json")["model_path"]
        or ranks[0]["graph_bs"] != 8
    ):
        raise ValueError(f"{run}: unexpected checkpoint or graph bucket")
    p = rows(pre)
    d = [rank["attn1_o_proj"] for rank in ranks]
    if check_rows(p, d, p, (), sha) != group["full_local_gap_rms_by_tp"]:
        raise ValueError(f"{run}: natural O projection differs from archive")
    stages = {}

    def boundary(stage):
        key = f"L0_{stage}"
        stages[key] = (
            hidden(pre_row(pre, key, pos, sha)),
            hidden(ranks[0]["matrices"][key]),
        )

    boundary("layer.input")
    boundary("attn0.input")
    key = "L0_attn0.local_output"
    partials = [partial(pre, rank, key, pos, sha) for rank in ranks]
    if any(pair is None for pair in partials):
        raise ValueError(f"{run}: missing attn0 rank partial")
    stages[key] = tuple(torch.stack(side) for side in zip(*partials, strict=True))
    boundary("moe.input.residual")
    boundary("attn1.input.residual")
    boundary("attn1.input")
    for field in ("input", "output"):
        stages[f"L0_attn1.o_proj.{field}"] = tuple(
            torch.stack([r[field] for r in side]) for side in (p, d)
        )
    boundary("dense1.input.residual")
    boundary("layer.output")
    config = {key: info.get(key) for key in FIELDS}
    config["attention_variant"] = ranks[0]["attention_variant"]
    return stages, {
        "decode": capture["decode"],
        "prefill": str(pre),
        "sha": sha,
        "model": info["model_path"],
        "tokens": tokens,
        "config": config,
    }


def drift(old_pair, new_pair):
    tensors = (*old_pair, *new_pair)
    if any(t.shape != tensors[0].shape or t.dtype != tensors[0].dtype for t in tensors):
        raise ValueError("different sampled layout or dtype")
    op, od, np, nd = (t.double() for t in tensors)
    old_gap, new_gap = od - op, nd - np
    return {
        "sample_shape": list(op.shape),
        "new_minus_old_prefill_rms": rms(np - op),
        "new_minus_old_decode_rms": rms(nd - od),
        "old_decode_minus_prefill_rms": rms(old_gap),
        "new_decode_minus_prefill_rms": rms(new_gap),
        "change_in_decode_minus_prefill_rms": rms(new_gap - old_gap),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--old", type=Path, required=True, help="old o_proj_tp8 run")
    cli.add_argument("--new", type=Path, required=True, help="new o_proj_tp8 run")
    args = cli.parse_args()
    old, before = collect(args.old)
    new, after = collect(args.new)
    if any(before[k] != after[k] for k in ("sha", "model")) or any(
        before[k] == after[k] for k in ("prefill", "decode")
    ):
        raise ValueError("expected distinct captures of the same prefix and checkpoint")
    print(
        "CONFIG_DIFF",
        json.dumps(
            {
                k: [v, after["config"][k]]
                for k, v in before["config"].items()
                if v != after["config"][k]
            }
        ),
    )
    stages = {k: drift(pair, new[k]) for k, pair in old.items()}
    for key, result in stages.items():
        print("DRIFT", key, json.dumps(result, allow_nan=False))
    out = args.new / f"drift_vs_{args.old.resolve().name}.json"
    publish(
        out,
        json.dumps(
            {"old": before, "new": after, "stages": stages}, indent=2, allow_nan=False
        )
        + "\n",
    )
    print("REPORT", out)


if __name__ == "__main__":
    main()
