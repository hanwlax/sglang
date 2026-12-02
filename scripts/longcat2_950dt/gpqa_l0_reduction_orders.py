"""Check which BF16 TP sum orders fit the archived L0 attn0 residual samples."""

import argparse
import json
from pathlib import Path

import activation_slices as slices
import gpqa_fixed_decode as decode
import torch
from gpqa_l0_tp_sum import partial
from gpqa_long_prefill import digest, publish
from gpqa_route_detail import pre_row, rms


def read_run(run):
    capture = slices.read(run / "o_proj_tp8.json")
    natural = capture["groups"]["natural"]
    pre = Path(natural["prefill"])
    dec = Path(capture["decode"])
    ids = slices.read(pre / "request.json")["input_ids"]
    sha = digest(ids)
    if (len(ids), ids[-1], sha, natural["selected"]) != (
        4096,
        444,
        capture["prefix_sha256"],
        [],
    ):
        raise ValueError(f"{run}: unexpected token, prefix or intervention")
    ranks, info, tokens = decode.verify(dec, "fp8", ids)
    if (
        ranks[0]["graph_bs"] != 8
        or slices.read(pre / "server.json")["model_path"] != info["model_path"]
    ):
        raise ValueError(f"{run}: checkpoint or graph mismatch")
    pos = len(ids) - 1
    local = [partial(pre, r, "L0_attn0.local_output", pos, sha) for r in ranks]
    if any(pair is None for pair in local):
        raise ValueError(f"{run}: missing a TP partial")

    def boundary(side, stage):
        key = f"L0_{stage}.input.residual"
        value = (
            pre_row(pre, key, pos, sha)
            if side == "prefill"
            else ranks[0]["matrices"][key]
        )
        if (
            value.dtype != torch.bfloat16
            or value.shape != (30,)
            or not torch.isfinite(value).all()
        ):
            raise ValueError(f"{run}: expected 30 finite BF16 channels at {key}")
        return value.double()

    endpoints = {}
    for index, side in enumerate(("prefill", "decode")):
        shards = torch.stack([pair[index] for pair in local])
        if not torch.equal(shards, shards.bfloat16().double()):
            raise ValueError("partial sums are not exactly representable as BF16")
        endpoints[side] = (shards, boundary(side, "attn0"), boundary(side, "moe"))
    return endpoints, {
        "sha": sha,
        "model": info["model_path"],
        "tokens": tokens,
        "decode": str(dec),
        "prefill": str(pre),
    }


def bf16(x):
    return x.bfloat16().float()


def tree_splits(mask):
    # Break left/right symmetry by putting the lowest set bit on the left.
    sub = (mask - 1) & mask
    while sub:
        if sub & (mask & -mask):
            yield sub, mask ^ sub
        sub = (sub - 1) & mask


def sum_orders(shards):
    """One row per commutative, labelled binary tree. Use the same tree for all channels."""
    count = len(shards)
    sums = {1 << i: x.float()[None, :] for i, x in enumerate(shards)}
    for mask in range(1, 1 << count):
        if mask in sums:
            continue
        parts = []
        for left_mask, right_mask in tree_splits(mask):
            left, right = sums[left_mask], sums[right_mask]
            parts.append(bf16(left[:, None, :] + right).flatten(0, 1))
        sums[mask] = torch.cat(parts)
    return sums[(1 << count) - 1]


def fit(shards, incoming, observed):
    sums = sum_orders(shards)
    matches = bf16(sums + incoming.float()) == observed
    counts = matches.sum(1)
    maximum = counts.max().item()
    ideal = shards.sum(0)  # FP64 reference on the archived samples
    references = {
        "one_final_round": bf16(ideal + incoming),
        "rounded_sum_then_add": bf16(bf16(ideal).double() + incoming),
    }
    return {
        "tested_trees": len(counts),
        "exact_trees": int((counts == observed.numel()).sum()),
        "best_matching_channels": maximum,
        "channels_outside_every_tree": (~matches.any(0)).nonzero().flatten().tolist(),
        "references": {
            k: {"exact_channels": int((v == observed).sum()), "rms": rms(v - observed)}
            for k, v in references.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("old", "new"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    old, before = read_run(args.old)
    new, after = read_run(args.new)
    if (
        before["sha"] != after["sha"]
        or before["model"] != after["model"]
        or any(before[k] == after[k] for k in ("prefill", "decode"))
    ):
        raise ValueError("expected distinct captures of the same prefix and model")
    report = {"old": before, "new": after, "inputs": {}, "orders": {}}
    for side in old:
        a, b = old[side], new[side]
        result = {
            key: rms(y - x)
            for key, x, y in zip(
                ("local_partials", "incoming_residual", "observed_residual"),
                a,
                b,
                strict=True,
            )
        }
        report["inputs"][side] = result
        print("NEW_MINUS_OLD", side, json.dumps(result), flush=True)
    for name, endpoints in (("old", old), ("new", new)):
        for side, operands in endpoints.items():
            result = fit(*operands)
            report["orders"][name + "_" + side] = result
            print("ORDERS", name, side, json.dumps(result), flush=True)
    dest = args.new / f"l0_orders_vs_{args.old.resolve().name}.json"
    publish(dest, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", dest)


if __name__ == "__main__":
    main()
