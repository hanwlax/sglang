"""Trace the fixed logical row from the L3 branch merge to the L4 router input."""

import argparse
import json
from pathlib import Path

import gpqa_route_detail as detail
from gpqa_long_prefill import publish

# Only complete hidden-channel rows. TP-local attention and dense partials
# cannot be paired by matching channel indices across different owners.
STAGES = (
    "L3_layer.input",
    "L3_moe.input",
    "L3_moe.branch_with_identity",
    "L3_layer.branch",
    "L3_layer.residual",
    "L3_layer.output",
    "L4_layer.input",
    "L4_attn0.input.residual",
    "L4_moe.input.residual",
    "L4_moe.input",
)


def compare(pre, dec):
    base = detail.rms(pre)
    difference = detail.rms(dec - pre)
    return {
        "prefill_rms": base,
        "delta_rms": difference,
        "relative_l2": difference / base if base else None,
    }


def projection(terms, target):
    denom = target.dot(target).item()
    return {
        name: {
            "rms": detail.rms(value),
            "projection": value.dot(target).item() / denom if denom else None,
        }
        for name, value in terms.items()
    }


def trace(pre, dec):
    result = {"stages": {key: compare(pre[key], dec[key]) for key in STAGES}}
    delta = {key: dec[key] - pre[key] for key in STAGES}
    moe = delta["L3_moe.branch_with_identity"]
    branch = delta["L3_layer.branch"]
    residual = delta["L3_layer.residual"]
    output = delta["L3_layer.output"]
    result["L3_merge"] = projection(
        {
            "moe_with_identity": moe,
            "merged_branch_minus_moe": branch - moe,
            "residual": residual,
            "output_minus_branch_and_residual": output - branch - residual,
        },
        output,
    )
    # Preserve the error on each side; identical errors could cancel in delta.
    for name, side in (("prefill", pre), ("decode", dec)):
        result[name] = {
            "L3_merge_closure_rms": detail.rms(
                side["L3_layer.output"]
                - side["L3_layer.branch"]
                - side["L3_layer.residual"]
            ),
            "L3_to_L4_rms": detail.rms(
                side["L4_layer.input"] - side["L3_layer.output"]
            ),
            "L4_input_to_attn_residual_rms": detail.rms(
                side["L4_attn0.input.residual"] - side["L4_layer.input"]
            ),
        }
    before = delta["L4_attn0.input.residual"]
    after = delta["L4_moe.input.residual"]
    result["L4_pre_norm"] = projection(
        {
            "incoming_residual": before,
            "residual_increment_across_attn0": after - before,
        },
        after,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    ids, sha, pre, dec, ranks, emitted = detail.load_pair(args.work, args.run)
    position = len(ids) - 1
    if (position, ids[-1], ranks[0]["graph_bs"]) != (4095, 444, 8):
        raise ValueError("expected position 4095, input 444 and graph_bs=8")
    left, right = {}, {}
    for key in STAGES:
        left[key] = detail.pre_row(pre, key, position, sha).double()
        right[key] = detail.checked(ranks[0]["matrices"][key]).double()
        if left[key].shape != (30,) or right[key].shape != (30,):
            raise ValueError(f"{key}: expected matching first 30 hidden channels")
    result = trace(left, right)
    print(
        f"VERIFIED DECODE position={position} input={ids[-1]} next={emitted[1]} ranks={len(ranks)}"
    )
    print("BOUNDARIES", json.dumps(result, allow_nan=False))
    result.update(
        prefix_sha256=sha,
        position=position,
        input_id=ids[-1],
        next_id=emitted[1],
        prefill_dir=str(pre),
        decode_dir=str(dec),
        channels=30,
    )
    target = args.run / "router_upstream.json"
    publish(target, json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("REPORT", target)


if __name__ == "__main__":
    main()
