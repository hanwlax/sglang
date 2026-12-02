"""Read the archived first block at two positions for each cut checkpoint."""

import argparse
import json
from pathlib import Path

from gpqa_block_updates import FIELDS, RESIDUALS, paired_capture
from gpqa_dense1_trace import hidden, local_pair
from gpqa_long_prefill import LENGTHS, digest, fixed, publish
from gpqa_route_detail import pre_row, rms
from gpqa_router_upstream import compare, projection

RESIDUAL_KEYS = (
    "L0_layer.input",
    *(f"L0_{stage}" for stage in RESIDUALS),
    "L0_layer.output",
    "L1_layer.input",
)
# Token/head layouts at these taps are local to the attention TP rank.
ATTN_KEYS = (
    "attn0.input",
    "self_attn.0.fused_qkv_a_proj_with_mqa",
    "attn0.q_lora",
    "attn0.k_nope",
    "self_attn.0.q_b_proj",
    "attn0.q_absorbed",
    "attn0.q_rope",
    "attn0.k_rope",
    "attn0.attention",
    "attn0.v_bmm",
    "attn0.local_output",
)


def residuals(p, d, pm, dm):
    entering, attn0, dense0, attn1, output, target = [
        right - left for left, right in zip(p, d, strict=True)
    ]
    moe = dm - pm
    parts = {
        "entering_L0": entering,
        "across_attn0": attn0 - entering,
        "across_dense0": dense0 - attn0,
        "across_attn1": attn1 - dense0,
        "dense1_and_merge": output - attn1 - moe,
        "moe_with_identity": moe,
        "handoff": target - output,
    }
    return {
        "boundaries": {
            key: compare(x, y) for key, x, y in zip(RESIDUAL_KEYS, p, d, strict=True)
        },
        "terms_along_L1_input": projection(parts, target),
        "handoff_rms": {"prefill": rms(p[-1] - p[-2]), "decode": rms(d[-1] - d[-2])},
    }


def trace(work, ids, label):
    pre, dec, ranks, info = paired_capture(work, ids, label)
    rank = ranks[0]
    pos, sha = len(ids) - 1, digest(ids)
    if rank["graph_bs"] != 8:
        raise ValueError(f"{dec}: expected graph_bs=8")
    keys = (*RESIDUAL_KEYS, "L0_moe.branch_with_identity")
    p = [hidden(pre_row(pre, k, pos, sha)) for k in keys]
    d = [hidden(rank["matrices"][k]) for k in keys]
    result = residuals(p[:-1], d[:-1], p[-1], d[-1])
    result["attn0_tp0"] = {
        k: local_pair(pre, rank, "L0_" + k, pos, sha) for k in ATTN_KEYS
    }
    config = {k: info.get(k) for k in FIELDS}
    config.update(
        graph_bs=rank["graph_bs"], attention_variant=rank["attention_variant"]
    )
    return dict(
        prefill=str(pre), decode=str(dec), model=info["model_path"], **result
    ), config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    work = parser.parse_args().work
    ids = fixed(work)
    report = []
    for n in LENGTHS:
        int8, int8_config = trace(work, ids[:n], "int8")
        fp8, fp8_config = trace(work, ids[:n], "fp8")
        if int8_config != fp8_config:
            raise ValueError(f"different deployments at position {n - 1}")
        sides = {"int8": int8, "fp8": fp8}
        for label, row in sides.items():
            print(
                "L0",
                n - 1,
                label,
                json.dumps(
                    {
                        "boundary_rms": {
                            k: v["delta_rms"] for k, v in row["boundaries"].items()
                        },
                        "terms": row["terms_along_L1_input"],
                        "handoff_rms": row["handoff_rms"],
                    },
                    allow_nan=False,
                ),
            )
            print(
                "ATTN0",
                n - 1,
                label,
                json.dumps(
                    {
                        k: v.get("delta_rms", v.get("status"))
                        for k, v in row["attn0_tp0"].items()
                    },
                    allow_nan=False,
                ),
            )
        report.append(
            dict(
                position=n - 1,
                input_id=ids[n - 1],
                channels=30,
                prefix_sha256=digest(ids[:n]),
                config=int8_config,
                **sides,
            )
        )
    target = work / "fixed_decode" / "l0_origin.json"
    publish(target, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", target)


if __name__ == "__main__":
    main()
