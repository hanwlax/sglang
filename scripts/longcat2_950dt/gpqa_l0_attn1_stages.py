"""Compare L0 attn1 stage deltas within each checkpoint on matching TP ranks."""

import argparse
import json
import math
from pathlib import Path

from gpqa_block_updates import paired_capture
from gpqa_dense1_trace import local_pair
from gpqa_long_prefill import LENGTHS, digest, fixed, publish

STAGES = (
    "attn1.input",
    "self_attn.1.fused_qkv_a_proj_with_mqa",
    "attn1.q_lora",
    "attn1.k_nope",
    "self_attn.1.q_b_proj",
    "attn1.q_nope",
    "attn1.q_pe_pre",
    "attn1.k_pe_pre",
    "attn1.q_absorbed",
    "attn1.q_rope",
    "attn1.k_rope",
    "attn1.attention",
    "attn1.v_bmm",
    "self_attn.1.o_proj",
    "attn1.local_output",
)


def read_stages(work, ids, label, previous):
    pre, dec, ranks, info = paired_capture(work, ids, label)
    pos, sha = len(ids) - 1, digest(ids)
    if (
        previous["prefix_sha256"] != sha
        or previous["prefill"] != str(pre)
        or previous["decode"] != str(dec)
        or previous["input_id"] != ids[-1]
        or previous["config"]["graph_bs"] != 8
        or any(r["tp"] != i or r["graph_bs"] != 8 for i, r in enumerate(ranks))
    ):
        raise ValueError("archive does not match the prior TP_SUM experiment")
    stages = {
        key: [local_pair(pre, rank, f"L0_{key}", pos, sha) for rank in ranks]
        for key in STAGES
    }
    prior = previous["result"]["local_delta_rms_by_tp"]
    if (
        len(prior) != 8
        or any(v is None for v in prior)
        or prior != [row.get("delta_rms") for row in stages["attn1.local_output"]]
    ):
        raise ValueError(
            "expected the eight previously measured local-output RMS values"
        )
    return {
        "model_path": info["model_path"],
        "prefill": str(pre),
        "decode": str(dec),
        "stages": stages,
    }


def pooled(rows, ranks):
    if not ranks:
        return None
    # Equal 30-channel samples per TP rank. Pool squared norms before dividing.
    delta = math.sqrt(sum(rows[i]["delta_rms"] ** 2 for i in ranks) / len(ranks))
    base = math.sqrt(sum(rows[i]["prefill_rms"] ** 2 for i in ranks) / len(ranks))
    return {"delta_rms": delta, "relative_l2": delta / base if base else None}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    work = cli.parse_args().work
    history = fixed(work)
    folder = work / "fixed_decode"
    prior = {
        (r["position"], r["model"]): r
        for r in json.loads((folder / "l0_tp_sum.json").read_text())
        if r["attention"] == 1
    }
    report = []
    for n in LENGTHS:
        pos, ids = n - 1, history[:n]
        if prior[pos, "int8"]["config"] != prior[pos, "fp8"]["config"]:
            raise ValueError("INT8 and FP8 deployment settings differ")
        sides = {q: read_stages(work, ids, q, prior[pos, q]) for q in ("int8", "fp8")}
        peak = max(
            range(8),
            key=prior[pos, "fp8"]["result"]["local_delta_rms_by_tp"].__getitem__,
        )
        summary = {}
        print("ATTN1", pos, "FP8_peak_local_output_tp", peak)
        for key in STAGES:
            samples = {q: s["stages"][key] for q, s in sides.items()}
            common = [
                i
                for i in range(8)
                if all("delta_rms" in rows[i] for rows in samples.values())
            ]
            entry = {
                "ranks": common,
                "pooled": {q: pooled(rows, common) for q, rows in samples.items()},
                "peak_tp": {q: rows[peak] for q, rows in samples.items()},
            }
            summary[key] = entry
            print("STAGE", pos, key, json.dumps(entry, allow_nan=False))
        report.append(
            {
                "position": pos,
                "input_id": ids[-1],
                "prefix_sha256": digest(ids),
                "fp8_peak_tp": peak,
                "summary": summary,
                **sides,
            }
        )
    out = folder / "l0_attn1_stages.json"
    publish(out, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", out)


if __name__ == "__main__":
    main()
