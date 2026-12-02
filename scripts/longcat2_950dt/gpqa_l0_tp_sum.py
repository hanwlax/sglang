"""Compare archived TP8 attention partial sums to observed L0 residual updates."""

import argparse
import json
from pathlib import Path

import activation_slices as slices
import torch
from gpqa_block_updates import FIELDS, paired_capture
from gpqa_dense1_trace import hidden
from gpqa_long_prefill import LENGTHS, digest, fixed, publish
from gpqa_route_detail import pre_row, rms
from gpqa_router_upstream import projection


def partial(pre, rank, key, pos, sha):
    path = slices.matrix_path(pre, key, rank["tp"])
    if not path.is_file() or key not in rank["matrices"]:
        return None
    data = torch.load(path, weights_only=True, map_location="cpu")
    if data["mode"] != "EXTEND" or data["identity"]["input_hash"] != sha:
        raise ValueError(f"{path}: wrong prefill provenance")
    if pos not in data["rows"]:
        return None
    if data["shape"] != [pos + 1, 8192] or rank["shapes"][key] != [8, 8192]:
        raise ValueError(f"{path}: expected TP partials on all logical rows")
    p = data["tensor"][data["rows"].index(pos)]
    d = rank["matrices"][key]
    if p.dtype != d.dtype:
        raise ValueError(f"{path}: inconsistent partial dtype")
    return hidden(p), hidden(d)


def compare_sums(pairs, before, after):
    # Both endpoints use a CPU FP64 sum of the stored rank-local output rows.
    pre_sum, dec_sum = [torch.stack(side).sum(0) for side in zip(*pairs, strict=True)]
    p_err = after[0] - (before[0] + pre_sum)
    d_err = after[1] - (before[1] + dec_sum)
    observed = after[1] - after[0]
    terms = {
        "incoming_residual": before[1] - before[0],
        "local_sum": dec_sum - pre_sum,
        "boundary_minus_reference": d_err - p_err,
    }
    # Also isolate the increment so inherited differences do not dominate attn1.
    update = observed - terms["incoming_residual"]
    update_terms = {
        key: terms[key] for key in ("local_sum", "boundary_minus_reference")
    }
    return {
        "observed_update_delta_rms": rms(update),
        "terms_along_update": projection(update_terms, update),
        "observed_residual_delta_rms": rms(observed),
        "terms": projection(terms, observed),
        "reference_error_rms": {"prefill": rms(p_err), "decode": rms(d_err)},
    }


def trace(pre, ranks, pos, sha, index):
    key = f"L0_attn{index}.local_output"
    pairs = [partial(pre, rank, key, pos, sha) for rank in ranks]
    result = {
        "local_delta_rms_by_tp": [
            None if r is None else rms(r[1] - r[0]) for r in pairs
        ]
    }
    if any(r is None for r in pairs):
        result["status"] = "missing_rank_partial"
        return result
    before = f"L0_attn{index}.input.residual"
    after = ("L0_moe.input.residual", "L0_dense1.input.residual")[index]
    endpoints = [
        (hidden(pre_row(pre, k, pos, sha)), hidden(ranks[0]["matrices"][k]))
        for k in (before, after)
    ]
    return dict(result, **compare_sums(pairs, *endpoints))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    work = cli.parse_args().work
    history = fixed(work)
    report = []
    for n in LENGTHS:
        ids = history[:n]
        sha = digest(ids)
        configs, rows = [], []
        for label in ("int8", "fp8"):
            pre, dec, ranks, info = paired_capture(work, ids, label)
            if [r["tp"] for r in ranks] != list(range(8)) or ranks[0]["graph_bs"] != 8:
                raise ValueError("expected an ordered TP8 capture at graph_bs=8")
            config = {k: info.get(k) for k in FIELDS}
            config.update(attention_variant=ranks[0]["attention_variant"], graph_bs=8)
            configs.append(config)
            for i in (0, 1):
                rows.append(
                    {
                        "position": n - 1,
                        "input_id": ids[-1],
                        "model": label,
                        "attention": i,
                        "channels": 30,
                        "prefix_sha256": sha,
                        "prefill": str(pre),
                        "decode": str(dec),
                        "config": config,
                        "result": trace(pre, ranks, n - 1, sha, i),
                    }
                )
        if configs[0] != configs[1]:
            raise ValueError("INT8/FP8 deployment mismatch")
        for row in rows:
            print(
                "TP_SUM",
                row["position"],
                row["model"],
                row["attention"],
                json.dumps(row["result"], allow_nan=False),
            )
        report.extend(rows)
    out = work / "fixed_decode" / "l0_tp_sum.json"
    publish(out, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", out)


if __name__ == "__main__":
    main()
