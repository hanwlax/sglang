"""Check L2 dense1 down_proj before TP reduction against the captured FP8 GEMM operands."""

import argparse
import json
from fractions import Fraction
from pathlib import Path

import activation_slices as slices
import torch
from gpqa_l0_dense_wide import operand
from gpqa_l2_gate_native import endpoints, reconstruct, summarize
from gpqa_l2_up_boundary import boundary
from gpqa_l2_up_shift_interval import bf16_cell
from gpqa_long_prefill import publish
from gpqa_o_proj_reference import BLOCK


def exact_mismatches(row):
    # 128 E4M3FN products fit in an int64 when both operands are in units of 2^-9.
    q = (
        (row["codes"].view(torch.float8_e4m3fn).double() * 512)
        .long()
        .reshape(-1, BLOCK)
    )
    sx = [Fraction(v) for v in row["scales"].tolist()]
    result = []
    for b, sw in enumerate(row["weight_scales"].tolist()):
        start = b * BLOCK
        w = row["weight_codes"][start : start + BLOCK].view(torch.float8_e4m3fn)
        w = (w.double() * 512).long().reshape(BLOCK, -1, BLOCK)
        dots = (w * q).sum(-1).tolist()
        factors = [s * Fraction(v) / 512**2 for s, v in zip(sx, sw, strict=True)]
        # All denominators are powers of two. Scale the 12 block terms to one
        # denominator before taking their dot with unbounded Python integers.
        denominator = max(f.denominator for f in factors)
        weights = [f.numerator * (denominator // f.denominator) for f in factors]
        for idx, partials in enumerate(dots):
            exact = Fraction(
                sum(n * v for n, v in zip(partials, weights, strict=True)), denominator
            )
            live = row["output"][start + idx]
            lo, hi, inclusive = bf16_cell(live.item())
            if not (lo < exact < hi or (inclusive and exact in (lo, hi))):
                result.append(
                    {"tp": row["tp"], "channel": start + idx, **boundary(exact, live)}
                )
    return result


def analyze(run, baseline):
    current, paths = endpoints(run)
    old, old_paths = endpoints(baseline)
    sha = current["prefix_sha256"]
    if sha != old["prefix_sha256"] or any(
        r["l2_dense1_wide"]["position"] != 2047 for r in (current, old)
    ):
        raise ValueError(
            "expected paired position-2047 wide captures of the same history"
        )
    predictions, outputs = [], []
    report = {
        "prefix_sha256": sha,
        "run": str(run),
        "baseline": str(baseline),
        "endpoints": {},
    }
    for arm, path, prior in zip(
        ("natural", "decode_order"), paths, old_paths, strict=True
    ):
        if (
            slices.read(path / "server.json")["model_path"]
            != slices.read(prior / "server.json")["model_path"]
        ):
            raise ValueError("checkpoint differs from baseline")
        x, y = [
            operand(path, s, 2047, sha) for s in ("mlps.1.act_fn", "mlps.1.down_proj")
        ]
        if x.shape != (8, 1536) or y.shape != (8, 8192):
            raise ValueError("unexpected TP8 activation/down partial shapes")
        agreement = {
            s: torch.equal(v, operand(prior, s, 2047, sha))
            for s, v in (("mlps.1.act_fn", x), ("mlps.1.down_proj", y))
        }
        per_tp, mismatches, pred = [], [], []
        for tp in range(8):
            file = path / f"L2_down_gemm_TP{tp}.pt"
            if not file.is_file():
                raise ValueError(
                    f"{file}: restart the FP8 l0_order workers with the updated down capture"
                )
            row = torch.load(file, map_location="cpu", weights_only=True)
            if (
                (row["tp"], row["position"], row["input_hash"]) != (tp, 2047, sha)
                or not torch.equal(row["input"].double(), x[tp])
                or not torch.equal(row["output"].double(), y[tp])
            ):
                raise ValueError(f"{file}: captured GEMM disagrees with the module row")
            values, quant = reconstruct(row)
            pred.append(values)
            bad = exact_mismatches(row)
            mismatches.extend(bad)
            per_tp.append({"tp": tp, "exact_mismatches": len(bad), **quant})
        predictions.append(torch.stack(pred, dim=1).flatten(1))
        outputs.append(y.flatten())
        worst = sorted(
            mismatches,
            key=lambda d: (d["bf16_steps_to_live"], d["shift_lower_bound_ulp"]),
            reverse=True,
        )
        stats = {
            "baseline_equal": agreement,
            "checked": y.numel(),
            "exact_mismatches": len(worst),
            "multi_step": sum(d["bf16_steps_to_live"] > 1 for d in worst),
            "worst": worst[:3],
        }
        print("DOWN_EXACT", arm, json.dumps(stats), flush=True)
        report["endpoints"][arm] = {**stats, "by_tp": per_tp, "mismatches": worst}
    shifts = summarize(torch.stack(predictions), torch.stack(outputs))
    report["shift"] = shifts
    print("DOWN_SHIFT", json.dumps(shifts, allow_nan=False), flush=True)
    out = run / "down_proj_native.json"
    publish(out, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", out, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--baseline", type=Path, required=True)
    args = cli.parse_args()
    analyze(args.run, args.baseline)
