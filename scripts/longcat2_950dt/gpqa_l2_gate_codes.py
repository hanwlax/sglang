"""Locate CPU/native FP8 code differences relative to exact E4M3 decision boundaries."""

import argparse
import json
from pathlib import Path

import activation_slices as slices
import torch
from gpqa_l2_gate_native import endpoints
from gpqa_long_prefill import publish
from gpqa_o_proj_reference import BLOCK, activation_reference
from gpqa_route_detail import checked


def nearest(x, scale, multiplier):
    # Compare products in FP64. BF16 x, FP32 scale and E4M3 levels have
    # short significands; deciding a midpoint here needs no rounded division.
    levels = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).double()
    values = x.double().abs() * multiplier
    grid = scale.double() * levels
    hi = torch.searchsorted(grid, values).clamp(1, 126)
    lo = hi - 1
    mid2 = scale.double() * (levels[lo] + levels[hi])
    tie = (2 * values == mid2) & (scale > 0)
    lower = (2 * values < mid2) | (tie & (lo % 2 == 0))
    even = torch.where(lower, levels[lo], levels[hi])
    even = torch.where(scale == 0, 0.0, even)
    sign = torch.sign(x.double())
    return tie, even * sign, levels[lo] * sign, levels[hi] * sign


def inspect(row):
    x, raw, scales = row["input"], row["codes"], row["scales"]
    if (
        x.dtype != torch.bfloat16
        or raw.dtype != torch.uint8
        or x.ndim != 1
        or x.shape != raw.shape
        or x.numel() % BLOCK
        or scales.dtype != torch.float32
        or scales.shape != (x.numel() // BLOCK,)
        or row["code_dtype"] != "torch.float8_e4m3fn"
    ):
        raise ValueError("unexpected input, FP8 codes or scale layout")
    x = checked(x).reshape(-1, BLOCK)
    native = checked(raw.view(torch.float8_e4m3fn).reshape_as(x)).double()
    _, cpu, cpu_scale = activation_reference(x)
    peak = x.double().abs().amax(1, keepdim=True)
    native_scale = checked(scales[:, None])
    if (native_scale < 0).any() or ((peak > 0) & (native_scale == 0)).any():
        raise ValueError("invalid native block scale")
    changed = cpu != native
    result = {
        "channels": x.numel(),
        "changed_codes": int(changed.sum()),
        "changed_scales": int((cpu_scale != native_scale).sum()),
    }
    examples = []
    for b, c in changed.nonzero().tolist():
        examples.append(
            {
                "block": b,
                "column": c,
                "x": x[b, c].item(),
                "amax": peak[b, 0].item(),
                "cpu_code": cpu[b, c].item(),
                "native_code": native[b, c].item(),
                "cpu_scale": cpu_scale[b, 0].item(),
                "native_scale": native_scale[b, 0].item(),
            }
        )
    for name, scale, multiplier in (
        ("ideal_amax", peak, 448),
        ("cpu_scale", cpu_scale, 1),
        ("native_scale", native_scale, 1),
    ):
        tie, even, low, high = nearest(x, scale, multiplier)

        wrong = (native != even) & ~(tie & ((native == low) | (native == high)))
        cpu_wrong = (cpu != even) & ~(tie & ((cpu == low) | (cpu == high)))
        tie_pair = tie & ~wrong & ~cpu_wrong & changed
        result[name] = {
            "changed_pair_at_adjacent_midpoint": int(tie_pair.sum()),
            "changed_pair_elsewhere": int((changed & ~tie_pair).sum()),
            "native_even_at_changed_midpoint": int((tie_pair & (native == even)).sum()),
            "cpu_even_at_changed_midpoint": int((tie_pair & (cpu == even)).sum()),
            "native_off_nearest_among_changes": int((changed & wrong).sum()),
            "cpu_off_nearest_among_changes": int((changed & cpu_wrong).sum()),
            "native_off_nearest_all": int(wrong.sum()),
        }
        for entry in examples:
            b, c = entry["block"], entry["column"]
            entry[name] = {
                "midpoint_pair": bool(tie_pair[b, c]),
                "nearest_even": even[b, c].item(),
                "native_off_nearest": bool(wrong[b, c]),
            }
    return result, examples


def analyze(run):
    replay, paths = endpoints(run)
    sha = replay["prefix_sha256"]
    original = slices.read(run / "gate_up_native.json")
    if replay["l2_dense1_wide"]["position"] != 2047:
        raise ValueError("expected position 2047")
    report = {"prefix_sha256": sha, "endpoints": {}}
    for arm, path in zip(("natural", "decode_order"), paths, strict=True):
        groups = []
        # Replicated inputs can have identical operands on multiple TP ranks.
        for tp in range(8):
            row = torch.load(
                path / f"L2_gate_gemm_TP{tp}.pt", map_location="cpu", weights_only=True
            )
            if (
                row["tp"],
                row["position"],
                row["input_hash"],
                row["input"].numel(),
            ) != (tp, 2047, sha, 8192):
                raise ValueError(f"{path} TP{tp}: mismatched endpoint")
            operands = {k: row[k] for k in ("input", "codes", "scales", "code_dtype")}
            for group in groups:
                if (
                    all(
                        torch.equal(operands[k], group["operands"][k])
                        for k in ("input", "codes", "scales")
                    )
                    and operands["code_dtype"] == group["operands"]["code_dtype"]
                ):
                    break
            else:
                counts, examples = inspect(operands)
                group = {
                    "tp": [],
                    "counts": counts,
                    "examples": examples,
                    "operands": operands,
                }
                groups.append(group)
            group["tp"].append(tp)
            prior = original["operand_differences_by_tp"][str(tp)][arm]
            if any(
                group["counts"][k] != prior[k]
                for k in ("changed_codes", "changed_scales")
            ):
                raise ValueError(f"{path} TP{tp}: counts differ from native reference")
        for group in groups:
            del group["operands"]
            print("CODE_CHECK", arm, group["tp"], json.dumps(group["counts"]))
        report["endpoints"][arm] = groups
    dest = run / "gate_up_code_rounding.json"
    publish(dest, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--run", type=Path, required=True, help="completed native gate/up capture"
    )
    analyze(cli.parse_args().run)
