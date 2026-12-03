"""Compare FP32 normalization orders to the saved L2 gate/up E4M3 code bytes."""

import argparse
import json
from pathlib import Path

import activation_slices as slices
import torch
from gpqa_l2_gate_native import endpoints
from gpqa_long_prefill import publish
from gpqa_o_proj_reference import BLOCK, activation_reference
from gpqa_route_detail import checked


def compare(row):
    x, raw, native_scale = row["input"], row["codes"], row["scales"]
    if (
        x.dtype != torch.bfloat16
        or x.shape != (8192,)
        or raw.shape != x.shape
        or raw.dtype != torch.uint8
        or native_scale.shape != (8192 // BLOCK,)
        or native_scale.dtype != torch.float32
        or row["code_dtype"] != "torch.float8_e4m3fn"
    ):
        raise ValueError("unexpected BF16 input or FP8 code/scale layout")

    x = checked(x).float().reshape(-1, BLOCK)
    raw = raw.reshape_as(x)
    native = checked(raw.view(torch.float8_e4m3fn).float())
    _, baseline, scale = activation_reference(x)
    native_scale = checked(native_scale[:, None])
    peak = x.abs().amax(1, keepdim=True)
    if (native_scale < 0).any() or ((peak > 0) & (native_scale == 0)).any():
        raise ValueError("invalid native scale")
    # Zero blocks stay zero. Use tensor/tensor division so 448/amax and
    # 448 * reciprocal(amax) really test two different FP32 instruction orders.
    a = torch.where(peak == 0, 1.0, peak)
    s = torch.where(scale == 0, 1.0, scale)
    ns = torch.where(native_scale == 0, 1.0, native_scale)
    limit = torch.full_like(a, 448.0)
    candidates = {
        "x_div_cpu_scale": x / s,
        "x_mul_inv_cpu_scale": x * s.reciprocal(),
        "x_div_native_scale": x / ns,
        "x_mul_inv_native_scale": x * ns.reciprocal(),
        "x_mul_448_div_amax": (x * limit) / a,
        "x_div_amax_mul_448": (x / a) * limit,
        "x_mul_ratio": x * (limit / a),
        "x_mul_inv_amax_mul_448": (x * a.reciprocal()) * limit,
        "x_mul_prescaled_inv_amax": x * (a.reciprocal() * limit),
        "x_div_amax_times_inv448": x / (a * limit.reciprocal()),
    }
    counts, examples = {}, {}
    for name, norm in candidates.items():
        codes = checked(norm).clamp(-448, 448).to(torch.float8_e4m3fn)
        byte = codes.view(torch.uint8)
        mismatch = byte != raw
        if name == "x_div_cpu_scale" and not torch.equal(codes.float(), baseline):
            raise ValueError("FP32 divide path differs from the original CPU reference")
        counts[name] = int(mismatch.sum())
        for b, c in mismatch.nonzero().tolist():
            key = str(b * BLOCK + c)
            if key not in examples:
                examples[key] = {
                    "block": b,
                    "column": c,
                    "x": x[b, c].item(),
                    "amax": peak[b].item(),
                    "cpu_scale": scale[b].item(),
                    "native_scale": native_scale[b].item(),
                    "native_code_byte": raw[b, c].item(),
                    "native_value": native[b, c].item(),
                    "mismatching_candidates": {},
                }
            examples[key]["mismatching_candidates"][name] = {
                "fp32_before_cast": norm[b, c].item(),
                "code_byte": byte[b, c].item(),
                "value": codes.float()[b, c].item(),
            }
    return (
        counts,
        examples,
        int((baseline != native).sum()),
        int((scale != native_scale).sum()),
    )


def analyze(run):
    replay, paths = endpoints(run)
    sha = replay["prefix_sha256"]
    if replay["l2_dense1_wide"]["position"] != 2047:
        raise ValueError("expected wide replay at position 2047")
    prior = slices.read(run / "gate_up_native.json")["operand_differences_by_tp"]
    report = {"prefix_sha256": sha, "endpoints": {}}
    joint = None
    for arm, path in zip(("natural", "decode_order"), paths, strict=True):
        groups = []
        for tp in range(8):
            row = torch.load(
                path / f"L2_gate_gemm_TP{tp}.pt", map_location="cpu", weights_only=True
            )
            if (row["input_hash"], row["position"], row["tp"]) != (sha, 2047, tp):
                raise ValueError(f"{path} TP{tp}: different archived row")
            counts, examples, changes, scales = compare(row)
            witness = prior[str(tp)][arm]
            if (changes, scales) != (
                witness["changed_codes"],
                witness["changed_scales"],
            ):
                raise ValueError(
                    f"{arm} TP{tp}: CPU control differs from native report"
                )
            for group in groups:
                if counts == group["byte_mismatches"] and examples == group["examples"]:
                    break
            else:
                group = {"tp": [], "byte_mismatches": counts, "examples": examples}
                groups.append(group)
            group["tp"].append(tp)
            matches = {k for k, v in counts.items() if v == 0}
            joint = matches if joint is None else joint & matches
        report["endpoints"][arm] = groups
        for group in groups:
            print("FP32_ORDER", arm, group["tp"], json.dumps(group["byte_mismatches"]))
    report["joint_exact"] = sorted(joint)
    print("JOINT_EXACT", json.dumps(report["joint_exact"]))
    dest = run / "gate_up_fp32_orders.json"
    publish(dest, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", dest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--run", type=Path, required=True, help="completed native FP8 gate/up capture"
    )
    analyze(cli.parse_args().run)
