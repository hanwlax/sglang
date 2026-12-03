"""Locate archived L2 up output mismatches relative to exact BF16 rounding boundaries."""

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import activation_slices as slices
import torch
from gpqa_l2_gate_native import endpoints, reconstruct
from gpqa_long_prefill import publish
from gpqa_o_proj_reference import BLOCK


def bf16_index(t):
    bits = t.view(torch.int16).item() & 0xFFFF
    magnitude = bits & 0x7FFF
    return -magnitude if bits & 0x8000 else magnitude


def next_bf16(t, toward):
    return torch.nextafter(t, torch.full_like(t, toward))


def boundary(total, live):
    # Start near the solution, then compare distances as exact fractions.
    # This also avoids double rounding through FP32 at an exact BF16 midpoint.
    seed = torch.tensor(float(total), dtype=torch.float64).bfloat16()
    nearby = (seed, next_bf16(seed, -math.inf), next_bf16(seed, math.inf))
    best = min(
        (v for v in nearby if math.isfinite(v.item())),
        key=lambda v: (abs(total - Fraction(v.item())), bf16_index(v) % 2),
    )
    live_value = Fraction(live.item())
    # Choose the edge of the live rounding interval facing the exact sum.
    toward = math.inf if total >= live_value else -math.inf
    neighbor = next_bf16(live, toward).item()
    if not math.isfinite(neighbor):
        raise ValueError("BF16 overflow boundary is outside this diagnostic")
    spacing = abs(Fraction(neighbor) - live_value)
    midpoint = (Fraction(neighbor) + live_value) / 2
    margin = (spacing / 2 - abs(total - live_value)) / spacing
    return {
        "exact_sum_fraction": str(total),
        "exact_sum": float(total),
        "exact_rne_bf16": best.item(),
        "live_bf16": live.item(),
        "bf16_steps_to_live": abs(bf16_index(best) - bf16_index(live)),
        "facing_midpoint": float(midpoint),
        "live_cell_margin_ulp": float(margin),  # positive inside, negative outside
        "exactly_at_midpoint": total == midpoint,
        "shift_lower_bound_ulp": float(max(0, -margin)),
    }


def block_dots(row, channel_id):
    q = row["codes"].view(torch.float8_e4m3fn).double().reshape(-1, BLOCK)
    w = row["weight_codes"][channel_id].view(torch.float8_e4m3fn).double().reshape_as(q)
    # Each finite E4M3FN code is an integer times 2^-9. Each 128-term
    # integer dot fits in int64 even with all codes at maximum magnitude.
    return ((q * 512).long() * (w * 512).long()).sum(dim=1)


def exact_terms(dots, sx, sw):
    return [
        Fraction(n, 512**2) * Fraction(a) * Fraction(b)
        for n, a, b in zip(dots.tolist(), sx.tolist(), sw.tolist(), strict=True)
    ]


def channel(row, channel_id, old_ref):
    dots = block_dots(row, channel_id)
    sx, sw = row["scales"], row["weight_scales"][channel_id // BLOCK]
    exact = sum(exact_terms(dots, sx, sw))
    live = row["output"][channel_id]
    result = boundary(exact, live)
    # Two illustrative FP32 block accumulation orders using identical operands.
    blocks = (dots.float() / 512**2) * sx * sw
    serial = torch.zeros((), dtype=torch.float32)
    for term in blocks:
        serial = serial + term
    tree = blocks
    while tree.numel() > 1:
        tree = tree[::2] + tree[1::2]  # exactly 64 blocks in this archive
    result["prior_native_reference_bf16"] = old_ref
    result["fp32_candidates"] = {}
    for name, value in (("serial", serial), ("pairwise", tree[0])):
        rounded = value.bfloat16().item()
        result["fp32_candidates"][name] = {
            "before_rounding": value.item(),
            "bf16": rounded,
            "matches_live": rounded == live.item(),
        }
    return result


def analyze(run):
    replay, paths = endpoints(run)
    prior = slices.read(run / "gate_up_native.json")["up"]
    sha = replay["prefix_sha256"]
    if replay["l2_dense1_wide"]["position"] != 2047 or prior["channels"] != 12288:
        raise ValueError("expected the position-2047 TP8 L2 gate/up capture")
    report = {"prefix_sha256": sha, "position": 2047, "endpoints": {}}
    for i, (arm, path) in enumerate(
        zip(("natural", "decode_order"), paths, strict=True)
    ):
        details = []
        for tp in range(8):
            row = torch.load(
                path / f"L2_gate_gemm_TP{tp}.pt", map_location="cpu", weights_only=True
            )
            if (row["tp"], row["position"], row["input_hash"]) != (tp, 2047, sha):
                raise ValueError(f"{arm} TP{tp}: archive identity mismatch")
            if row["input"].shape != (8192,) or row["output"].shape != (3072,):
                raise ValueError(f"{arm} TP{tp}: unexpected gate/up dimensions")
            if not torch.isfinite(row["output"]).all():
                raise ValueError(f"{arm} TP{tp}: nonfinite output")
            predictions, _ = reconstruct(row)
            # The original report used [gate | up] within each TP shard.
            up = predictions[3, 1536:]
            mismatches = (up != row["output"][1536:].double()).nonzero().flatten()
            for local in mismatches.tolist():
                entry = channel(row, 1536 + local, up[local].item())
                details.append(
                    dict(tp=tp, local_up=local, global_up=tp * 1536 + local, **entry)
                )
        expected = prior["channels"] - prior["native_both"]["exact_channels"][i]
        if len(details) != expected:
            raise ValueError(
                f"{arm}: found {len(details)} mismatches; archived report gives {expected}"
            )
        report["endpoints"][arm] = details
        print("UP_COUNT", arm, len(details), "of", prior["channels"], flush=True)
        for entry in details:
            print("UP_BOUNDARY", arm, json.dumps(entry, allow_nan=False), flush=True)
    out = run / "gate_up_native_up_boundary.json"
    publish(out, json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("REPORT", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--run", type=Path, required=True, help="completed native gate/up capture"
    )
    analyze(cli.parse_args().run)
