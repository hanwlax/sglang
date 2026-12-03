"""Test whether a single additive offset before BF16 RNE fits all 65 up[641] outputs."""

import argparse
import json
import math
import struct
from fractions import Fraction
from pathlib import Path


def bf16_cell(value):
    """Return the two exact rounding midpoints and whether ties round to value."""
    if not math.isfinite(value):
        raise ValueError("expected a finite BF16 output")
    packed = struct.pack(">f", value)
    bits = int.from_bytes(packed, "big")
    if bits & 0xFFFF or struct.unpack(">f", packed)[0] != value:
        raise ValueError(f"output is not representable as a finite BF16: {value}")
    center = Fraction(value)
    code = (bits >> 16) & 0x7FFF
    if code == 0:
        # The reports compare numerical outputs, treating both signed zeros equally.
        half = Fraction(1, 1 << 134)
        return -half, half, True

    def magnitude(c):
        if c == 0x7F80:
            return Fraction(1 << 128)  # virtual next level at the overflow edge
        return Fraction(struct.unpack(">f", struct.pack(">I", c << 16))[0])

    left = (magnitude(code - 1) + abs(center)) / 2
    right = (magnitude(code + 1) + abs(center)) / 2
    if value < 0:
        left, right = -right, -left
    return left, right, code % 2 == 0


def intersect(cases):
    intervals = []
    for name, row in cases:
        exact = Fraction(row["exact_sum_fraction"])
        lo, hi, inclusive = bf16_cell(row["live_bf16"])
        intervals.append((name, lo - exact, hi - exact, inclusive))
    lower = max(i[1] for i in intervals)
    upper = min(i[2] for i in intervals)

    def endpoint(value, column):
        active = [i for i in intervals if i[column] == value]
        return {
            "exact": str(value),
            "approx": float(value),
            "inclusive": all(i[3] for i in active),
            "cases": [i[0] for i in active],
        }

    lo, hi = endpoint(lower, 1), endpoint(upper, 2)
    fits = lower < upper or (lower == upper and lo["inclusive"] and hi["inclusive"])
    witness = (lower + upper) / 2 if fits else None
    return {
        "case_count": len(intervals),
        "compatible": fits,
        "lower": lo,
        "upper": hi,
        "example_offset_exact": str(witness) if fits else None,
        "example_offset_approx": float(witness) if fits else None,
    }


def analyze(report):
    summary = report["summary"]
    omitted = report["omissions"]
    if not (
        report["status"] == "ok"
        and (report["arm"], report["tp"], report["local_up"])
        == ("decode_order", 0, 641)
        and report["full"]["target_matches_archive"]
        and report["full"]["row_bytewise_mismatched_channels"] == 0
        and summary["drop63_matches_prior_prefix63"]
        and summary["full_repeat_matches_archive"]
        and summary["tested"] == 64
        and sorted(r["omitted_block"] for r in omitted) == list(range(64))
    ):
        raise ValueError("expected a complete, controlled TP0 up[641] omission report")
    cases = [("full", report["full"])]
    cases.extend((f"omit_{r['omitted_block']}", r) for r in omitted)
    return intersect(cases)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, required=True)
    args = cli.parse_args()
    result = analyze(json.loads(args.report.read_text(encoding="utf-8")))
    print("SHIFT_INTERVAL", json.dumps(result, allow_nan=False))
