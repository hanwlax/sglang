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


def offset_cell(row):
    exact = Fraction(row["exact_sum_fraction"])
    lo, hi, inclusive = bf16_cell(row["live_bf16"])
    return lo - exact, hi - exact, inclusive


def intersect(cases):
    intervals = [(name, *offset_cell(row)) for name, row in cases]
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


def training_cases(report):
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
    return cases


def heldout_cases(training, blocks):
    identity = ("prefix_sha256", "capture", "arm", "tp", "local_up", "packed_channel")
    if (
        blocks["status"] != "ok"
        or not blocks["summary"]["repeat_controls_match"]
        or any(training[k] != blocks[k] for k in identity)
        or training["full"] != blocks["full"]
    ):
        raise ValueError(
            "holdout report and training report must use the same verified capture"
        )
    singles = sorted(blocks["single"], key=lambda r: r["block"])
    prefixes = sorted(blocks["prefix"], key=lambda r: r["blocks"])
    if [r["block"] for r in singles] != list(range(64)) or [
        r["blocks"] for r in prefixes
    ] != list(range(1, 65)):
        raise ValueError("expected 64 distinct single blocks and 64 prefix lengths")
    omit63 = next(r for r in training["omissions"] if r["omitted_block"] == 63)
    for a, b in (
        (prefixes[0], singles[0]),
        (prefixes[-2], omit63),
        (prefixes[-1], training["full"]),
    ):
        if any(a[k] != b[k] for k in ("exact_sum_fraction", "live_bf16")):
            raise ValueError("overlapping masks disagree across reports")
    cases = [(f"single_{r['block']}", r) for r in singles]
    cases.extend((f"prefix_{r['blocks']}", r) for r in prefixes[1:-2])
    return cases


def score(cases, offset):
    misses = []
    for name, row in cases:
        lo, hi, inclusive = offset_cell(row)
        if not (lo < offset < hi or (inclusive and offset in (lo, hi))):
            misses.append(name)
    return {
        "offset_exact": str(offset),
        "matched": len(cases) - len(misses),
        "tested": len(cases),
        "mismatches": misses,
    }


def analyze(report):
    return intersect(training_cases(report))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--report", type=Path, required=True)
    cli.add_argument(
        "--holdout", type=Path, help="original single-block/prefix replay JSON"
    )
    args = cli.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    cases = training_cases(report)
    result = intersect(cases)
    print("SHIFT_INTERVAL", json.dumps(result, allow_nan=False))
    if args.holdout:
        if not result["compatible"]:
            cli.error("training intersection is empty; no fixed offset to test")
        fixed = Fraction(result["example_offset_exact"])
        heldout = heldout_cases(
            report, json.loads(args.holdout.read_text(encoding="utf-8"))
        )
        print("HOLDOUT_FIXED", json.dumps(score(heldout, fixed)))
        print("HOLDOUT_ZERO", json.dumps(score(heldout, Fraction(0))))
        print("JOINT_INTERVAL", json.dumps(intersect(cases + heldout), allow_nan=False))
