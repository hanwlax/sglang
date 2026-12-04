"""Resolve the measured L35 post-attention residual effect into three ordered swaps."""

import argparse
import hashlib
import json
import sys
import tempfile
from itertools import pairwise
from pathlib import Path
from time import monotonic

from verify_generic_l35_parallel import run_prepared_cases, save_comparison
from verify_generic_prefix_parallel import experiment_logs

BACKEND = Path(__file__).with_name("verify_generic_l35_residual.py")
ARM_STAGES = {
    "fp8_attn0": ("fp8", "int8", "int8"),
    "fp8_attn0_dense0": ("fp8", "fp8", "int8"),
}
SUBLAYERS = ("attn0", "dense0", "attn1")
SEQUENCE = ("int8_control", *ARM_STAGES, "post_attn1_residual")


def summarize(cases, prior_effects):
    effects = {}
    if any(focus.keys() != prior_effects.keys() for focus in cases.values()):
        raise ValueError(
            "Focus positions differ between the cuts and the branch report"
        )
    for position, reference in prior_effects.items():
        rows = [cases[arm][position] for arm in SEQUENCE]
        competitor = reference["fixed_competitor"]
        if any(r["fixed_competitor"] != competitor for r in rows):
            raise ValueError(f"Fixed competitor changed at {position}")
        steps = {}
        for layer, (before, after) in zip(SUBLAYERS, pairwise(rows), strict=True):
            steps[layer] = {
                "delta_probe_logit": after["probe"] - before["probe"],
                "delta_competitor_logit": after["competitor"] - before["competitor"],
                "delta_gap": after["gap"] - before["gap"],
                "rank_after": after["rank"],
            }
        expected = reference["effect_of_changing_term_to_fp8"]["post_attn1_residual"][
            "other_two_int8"
        ]
        total = sum(x["delta_gap"] for x in steps.values())
        if total != expected:
            raise ValueError(
                f"{position}: gap changes sum to {total}, archive has {expected}"
            )
        effects[position] = {
            "fixed_competitor": competitor,
            "starting_rank": rows[0]["rank"],
            "ordered_swaps": steps,
            "sum_delta_gap": total,
        }
    return effects


def run_experiment(args):
    report = args.branch_report.resolve(strict=True)
    run = (
        args.resume_dir.resolve(strict=True)
        if args.resume_dir
        else Path(tempfile.mkdtemp(prefix="l35_residual_", dir=report.parent))
    )
    command = [
        sys.executable,
        "-u",
        str(BACKEND.resolve()),
        "--branch-report",
        str(report),
        "--run-dir",
        str(run),
    ]
    start = monotonic()
    with experiment_logs(run) as (logs, lock_fd):
        scored = run_prepared_cases(
            run, command, args.devices, ARM_STAGES, "stages", logs, lock_fd
        )
        archive_bytes = report.read_bytes()
        if hashlib.sha256(archive_bytes).hexdigest() != scored["meta"]["branch_sha256"]:
            raise ValueError("The archived branch report changed during replay")
        archive = json.loads(archive_bytes)
        cases = {
            "int8_control": archive["cases"]["int8_control"],
            **scored["cases"],
            "post_attn1_residual": archive["cases"]["post_attn1_residual"],
        }
        effects = summarize(cases, archive["effects"])
        summary = {
            **scored,
            "cases": cases,
            "reused_arms": [SEQUENCE[0], SEQUENCE[-1]],
            "stage_order": SUBLAYERS,
            "mixed_arm_formats": ARM_STAGES,
            "effects": effects,
            "elapsed_s_this_invocation": round(monotonic() - start, 1),
        }
        out = save_comparison(run, summary)
        for arm, focus in cases.items():
            print("RESIDUAL_ARM", arm, json.dumps(focus), flush=True)
        for position, row in effects.items():
            print("RESIDUAL_EFFECT", position, json.dumps(row), flush=True)
        print(
            "REPORT", out, "elapsed_s", summary["elapsed_s_this_invocation"], flush=True
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--branch-report",
        required=True,
        type=Path,
        help="Completed l35_branches comparison.json",
    )
    cli.add_argument(
        "--devices",
        required=True,
        type=int,
        nargs="+",
        help="Available logical NPU ids",
    )
    cli.add_argument("--resume-dir", type=Path, help="Existing l35_residual_ directory")
    args = cli.parse_args()
    if min(args.devices) < 0 or len(set(args.devices)) != len(args.devices):
        cli.error("--devices requires distinct nonnegative NPU ids")
    try:
        run_experiment(args)
    except (OSError, RuntimeError, ValueError) as error:
        cli.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
