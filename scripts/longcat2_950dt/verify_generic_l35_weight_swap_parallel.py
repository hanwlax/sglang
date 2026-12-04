"""Propagate the L35 up effective-weight term through the fixed GPQA 71 suffix."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from time import monotonic

from verify_generic_l35_dense_parallel import difference
from verify_generic_l35_parallel import run_prepared_cases, save_comparison
from verify_generic_prefix_parallel import experiment_logs

BACKEND = Path(__file__).with_name("verify_generic_l35_weight_swap.py")
INT8_BASE = "fp8_attn0"
FP8_UP = "fp8_up"
ADD = "add_weight_to_int8"
REMOVE = "remove_weight_from_fp8"
ARMS = {ADD: ("int8", 1), REMOVE: ("fp8", -1)}


def summarize(cases, previous):
    if any(focus.keys() != previous.keys() for focus in cases.values()) or not previous:
        raise ValueError("Focus positions differ from the completed up audit")
    effects = {}
    for pos, native_effect in previous.items():
        rows = {arm: case[pos] for arm, case in cases.items()}
        base, fp = rows[INT8_BASE], rows[FP8_UP]
        if any(
            row["fixed_competitor"] != base["fixed_competitor"]
            or row["gap"] != row["probe"] - row["competitor"]
            for row in rows.values()
        ):
            raise ValueError(f"{pos}: inconsistent fixed competitor or logit gap")
        if difference(fp, base) != native_effect:
            raise ValueError(f"{pos}: native up effect differs from the archived audit")
        effects[pos] = {
            "fixed_competitor": base["fixed_competitor"],
            "native_fp8_up_minus_int8_up": native_effect,
            "add_term_minus_int8_up": difference(rows[ADD], base),
            "fp8_up_minus_remove_term": difference(fp, rows[REMOVE]),
            "fp8_up_minus_add_term": difference(fp, rows[ADD]),
            "remove_term_minus_int8_up": difference(rows[REMOVE], base),
            "rank_by_arm": {arm: row["rank"] for arm, row in rows.items()},
        }
    return effects


def run_experiment(args):
    start = monotonic()
    report = args.audit_report.resolve(strict=True)
    archive_bytes = report.read_bytes()
    audit = json.loads(archive_bytes)
    gate_path = Path(audit["gate_up_report"])
    gate_bytes = gate_path.read_bytes()
    if hashlib.sha256(gate_bytes).hexdigest() != audit["gate_up_report_sha256"]:
        raise ValueError("Gate/up controls differ from the audit")
    endpoints = json.loads(gate_bytes)["cases"]
    run = (
        args.resume_dir.resolve(strict=True)
        if args.resume_dir
        else Path(tempfile.mkdtemp(prefix="l35_weight_swap_", dir=report.parent))
    )
    command = [
        sys.executable,
        "-u",
        str(BACKEND.resolve()),
        "--audit-report",
        str(report),
        "--run-dir",
        str(run),
        "--cpu-threads",
        str(args.cpu_threads),
    ]
    with experiment_logs(run) as (logs, lock_fd):
        scored = run_prepared_cases(
            run, command, args.devices, ARMS, "stages", logs, lock_fd
        )
        if (
            scored["meta"]["audit_sha256"] != hashlib.sha256(archive_bytes).hexdigest()
            or report.read_bytes() != archive_bytes
            or gate_path.read_bytes() != gate_bytes
        ):
            raise ValueError("Input reports changed during the weight intervention")
        cases = {
            INT8_BASE: endpoints[INT8_BASE],
            ADD: scored["cases"][ADD],
            REMOVE: scored["cases"][REMOVE],
            FP8_UP: endpoints[FP8_UP],
        }
        effects = summarize(
            cases, audit["prior_final_logit_effect_of_fp8_up_with_int8_gate"]
        )
        elapsed = round(monotonic() - start, 1)
        out = save_comparison(
            run,
            {
                **scored,
                "cases": cases,
                "effects": effects,
                "reused_arms": [INT8_BASE, FP8_UP],
                "elapsed_s_this_invocation": elapsed,
            },
        )
        print("WEIGHT_TERM", json.dumps(scored["meta"]["weight_term"]))
        for arm, rows in cases.items():
            print("WEIGHT_ARM", arm, json.dumps(rows))
        for pos, effect in effects.items():
            print("WEIGHT_EFFECT", pos, json.dumps(effect))
        print("REPORT", out, "elapsed_s", elapsed, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--audit-report",
        type=Path,
        required=True,
        help="Completed l35_up_audit comparison.json",
    )
    cli.add_argument(
        "--devices",
        type=int,
        nargs="+",
        required=True,
        help="One or two logical NPU ids",
    )
    cli.add_argument(
        "--cpu-threads",
        type=int,
        default=8,
        help="Threads for the shared FP64 matrix product",
    )
    cli.add_argument(
        "--resume-dir", type=Path, help="Existing l35_weight_swap_ directory"
    )
    args = cli.parse_args()
    if (
        len(args.devices) > 2
        or min(args.devices) < 0
        or len(set(args.devices)) != len(args.devices)
    ):
        cli.error("--devices expects one or two distinct nonnegative NPU ids")
    if args.cpu_threads < 1:
        cli.error("--cpu-threads must be positive")
    try:
        run_experiment(args)
    except (OSError, ValueError, RuntimeError) as error:
        cli.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
