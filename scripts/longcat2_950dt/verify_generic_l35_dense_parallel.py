"""Cross the two halves of L35 dense0 and score their effects on GPQA 71."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from time import monotonic

from verify_generic_l35_parallel import run_prepared_cases, save_comparison
from verify_generic_prefix_parallel import experiment_logs

BACKEND = Path(__file__).with_name("verify_generic_l35_dense.py")
# Each triple selects RMSNorm, gate/up plus activation, and down projection.
ARM_STAGES = {
    "fp8_front": ("fp8", "fp8", "int8"),
    "fp8_down": ("fp8", "int8", "fp8"),
    "fp8_norm": ("fp8", "int8", "int8"),
}
INT8_ENDPOINT = "fp8_attn0"
FP8_ENDPOINT = "fp8_attn0_dense0"


def active_specs(meta):
    equal = meta["norm"]["output_equal"]
    if not isinstance(equal, bool):
        raise TypeError("Preparation must compare full-sequence RMSNorm outputs")
    return {
        arm: formats
        for arm, formats in ARM_STAGES.items()
        if arm != "fp8_norm" or not equal
    }


def difference(after, before):
    """Final logits for the same generic/competitor pair in both paths."""
    return {key: after[key] - before[key] for key in ("probe", "competitor", "gap")}


def summarize(cases, prior_effects, equal_norm):
    baseline_arm = INT8_ENDPOINT if equal_norm else "fp8_norm"
    if any(rows.keys() != prior_effects.keys() for rows in cases.values()):
        raise ValueError("Focus positions disagree between the dense0 cuts and archive")
    effects = {}
    for position, archived in prior_effects.items():
        rows = {arm: focus[position] for arm, focus in cases.items()}
        competitor = archived["fixed_competitor"]
        for arm, row in rows.items():
            if (
                row["fixed_competitor"] != competitor
                or row["probe"] - row["competitor"] != row["gap"]
            ):
                raise ValueError(f"{position}/{arm}: inconsistent fixed pair")
        start, end = rows[INT8_ENDPOINT], rows[FP8_ENDPOINT]
        ff_minus_ii = difference(end, start)
        expected = archived["ordered_swaps"]["dense0"]
        if (
            any(
                ff_minus_ii[k] != expected[f"delta_{k}_logit"]
                for k in ("probe", "competitor")
            )
            or ff_minus_ii["gap"] != expected["delta_gap"]
            or end["rank"] != expected["rank_after"]
        ):
            raise ValueError(f"{position}: dense0 endpoints disagree with prior effect")
        base, front, down = rows[baseline_arm], rows["fp8_front"], rows["fp8_down"]
        norm_delta = difference(base, start)
        front_given_int8_down = difference(front, base)
        down_given_int8_front = difference(down, base)
        front_given_fp8_down = difference(end, down)
        down_given_fp8_front = difference(end, front)
        interaction = {
            k: front_given_fp8_down[k] - front_given_int8_down[k] for k in ff_minus_ii
        }
        effects[position] = {
            "fixed_competitor": competitor,
            "rank_by_arm": {arm: r["rank"] for arm, r in rows.items()},
            "whole_dense0": ff_minus_ii,
            "norm_with_int8_front_down": norm_delta,
            "front_with_int8_down": front_given_int8_down,
            "front_with_fp8_down": front_given_fp8_down,
            "down_with_int8_front": down_given_int8_front,
            "down_with_fp8_front": down_given_fp8_front,
            "front_down_interaction": interaction,
        }
    return effects


def run_experiment(args):
    report = args.residual_report.resolve(strict=True)
    run = (
        args.resume_dir.resolve(strict=True)
        if args.resume_dir
        else Path(tempfile.mkdtemp(prefix="l35_dense_", dir=report.parent))
    )
    command = [
        sys.executable,
        "-u",
        str(BACKEND.resolve()),
        "--residual-report",
        str(report),
        "--run-dir",
        str(run),
    ]
    start = monotonic()
    with experiment_logs(run) as (logs, lock_fd):
        scored = run_prepared_cases(
            run, command, args.devices, active_specs, "stages", logs, lock_fd
        )
        archive_bytes = report.read_bytes()
        meta = scored["meta"]
        if hashlib.sha256(archive_bytes).hexdigest() != meta["residual_sha256"]:
            raise ValueError("Residual report changed during dense0 replay")
        archive = json.loads(archive_bytes)
        cases = {
            INT8_ENDPOINT: archive["cases"][INT8_ENDPOINT],
            **scored["cases"],
            FP8_ENDPOINT: archive["cases"][FP8_ENDPOINT],
        }
        effects = summarize(cases, archive["effects"], meta["norm"]["output_equal"])
        summary = {
            **scored,
            "cases": cases,
            "reused_arms": [INT8_ENDPOINT, FP8_ENDPOINT],
            "stage_order": ["norm", "gate_up_activation", "down"],
            "mixed_arm_formats": active_specs(meta),
            "effects": effects,
            "elapsed_s_this_invocation": round(monotonic() - start, 1),
        }
        out = save_comparison(run, summary)
        print("DENSE_NORM", json.dumps(meta["norm"]), flush=True)
        for arm, focus in cases.items():
            print("DENSE_ARM", arm, json.dumps(focus), flush=True)
        for position, row in effects.items():
            print("DENSE_EFFECT", position, json.dumps(row), flush=True)
        print(
            "REPORT", out, "elapsed_s", summary["elapsed_s_this_invocation"], flush=True
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--residual-report",
        required=True,
        type=Path,
        help="Completed l35_residual comparison.json",
    )
    cli.add_argument(
        "--devices",
        required=True,
        type=int,
        nargs="+",
        help="One or more logical NPU ids, e.g. 0 1",
    )
    cli.add_argument("--resume-dir", type=Path, help="Existing l35_dense_ run")
    args = cli.parse_args()
    if min(args.devices) < 0 or len(set(args.devices)) != len(args.devices):
        cli.error("--devices requires distinct nonnegative NPU ids")
    try:
        run_experiment(args)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        cli.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
