"""Swap L35 dense0 gate/up independently and score GPQA 71 with an INT8 down projection."""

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

BACKEND = Path(__file__).with_name("verify_generic_l35_gate_up.py")
ARM_STAGES = {"fp8_gate": ("fp8", "int8"), "fp8_up": ("int8", "fp8")}
# Both archived paths use the same norm output, INT8 down projection and suffix.
INT8_ENDPOINT = "fp8_attn0"
FP8_ENDPOINT = "fp8_front"


def summarize(cases, prior_effects):
    if set(cases) != {INT8_ENDPOINT, FP8_ENDPOINT, *ARM_STAGES} or not prior_effects:
        raise ValueError(
            "Expected the four gate/up combinations and archived focus positions"
        )
    if any(focus.keys() != prior_effects.keys() for focus in cases.values()):
        raise ValueError(
            "Focus positions disagree between the gate/up cuts and archive"
        )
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

        base, end = rows[INT8_ENDPOINT], rows[FP8_ENDPOINT]
        gate, up = rows["fp8_gate"], rows["fp8_up"]
        total = difference(end, base)
        if total != archived["front_with_int8_down"] or any(
            rows[arm]["rank"] != archived["rank_by_arm"][arm]
            for arm in (INT8_ENDPOINT, FP8_ENDPOINT)
        ):
            raise ValueError(
                f"{position}: expected the archived front-only effect and ranks"
            )

        gate_with_int8_up = difference(gate, base)
        up_with_int8_gate = difference(up, base)
        gate_with_fp8_up = difference(end, up)
        up_with_fp8_gate = difference(end, gate)
        interaction = {k: gate_with_fp8_up[k] - gate_with_int8_up[k] for k in total}
        if any(
            gate_with_int8_up[k] + up_with_int8_gate[k] + interaction[k] != total[k]
            for k in total
        ):
            raise ValueError(
                f"{position}: contrasts do not reconstruct the archived front effect"
            )
        effects[position] = {
            "fixed_competitor": competitor,
            "rank_by_arm": {arm: r["rank"] for arm, r in rows.items()},
            "whole_front": total,
            "gate_with_int8_up": gate_with_int8_up,
            "gate_with_fp8_up": gate_with_fp8_up,
            "up_with_int8_gate": up_with_int8_gate,
            "up_with_fp8_gate": up_with_fp8_gate,
            "gate_up_interaction": interaction,
        }
    return effects


def run_experiment(args):
    report = args.dense_report.resolve(strict=True)
    archive_bytes = report.read_bytes()
    dense_sha = hashlib.sha256(archive_bytes).hexdigest()
    archive = json.loads(archive_bytes)
    if archive["meta"]["norm"]["output_equal"] is not True:
        raise ValueError(
            "The archived INT8 and FP8 front controls must share the RMSNorm output"
        )
    run = (
        args.resume_dir.resolve(strict=True)
        if args.resume_dir
        else Path(tempfile.mkdtemp(prefix="l35_gate_up_", dir=report.parent))
    )
    command = [
        sys.executable,
        "-u",
        str(BACKEND.resolve()),
        "--dense-report",
        str(report),
        "--run-dir",
        str(run),
    ]
    start = monotonic()
    with experiment_logs(run) as (logs, lock_fd):
        scored = run_prepared_cases(
            run, command, args.devices, ARM_STAGES, "stages", logs, lock_fd
        )
        if (
            dense_sha != scored["meta"]["dense_sha256"]
            or archive_bytes != report.read_bytes()
        ):
            raise ValueError("Dense0 report changed during gate/up replay")
        cases = {
            INT8_ENDPOINT: archive["cases"][INT8_ENDPOINT],
            **scored["cases"],
            FP8_ENDPOINT: archive["cases"][FP8_ENDPOINT],
        }
        effects = summarize(cases, archive["effects"])
        summary = {
            **scored,
            "cases": cases,
            "reused_arms": [INT8_ENDPOINT, FP8_ENDPOINT],
            "stage_order": ["gate_proj", "up_proj"],
            "mixed_arm_formats": ARM_STAGES,
            "effects": effects,
            "elapsed_s_this_invocation": round(monotonic() - start, 1),
        }
        out = save_comparison(run, summary)
        for arm, focus in cases.items():
            print("GATE_UP_ARM", arm, json.dumps(focus), flush=True)
        for position, row in effects.items():
            print("GATE_UP_EFFECT", position, json.dumps(row), flush=True)
        print(
            "REPORT", out, "elapsed_s", summary["elapsed_s_this_invocation"], flush=True
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--dense-report",
        required=True,
        type=Path,
        help="Completed l35_dense comparison.json",
    )
    cli.add_argument(
        "--devices",
        required=True,
        type=int,
        nargs="+",
        help="One or more logical NPU ids, e.g. 0 1",
    )
    cli.add_argument("--resume-dir", type=Path, help="Existing l35_gate_up_ run")
    args = cli.parse_args()
    if min(args.devices) < 0 or len(set(args.devices)) != len(args.devices):
        cli.error("--devices requires distinct nonnegative NPU ids")
    try:
        run_experiment(args)
    except (OSError, RuntimeError, ValueError) as error:
        cli.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
