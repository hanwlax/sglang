"""Audit the FP8 and INT8 L35 dense0 up projections at the three GPQA 71 focus rows."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from time import monotonic

from verify_generic_l35_parallel import save_comparison
from verify_generic_prefix_parallel import distribute, experiment_logs, launch_stage

BACKEND = Path(__file__).with_name("verify_generic_l35_up_audit.py")
FORMATS = ("fp8", "int8")


def merge(run, report, archive_bytes):
    from verify_generic_l35_up_audit import load_audit
    from verify_generic_l35_up_reference import compare_references

    if report.read_bytes() != archive_bytes:
        raise ValueError("Gate/up report changed during the audit")
    digest = hashlib.sha256(archive_bytes).hexdigest()
    archive = json.loads(archive_bytes)
    meta = archive["meta"]
    positions = sorted(map(int, archive["effects"]))
    rows, refs = {}, {}
    for fmt in FORMATS:
        row, refs[fmt] = load_audit(run, fmt, digest)
        if (
            row["input_sha256"] != meta["history_sha256"]
            or row["norm_output_sha256"] != meta["norm"]["output_sha256"][fmt]
            or row["target_positions"] != positions
            or row["input_positions"] != [p - 1 for p in positions]
        ):
            raise ValueError(
                f"{fmt}: source history, normalized input or focus rows disagree"
            )
        rows[fmt] = row
    if rows["fp8"]["norm_output_sha256"] != rows["int8"]["norm_output_sha256"]:
        raise ValueError("FP8 and INT8 saw different full-sequence normalized input")
    cross = compare_references(refs["fp8"], refs["int8"], positions)
    return {
        "gate_up_report": str(report),
        "gate_up_report_sha256": digest,
        "target_positions": positions,
        "formats": rows,
        "local_up_output_comparison": cross,
        "prior_final_logit_effect_of_fp8_up_with_int8_gate": {
            str(p): archive["effects"][str(p)]["up_with_int8_gate"] for p in positions
        },
    }


def run_experiment(args):
    start = monotonic()
    report = args.gate_up_report.resolve(strict=True)
    archive_bytes = report.read_bytes()
    run = (
        args.resume_dir.resolve(strict=True)
        if args.resume_dir
        else Path(tempfile.mkdtemp(prefix="l35_up_audit_", dir=report.parent))
    )
    command = [
        sys.executable,
        "-u",
        str(BACKEND.resolve()),
        "--gate-up-report",
        str(report),
        "--run-dir",
        str(run),
    ]
    with experiment_logs(run) as (logs, lock_fd):
        print("RUN", run, "DEVICES", args.devices, "LOGS", logs, flush=True)

        def audit(device, fmt):
            launch_stage(command, f"up_{fmt}", device, ["--format", fmt], logs, lock_fd)

        distribute(args.devices, FORMATS, audit)
        summary = merge(run, report, archive_bytes)
        summary["elapsed_s_this_invocation"] = round(monotonic() - start, 1)
        out = save_comparison(run, summary)
        for fmt, worker in summary["formats"].items():
            reference = worker["reference"]
            for position, row in reference["by_position"].items():
                print("UP_REFERENCE", fmt, reference["mode"], position, json.dumps(row))
        for position, row in summary["local_up_output_comparison"][
            "by_position"
        ].items():
            print("UP_CROSS", position, json.dumps(row))
        print(
            "REPORT", out, "elapsed_s", summary["elapsed_s_this_invocation"], flush=True
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--gate-up-report",
        type=Path,
        required=True,
        help="Completed l35_gate_up comparison.json",
    )
    cli.add_argument(
        "--devices",
        type=int,
        nargs="+",
        required=True,
        help="One or two logical NPU ids (one process per active device)",
    )
    cli.add_argument("--resume-dir", type=Path, help="Existing l35_up_audit_ run")
    args = cli.parse_args()
    if (
        len(args.devices) > 2
        or min(args.devices) < 0
        or len(set(args.devices)) != len(args.devices)
    ):
        cli.error("--devices expects one or two distinct nonnegative NPU ids")
    try:
        run_experiment(args)
    except (OSError, RuntimeError, ValueError) as error:
        cli.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
