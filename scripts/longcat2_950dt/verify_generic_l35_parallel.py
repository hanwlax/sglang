"""Swap L35 merge operands on one FP8 L34 state and score all eight INT8 suffixes."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from time import monotonic

from verify_generic_prefix_parallel import distribute, experiment_logs, launch_stage

BACKEND = Path(__file__).with_name("verify_generic_l35_branches.py")
PARTS = ("post_attn1_residual", "dense1", "moe_with_identity")
LEAVE_INT8 = dict(zip(PARTS, ("leave_post_int8", "leave_dense_int8", "leave_moe_int8")))
FP8_TERMS = {
    "int8_control": (),
    "fp8_control": PARTS,
    **{p: (p,) for p in PARTS},
    **{name: tuple(p for p in PARTS if p != omit) for omit, name in LEAVE_INT8.items()},
}


def summarize(cases):
    result = {}
    for position, baseline in cases["int8_control"].items():
        rows = {arm: focus[position] for arm, focus in cases.items()}
        if any(
            r["fixed_competitor"] != baseline["fixed_competitor"] for r in rows.values()
        ):
            raise ValueError(f"Fixed competitor differs between arms at {position}")
        total = rows["fp8_control"]["gap"] - baseline["gap"]
        by_term = {}
        for part, complement in LEAVE_INT8.items():
            by_term[part] = {
                "other_two_int8": rows[part]["gap"] - baseline["gap"],
                "other_two_fp8": rows["fp8_control"]["gap"] - rows[complement]["gap"],
            }
        result[position] = {
            "fixed_competitor": baseline["fixed_competitor"],
            "all_fp8_minus_all_int8": total,
            "effect_of_changing_term_to_fp8": by_term,
            "total_minus_sum_of_single_swaps": total
            - sum(v["other_two_int8"] for v in by_term.values()),
        }
    return result


def run_prepared_cases(run, command, devices, specs, selection_key, logs, lock_fd):
    print("RUN", run, "DEVICES", devices, "LOGS", logs, flush=True)
    launch_stage(command, "prepare", devices[0], ["--prepare"], logs, lock_fd)
    meta_bytes = (run / "meta.json").read_bytes()
    metadata = json.loads(meta_bytes)
    if callable(specs):
        specs = specs(metadata)

    def score(device, arm):
        launch_stage(command, arm, device, ["--arm", arm], logs, lock_fd)

    distribute(devices, list(specs), score)
    digest = hashlib.sha256(meta_bytes).hexdigest()
    cases, case_devices = {}, {}
    for arm, selection in specs.items():
        data = json.loads((run / f"arm_{arm}.json").read_text())
        if (data["arm"], data["prepared_sha256"], tuple(data[selection_key])) != (
            arm,
            digest,
            selection,
        ):
            raise ValueError(f"{arm} does not match the prepared operands or selection")
        cases[arm], case_devices[arm] = data["focus"], data["device"]
    return {
        "meta": metadata,
        "prepared_sha256": digest,
        "devices_by_arm": case_devices,
        "cases": cases,
    }


def save_comparison(run, summary):
    with tempfile.NamedTemporaryFile("w", dir=run, delete=False) as tmp:
        json.dump(summary, tmp, allow_nan=False, indent=2)
        tmp.write("\n")
    out = run / "comparison.json"
    Path(tmp.name).replace(out)
    return out


def run_experiment(args):
    report = args.prefix_report.resolve(strict=True)
    run = (
        args.resume_dir.resolve(strict=True)
        if args.resume_dir
        else Path(tempfile.mkdtemp(prefix="l35_branches_", dir=report.parent))
    )
    devices = args.devices
    start = monotonic()
    command = [
        sys.executable,
        "-u",
        str(BACKEND.resolve()),
        "--prefix-report",
        str(report),
        "--run-dir",
        str(run),
    ]
    with experiment_logs(run) as (logs, lock_fd):
        scored = run_prepared_cases(
            run, command, devices, FP8_TERMS, "fp8_terms", logs, lock_fd
        )
        cases = scored["cases"]
        effects = summarize(cases)
        summary = {
            **scored,
            "fp8_terms": FP8_TERMS,
            "effects": effects,
            "elapsed_s_this_invocation": round(monotonic() - start, 1),
        }
        out = save_comparison(run, summary)
        for arm, focus in cases.items():
            print("L35_ARM", arm, json.dumps(focus), flush=True)
        for p, row in effects.items():
            print("L35_EFFECT", p, json.dumps(row), flush=True)
        print(
            "REPORT", out, "elapsed_s", summary["elapsed_s_this_invocation"], flush=True
        )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--prefix-report",
        required=True,
        type=Path,
        help="Completed prefix_blocks comparison.json",
    )
    cli.add_argument(
        "--devices",
        required=True,
        type=int,
        nargs="+",
        help="Available logical NPU ids",
    )
    cli.add_argument("--resume-dir", type=Path, help="Existing l35_branches_ run")
    args = cli.parse_args()
    if min(args.devices) < 0 or len(set(args.devices)) != len(args.devices):
        cli.error("--devices requires distinct nonnegative NPU ids")
    try:
        run_experiment(args)
    except (OSError, RuntimeError, ValueError) as error:
        cli.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
