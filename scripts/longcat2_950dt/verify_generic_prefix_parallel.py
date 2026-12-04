"""Prepare the shared FP8 prefix once, then run independent INT8 suffixes across NPUs."""

import argparse
import fcntl
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BACKEND = Path(__file__).with_name("verify_generic_prefix_blocks.py").resolve()


def run_parallel(cli, args):
    report = args.suffix_report.resolve(strict=True)
    run = args.resume_dir or Path(
        tempfile.mkdtemp(prefix="prefix_blocks_", dir=report.parent)
    )
    run = run.resolve(strict=True)
    with (run / ".parallel.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            cli.error(f"Another parallel run is using {run}")
        devices = args.devices
        coordinator = devices[0]
        if args.resume_dir:
            saved_device = json.loads((run / "meta.json").read_text())["device"]
            if saved_device in devices:
                coordinator = saved_device

        logs = Path(tempfile.mkdtemp(prefix="logs_", dir=run))
        print("RUN", run, "DEVICES", devices, "LOGS", logs, flush=True)

        def launch(stage, device, options):
            path = logs / f"{stage}.log"
            print(f"START {stage} device={device} log={path}", flush=True)
            cmd = [
                sys.executable,
                "-u",
                str(BACKEND),
                "--suffix-report",
                str(report),
                "--device",
                str(device),
                *options,
            ]
            with path.open("w") as output:
                # Keep the run locked if the launcher exits while a child is still writing.
                status = subprocess.run(
                    cmd,
                    check=False,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    pass_fds=(lock.fileno(),),
                ).returncode
            if status:
                raise RuntimeError(
                    f"{stage} on device {device} exited {status}. See {path}"
                )
            print("DONE", stage, flush=True)

        prepare = [
            "--prepare-only",
            "--resume-dir" if args.resume_dir else "--create-dir",
            str(run),
        ]
        if args.cuts:
            prepare.extend(["--cuts", *map(str, args.cuts)])
        launch("prepare", coordinator, prepare)
        cuts = json.loads((run / "cuts.json").read_text())
        pending = [
            c for c in sorted(cuts) if not (run / f"cut_L{c:02d}.json").is_file()
        ]

        def score_on_device(device, assigned):
            for cut in assigned:
                launch(
                    f"cut_L{cut:02d}_npu{device}",
                    device,
                    ["--resume-dir", str(run), "--score-cut", str(cut)],
                )

        # Earlier cuts have longer suffixes. Start them first, one process per device.
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            futures = [
                pool.submit(score_on_device, device, pending[i :: len(devices)])
                for i, device in enumerate(devices[: len(pending)])
            ]
            for future in futures:
                future.result()
        launch("merge", coordinator, ["--resume-dir", str(run), "--merge-only"])
        for line in (logs / "merge.log").read_text().splitlines():
            if line.startswith(("CUT ", "BLOCK ", "REPORT ")):
                print(line)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--suffix-report", required=True, type=Path)
    cli.add_argument(
        "--devices",
        required=True,
        type=int,
        nargs="+",
        help="Available logical NPU ids, one or more (e.g. 0 1)",
    )
    cli.add_argument("--resume-dir", type=Path, help="Existing prefix_blocks_ run")
    cli.add_argument("--cuts", type=int, nargs="+", help="Cut layers to add")
    args = cli.parse_args()
    if min(args.devices) < 0 or len(set(args.devices)) != len(args.devices):
        cli.error("--devices requires distinct nonnegative NPU ids")
    if args.cuts and any(c < 0 or c >= 35 for c in args.cuts):
        cli.error("--cuts requires layer indices in 0..34")
    try:
        run_parallel(cli, args)
    except (OSError, RuntimeError) as error:
        cli.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
