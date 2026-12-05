"""Prepare the shared FP8 prefix once, then run independent INT8 suffixes across NPUs."""

import argparse
import fcntl
import json
import subprocess
import sys
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from time import monotonic

BACKEND = Path(__file__).with_name("verify_generic_prefix_blocks.py").resolve()


@contextmanager
def experiment_logs(run):
    with (run / ".parallel.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another parallel run is using {run}") from error
        yield Path(tempfile.mkdtemp(prefix="logs_", dir=run)), lock.fileno()


def follow_stage(process, path, stage, device):
    """Follow the log without making a worker depend on its parent's stdout pipe."""
    recent = deque(maxlen=12)
    prefix = f"[{stage} device={device}]"
    pending = ""
    with path.open(errors="replace") as log:
        while True:
            status = process.poll()
            for line in log:
                pending += line
                if not pending.endswith("\n"):
                    continue
                line = pending.rstrip()
                pending = ""
                recent.append(line)
                text = line.lstrip()
                if text.startswith("CHECKPOINT "):
                    # The full checkpoint path remains in the per-worker log.
                    text = " ".join(text.split(maxsplit=3)[:3])
                elif not text.startswith(
                    (
                        "[STREAM",
                        "[INIT]",
                        "[RESTORE]",
                        "[PASS]",
                        "[WARN]",
                        "RESUME ",
                        "REUSE_",
                    )
                ):
                    continue
                print(f"{prefix} {text}", flush=True)
            if status is not None:
                if status:
                    if pending:
                        recent.append(pending)
                    tail = "\n".join(recent)
                    print(
                        f"FAILED {stage} device={device} exit={status} log={path}\n{tail}",
                        file=sys.stderr,
                        flush=True,
                    )
                return status
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass


def launch_stage(command, stage, device, options, logs, lock_fd, *, live=False):
    path = logs / f"{stage}.log"
    print(f"START {stage} device={device} log={path}", flush=True)
    start = monotonic()
    with path.open("w") as output:
        # Keep the run locked if the launcher exits while a child is still writing.
        args = [*command, "--device", str(device), *options]
        streams = {
            "stdout": output,
            "stderr": subprocess.STDOUT,
            "pass_fds": (lock_fd,),
        }
        if live:
            with subprocess.Popen(args, **streams) as process:
                status = follow_stage(process, path, stage, device)
        else:
            status = subprocess.run(args, check=False, **streams).returncode
    if status:
        raise RuntimeError(f"{stage} on device {device} exited {status}. See {path}")
    print(f"DONE {stage} elapsed_s={monotonic() - start:.1f}", flush=True)


launch_live_stage = partial(launch_stage, live=True)


def distribute(devices, jobs, score):
    def score_on_device(device, assigned):
        for job in assigned:
            score(device, job)

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [
            pool.submit(score_on_device, device, jobs[i :: len(devices)])
            for i, device in enumerate(devices[: len(jobs)])
        ]
        for future in futures:
            future.result()


def run_parallel(cli, args):
    report = args.suffix_report.resolve(strict=True)
    run = args.resume_dir or Path(
        tempfile.mkdtemp(prefix="prefix_blocks_", dir=report.parent)
    )
    run = run.resolve(strict=True)
    with experiment_logs(run) as (logs, lock_fd):
        devices = args.devices
        coordinator = devices[0]
        if args.resume_dir:
            saved_device = json.loads((run / "meta.json").read_text())["device"]
            if saved_device in devices:
                coordinator = saved_device

        print("RUN", run, "DEVICES", devices, "LOGS", logs, flush=True)
        command = [sys.executable, "-u", str(BACKEND), "--suffix-report", str(report)]

        def launch(stage, device, options):
            launch_stage(command, stage, device, options, logs, lock_fd)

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

        def score(device, cut):
            launch(
                f"cut_L{cut:02d}_npu{device}",
                device,
                ["--resume-dir", str(run), "--score-cut", str(cut)],
            )

        # Earlier cuts have longer suffixes. Start them first, one process per device.
        distribute(devices, pending, score)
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
