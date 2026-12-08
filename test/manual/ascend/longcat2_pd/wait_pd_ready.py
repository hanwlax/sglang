#!/usr/bin/env python3
"""Wait for PD HTTP health while checking local worker processes."""
import argparse
from pathlib import Path
import time
import urllib.error
import urllib.request


def check_processes(pids):
    for pid in pids:
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
        except FileNotFoundError:
            raise RuntimeError(f"Local worker PID {pid} exited")
        state = stat.rsplit(")", 1)[1].split()[0]
        if state in ("Z", "X"):
            raise RuntimeError(f"Local worker PID {pid} exited ({state})")


def wait_ready(urls, pids, timeout, interval=2.0):
    deadline = time.monotonic() + timeout
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while True:
        check_processes(pids)
        pending = []
        for url in urls:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Readiness timeout for {', '.join(urls)}")
            try:
                with opener.open(url, timeout=min(5.0, remaining)) as response:
                    if response.status != 200:
                        pending.append(url)
            except (urllib.error.URLError, TimeoutError, OSError):
                pending.append(url)
            check_processes(pids)
        if not pending:
            print("READY " + " ".join(urls), flush=True)
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"Readiness timeout for {', '.join(pending)}")
        print("WAITING " + " ".join(pending), flush=True)
        time.sleep(min(interval, remaining))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", action="append", required=True)
    parser.add_argument("--pid", action="append", type=int, default=[])
    parser.add_argument("--timeout", type=float, default=9000)
    args = parser.parse_args()
    try:
        wait_ready(args.url, args.pid, args.timeout)
    except (RuntimeError, TimeoutError) as error:
        parser.exit(1, f"{error}\n")
