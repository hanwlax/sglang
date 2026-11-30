"""Print per-device NPU kernel totals without transferring green-zone traces."""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path


def normalized(value):
    return re.sub(r"[\s_]", "", value).lower()


def column(headers, *names):
    lookup = {normalized(h): h for h in headers}
    return next((lookup[normalized(n)] for n in names if normalized(n) in lookup), None)


def number(value):
    result = float(value)
    if not math.isfinite(result) or result < 0:
        raise ValueError(f"Invalid nonnegative timing/count value: {value!r}")
    return result


def union_length(intervals):
    end = None
    total = 0.0
    for start, stop in sorted(intervals):
        total += max(0.0, stop - max(start, end if end is not None else start))
        end = max(stop, end if end is not None else stop)
    return total


def summarize(path, top):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        name = column(headers, "Name", "Op Name", "OP Type")
        duration = column(headers, "Duration(us)", "Task Duration(us)")
        total_time = column(headers, "Total Time(us)")
        count = column(headers, "Count")
        device = column(headers, "Device_id", "Device Id")
        task_type = column(headers, "Type", "Task Type", "Core Type")
        start_time = column(headers, "Start Time(us)", "Task Start Time(us)")
        if not name or (not duration and not (total_time and count)):
            raise ValueError(f"Unsupported CSV schema: {path}; headers={headers}")
        groups = defaultdict(lambda: {"ops": defaultdict(lambda: [0, 0.0]), "intervals": []})
        for line, row in enumerate(reader, 2):
            try:
                group = groups[row[device] if device else "file-local"]
                op = (row[name], row.get(task_type, ""))
                elapsed = number(row[duration] if duration else row[total_time])
                calls = 1 if duration else number(row[count])
                group["ops"][op][0] += calls
                group["ops"][op][1] += elapsed
                if duration and start_time:
                    start = number(row[start_time])
                    group["intervals"].append((start, start + elapsed))
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
    results = []
    for dev, group in groups.items():
        summed = sum(v[1] for v in group["ops"].values())
        result = {"file": str(path), "device": dev, "summed_task_ms": summed / 1000,
                  "top_ops": [{"name": op[0], "type": op[1], "calls": calls,
                               "total_ms": elapsed / 1000,
                               "mean_us": elapsed / calls if calls else None,
                               "task_sum_percent": elapsed * 100 / summed if summed else 0}
                              for op, (calls, elapsed) in sorted(
                                  group["ops"].items(), key=lambda item: item[1][1], reverse=True)[:top]]}
        intervals = group["intervals"]
        if intervals:
            result["task_timeline_span_ms"] = (max(e for _, e in intervals) - min(s for s, _ in intervals)) / 1000
            result["task_interval_union_ms"] = union_length(intervals) / 1000
        results.append(result)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()
    if args.top <= 0:
        parser.error("--top must be positive")
    # Prefer individual tasks. Never combine kernel_details and aggregate stats
    # from the same capture, which would double count the same operations.
    files = sorted(args.folder.rglob("kernel_details.csv"))
    if not files:
        files = sorted(args.folder.rglob("op_statistic.csv"))
    if not files:
        raise SystemExit(f"No kernel_details.csv or op_statistic.csv under {args.folder}; "
                         "check server profiling/export logs")
    print("Task sums can overlap; they are not wall time or per-token latency. "
          "Timeline span/union cover only CSV tasks, not the complete scheduler iteration. "
          "Each file/device is reported separately; device IDs may be process-local.")
    for path in files:
        try:
            for result in summarize(path, args.top):
                print(json.dumps(result, ensure_ascii=False))
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
