"""Inspect existing NPU tasks by core, shape and interval overlap (CPU only)."""

import argparse
import csv
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

from profile_summary import column, number, union_length


def task_class(name, kind):
    if "HcclLaunchAicpuKernel" in name:
        return "hccl_launch"
    if name.lower().startswith("hcom_") or kind.lower().startswith("hcom_"):
        return "hcom_named"
    return "other_tasks"


def inspect(path, top=8):
    groups = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        keys = {key: column(headers, *aliases) for key, aliases in {
            "name": ("Name", "Op Name"), "kind": ("Type", "Task Type"),
            "duration": ("Duration(us)", "Task Duration(us)"),
            "start": ("Start Time(us)", "Task Start Time(us)"),
            "device": ("Device_id", "Device Id"),
            "core": ("Accelerator Core",), "shape": ("Input Shapes",),
            "dtype": ("Input Data Types",), "step": ("Step Id",),
        }.items()}
        if any(keys[key] is None for key in ("name", "duration", "start")):
            raise ValueError(f"Unsupported kernel CSV: {path}; headers={headers}")
        for line, row in enumerate(reader, 2):
            try:
                def value(key):
                    return row.get(keys[key], "") or ""

                device = value("device") or "file-local"
                absolute = Decimal(value("start"))
                if not absolute.is_finite() or absolute < 0:
                    raise ValueError("Invalid start time")
                group = groups.setdefault(device, {
                    "origin": absolute, "core": defaultdict(list),
                    "class": defaultdict(list), "shape": defaultdict(list), "steps": set(),
                })
                # Subtract before conversion: epoch-scale us timestamps otherwise
                # lose sub-us precision when converted directly to float.
                start = float(absolute - group["origin"])
                elapsed = number(value("duration"))
                interval = (start, start + elapsed)
                label = task_class(value("name"), value("kind"))
                group["class"][label].append(interval)
                group["core"][value("core") or "unknown"].append(interval)
                group["steps"].add(value("step"))
                if label == "other_tasks":
                    shape_key = (value("kind") or value("name"), value("core"),
                                 value("shape"), value("dtype"))
                    group["shape"][shape_key].append(elapsed)
            except (ValueError, ArithmeticError) as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
    results = []
    for device, group in groups.items():
        classes = group["class"]
        launch = classes.get("hccl_launch", [])
        others = [iv for label, intervals in classes.items() if label != "hccl_launch" for iv in intervals]
        all_tasks = launch + others
        launch_union = union_length(launch)
        launch_exclusive = max(0.0, union_length(all_tasks) - union_length(others))

        def timing(intervals):
            return {"calls": len(intervals), "sum_ms": sum(e - s for s, e in intervals) / 1000,
                    "union_ms": union_length(intervals) / 1000}

        results.append({
            "file": str(path), "device": device, "step_ids": sorted(group["steps"]),
            "core_groups": {key: timing(ivs) for key, ivs in group["core"].items()},
            "name_groups": {key: timing(ivs) for key, ivs in classes.items()},
            "hccl_launch_only_ms": launch_exclusive / 1000,
            "hccl_launch_overlap_other_ms": max(0.0, launch_union - launch_exclusive) / 1000,
            "all_task_union_ms": union_length(all_tasks) / 1000,
            "top_other_task_shapes": [
                {"type": key[0], "core": key[1], "input_shapes": key[2], "input_dtypes": key[3],
                 "calls": len(times), "sum_ms": sum(times) / 1000,
                 "mean_us": sum(times) / len(times)}
                for key, times in sorted(group["shape"].items(),
                                         key=lambda item: sum(item[1]), reverse=True)[:top]
            ],
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--devices", nargs="+", help="CSV device IDs; default all")
    parser.add_argument("--top", type=int, default=8)
    args = parser.parse_args()
    if args.top < 1:
        parser.error("--top must be positive")
    files = sorted(args.folder.rglob("kernel_details.csv"))
    if not files:
        raise SystemExit("No kernel_details.csv found")
    print("Name groups are literal name matches, not profiler Computing/Communication classes. "
          "Core labels are copied from CSV; unknown means missing metadata. "
          "Interval overlap does not determine dependencies or achievable speedup. "
          "All values cover the capture, not an individual decode step.")
    selected = 0
    for file in files:
        for result in inspect(file, args.top):
            if args.devices is None or result["device"] in args.devices:
                print(json.dumps(result, ensure_ascii=False))
                selected += 1
    if not selected:
        raise SystemExit("No matching device IDs in CSV files")


if __name__ == "__main__":
    main()
