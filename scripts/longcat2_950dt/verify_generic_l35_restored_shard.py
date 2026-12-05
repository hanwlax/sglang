"""Compare restoring all of shard 108 vs only L35 up on the fixed GPQA #71 history."""

import argparse
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from time import monotonic

from audit_longcat_fp8_shards import MANIFEST, hash_file, identity
from checkpoint_checksums import read_sha256sums
from generic_l35_shard_views import factorial_effects, make_late_layer_view
from verify_generic_l35_branches import file_sha, read_json
from verify_generic_l35_published_up import REFERENCE
from verify_generic_l35_release_replay import INDEX, repeat_window, score_model
from verify_generic_o_proj_38l import HISTORY_SHA, load_history, save
from verify_generic_prefix_parallel import distribute, experiment_logs, launch_stage
from verify_generic_readout import PAIRS

ENDPOINTS = ("up_only", "restored_108")
LAYER_ARMS = ("restored_L35", "restored_L36")


def select_start(keys):
    layers = Counter()
    for key in keys:
        match = re.fullmatch(r"model\.layers\.(\d+)\..+", key)
        layers[match[1] if match else "outside_layers"] += 1
    start = 35 if all(layer in {"35", "36", "37"} for layer in layers) else 0
    return start, dict(sorted(layers.items()))


def current_version(record, expected):
    path = Path(record["path"])
    if record["sha256"] != expected:
        raise ValueError(f"{path}: audit and expected digest differ")
    version = list(identity(path.stat()))
    if record["identity"] != version:
        print("REHASH", path, flush=True)
        result = hash_file(path, expected)
        if result["status"] != "match":
            raise ValueError(f"{path}: {result}")
        version = list(result["identity"])
    return version


def prepare(diff_path):
    diff = read_json(diff_path)
    manifest = read_json(Path(diff["view_manifest"]), diff["view_manifest_sha256"])
    prior_path = Path(manifest["replay_report"])
    prior = read_json(prior_path, manifest["replay_sha256"])
    meta = prior["meta"].copy()
    ref = read_json(REFERENCE)
    name = ref["shard_name"]
    expected, _ = read_sha256sums(MANIFEST)
    changes = diff["changed_tensors"]
    if (
        not changes
        or diff["summary"]["changed_tensor_count"] != len(changes)
        or diff["summary"]["status"] != "tensor_differences"
        or not diff["summary"]["header_equal"]
        or diff["summary"]["changed_layout_count"] != 0
        or diff["reference_revision"] != ref["revision"]
        or meta["reference_revision"] != ref["revision"]
        or meta["history_sha256"] != HISTORY_SHA
        or ref["tensor_key"] != meta["tensor_key"]
        or ref["tensor_key"] in changes
        or ref["tensor_sha256"] != meta["weight_sha256"]["published_up"]
        or meta["weight_sha256"] != manifest["weight_sha256"]
        or manifest["shard"] != name
    ):
        raise ValueError(
            "Expected a same-layout shard audit and the matching published-up replay"
        )
    paths = {
        a: Path(diff[k]["path"])
        for a, k in zip(ENDPOINTS, ("view", "release"), strict=True)
    }
    versions = {
        "up_only": current_version(
            diff["view"], manifest["shard_sha256"]["published_up"]
        ),
        "restored_108": current_version(diff["release"], expected[name]),
    }
    view, release = (paths[a].parent for a in ENDPOINTS)
    if any(p.name != name for p in paths.values()) or paths["up_only"].samefile(
        paths["restored_108"]
    ):
        raise ValueError("Expected two independent copies of the audited shard")
    index = read_json(release / INDEX, expected[INDEX])["weight_map"]
    read_json(release / "config.json", expected["config.json"])
    if any(index.get(key) != name for key in (*changes, meta["tensor_key"])):
        raise ValueError(
            "Changed keys or protected up weight are mapped outside the audited shard"
        )
    # The prepared view symlinks all other files to the original full checkpoint.
    for shared in {INDEX, "config.json", *index.values()} - {name}:
        if not (view / shared).samefile(release / shared):
            raise ValueError(f"Model directories also differ at {shared}")
    start, layers = select_start(changes)
    boundary = Path(meta["l34_boundary"])
    if start and (
        not boundary.is_file() or file_sha(boundary) != meta["boundary_sha256"]
    ):
        start = 0
    load_history(Path(meta["positions"]))
    meta.update(
        start_layer=start,
        changed_by_layer=layers,
        changed_keys=sorted(changes),
        diff_report=str(diff_path),
        diff_sha256=file_sha(diff_path),
        prior_report=str(prior_path),
        prior_sha256=manifest["replay_sha256"],
        model_dirs={a: str(p.parent) for a, p in paths.items()},
        shard_name=name,
        shard_versions=versions,
        shard_sha256={
            a: diff[k]["sha256"]
            for a, k in zip(ENDPOINTS, ("view", "release"), strict=True)
        },
    )
    return meta, prior


def compare_results(prior, corrected, control):
    old, up = (prior["arms"][a] for a in ("archived_fp8", "published_up"))
    for field in ("scores", "focus"):
        if control[field] != up[field]:
            raise ValueError(f"Fresh up-only control differs from archived {field}")
    if len(control["scores"]) != 96 or len(corrected["scores"]) != 96:
        raise ValueError("Expected all 96 fixed-history scores")
    cases = {"archived_fp8": old, "up_only": control, "restored_108": corrected}
    changes = {}
    for pos in map(str, PAIRS):
        rows = {a: r["focus"][pos] for a, r in cases.items()}
        if any(r["fixed_competitor"] != PAIRS[int(pos)] for r in rows.values()):
            raise ValueError(f"Fixed competitor changed at {pos}")
        whole, partial = rows["restored_108"], rows["up_only"]
        changes[pos] = {
            **rows,
            "full_minus_up_only_fixed_gap": whole["gap"] - partial["gap"],
            "full_minus_up_only_gap_to_strongest": whole["gap_to_strongest"]
            - partial["gap_to_strongest"],
            "full_minus_archived_fixed_gap": whole["gap"] - rows["archived_fp8"]["gap"],
        }
    return {
        "focus_changes": changes,
        "repeat_window": {
            a: repeat_window(r["scores"], 9506) for a, r in cases.items()
        },
    }


def check_shards(meta):
    for arm in ENDPOINTS:
        shard = Path(meta["model_dirs"][arm]) / meta["shard_name"]
        if list(identity(shard.stat())) != meta["shard_versions"][arm]:
            raise ValueError(f"Audited shard changed since preparation: {shard}")


def run_arm(run, arm, device):
    meta = read_json(run / "meta.json")
    model = Path(meta["model_dirs"][arm])
    check_shards(meta)
    result = score_model(
        meta, model, meta["weight_sha256"]["published_up"], device, meta["start_layer"]
    )
    check_shards(meta)
    save(run, arm + ".json", {"arm": arm, **result})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--diff-report", type=Path, help="l35_shard_diff_*/comparison.json"
    )
    cli.add_argument("--devices", type=int, nargs="+", default=[0, 1])
    cli.add_argument(
        "--endpoints-only", action="store_true", help="Skip the two single-layer swaps"
    )
    cli.add_argument("--run-dir", type=Path, help=argparse.SUPPRESS)
    cli.add_argument("--arm", choices=ENDPOINTS + LAYER_ARMS, help=argparse.SUPPRESS)
    cli.add_argument("--device", type=int, help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.arm:
        run_arm(args.run_dir, args.arm, args.device)
        return
    if (
        args.diff_report is None
        or min(args.devices) < 0
        or len(set(args.devices)) != len(args.devices)
    ):
        cli.error("Supply --diff-report and distinct nonnegative --devices")
    started = monotonic()
    meta, prior = prepare(args.diff_report.resolve(strict=True))
    run = Path(
        tempfile.mkdtemp(prefix="restored_108_", dir=Path(meta["prior_report"]).parent)
    )
    jobs = list(ENDPOINTS)
    if not args.endpoints_only and set(meta["changed_by_layer"]) == {"35", "36"}:
        dirs = meta["model_dirs"]
        for layer, arm in zip((35, 36), LAYER_ARMS, strict=True):
            restored_keys = {
                k
                for k in meta["changed_keys"]
                if k.startswith(f"model.layers.{layer}.")
            }
            directory = run / arm
            make_late_layer_view(
                directory,
                Path(dirs["up_only"]),
                Path(dirs["restored_108"]),
                meta["shard_name"],
                restored_keys,
            )
            dirs[arm] = str(directory)
            jobs.append(arm)
    save(run, "meta.json", meta)
    print(
        "CHANGED_BY_LAYER",
        json.dumps(meta["changed_by_layer"]),
        "START_LAYER",
        meta["start_layer"],
        flush=True,
    )
    # Rerun the up-only control on its original logical NPU when available.
    old_device = prior["arms"]["published_up"]["device"]
    devices = sorted(args.devices, key=lambda d: d != old_device)
    with experiment_logs(run) as (logs, lock):
        print("RUN", run, "DEVICES", devices, "LOGS", logs, flush=True)
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--run-dir",
            str(run),
        ]

        def launch(device, arm):
            launch_stage(cmd, arm, device, ["--arm", arm], logs, lock)

        distribute(devices, jobs, launch)
    arms = {a: read_json(run / (a + ".json")) for a in jobs}
    result = compare_results(prior, arms["restored_108"], arms["up_only"])
    print("VERIFIED up_only 96 archived scores, 3 fixed pairs")
    for pos, row in result["focus_changes"].items():
        for arm in LAYER_ARMS:
            if arm in arms:
                row[arm] = arms[arm]["focus"][pos]
        print("RESTORED_108", pos, json.dumps(row))
    if "restored_L35" in arms:
        result["layer_effects"] = factorial_effects(arms)
        for arm in LAYER_ARMS:
            result["repeat_window"][arm] = repeat_window(arms[arm]["scores"], 9506)
        for pos, effect in result["layer_effects"].items():
            print("LAYER_EFFECT", pos, json.dumps(effect))
    print("REPEAT_WINDOW", json.dumps(result["repeat_window"]))
    result.update(meta=meta, arms=arms, elapsed_s=round(monotonic() - started, 1))
    save(run, "comparison.json", result)
    print("REPORT", run / "comparison.json", "elapsed_s", result["elapsed_s"])


if __name__ == "__main__":
    main()
