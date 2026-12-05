"""Compare every named tensor in the preserved up-only view with release shard 108."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from time import monotonic

from audit_longcat_fp8_shards import identity
from checkpoint_paths import WEIGHTS_ROOT, checkpoint_path
from prepare_generic_l35_serving_view import MANIFEST
from verify_generic_l35_duplicate_bytes import _header
from verify_generic_l35_published_up import CHUNK, REFERENCE


def find_view(root, replay_name):
    if not replay_name or Path(replay_name).name != replay_name:
        raise ValueError("--find-view-for expects the replay directory name")
    if not root.is_dir():
        raise ValueError(f"Search directory does not exist: {root}")
    matches = set()
    errors = []
    for directory, _, files in os.walk(root, onerror=errors.append):
        if MANIFEST not in files:
            continue
        path = Path(directory) / MANIFEST
        try:
            manifest = json.loads(path.read_bytes())
            report = Path(manifest["replay_report"])
            if report.name == "comparison.json" and report.parent.name == replay_name:
                matches.add(path.resolve(strict=True))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            errors.append(f"{path}: {exc}")
    if len(matches) == 1:
        return matches.pop()
    if matches:
        paths = "\n".join(map(str, sorted(matches)))
        raise ValueError(
            f"Multiple matching manifests; choose one with --view-manifest:\n{paths}"
        )
    detail = f" First search error: {errors[0]}" if errors else ""
    raise ValueError(
        f"No {MANIFEST} for {replay_name} under {root}. "
        "Check the original prepare_generic_l35_serving_view.py REPORT or "
        f"search the old --output location with --search-root.{detail}"
    )


def scan(path, expected_sha, ref):
    with path.open("rb") as stream:
        version = identity(os.fstat(stream.fileno()))
        meta = _header(stream)
        stream.seek(0)
        whole = hashlib.sha256(stream.read(meta["data_start"]))
        header_sha = whole.hexdigest()
        tensors = meta["tensors"]
        for tensor in sorted(tensors.values(), key=lambda t: (t["start"], t["end"])):
            remaining = tensor["end"] - tensor["start"]
            payload = hashlib.sha256()
            while remaining:
                data = stream.read(min(remaining, CHUNK))
                if not data:
                    raise ValueError(f"Unexpected end of shard: {path}")
                payload.update(data)
                whole.update(data)
                remaining -= len(data)
            tensor["sha256"] = payload.hexdigest()
        if version != identity(os.fstat(stream.fileno())):
            raise ValueError(f"Shard changed while reading: {path}")
    sha = whole.hexdigest()
    if sha != expected_sha:
        raise ValueError(f"{path}: expected SHA-256 {expected_sha}, read {sha}")
    key = ref["tensor_key"]
    up = tensors[key]
    if (
        up["sha256"] != ref["tensor_sha256"]
        or up["dtype"] != ref["dtype"]
        or up["shape"] != ref["shape"]
    ):
        raise ValueError(f"{path}: {key} does not match the published tensor")
    return {
        "path": str(path),
        "sha256": sha,
        "header_sha256": header_sha,
        "data_start": meta["data_start"],
        "bytes": meta["shard_size"],
        "tensor_count": len(tensors),
        "up_sha256": up["sha256"],
        "identity": version,
    }, tensors


def compare(manifest_path, reference):
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    name = reference["shard_name"]
    view_sha = manifest["shard_sha256"]["published_up"]
    release_sha = reference["shard_sha256"]
    if (
        manifest["shard"] != name
        or manifest["tensor_key"] != reference["tensor_key"]
        or manifest["reference_revision"] != reference["revision"]
        or manifest["release_shard_sha256"] != release_sha
        or manifest["weight_sha256"]["published_up"] != reference["tensor_sha256"]
        or manifest["entire_shard_matches_release"] is not (view_sha == release_sha)
    ):
        raise ValueError("Serving view manifest disagrees with the pinned release")

    view_path = Path(manifest["published_model"]) / name
    if not view_path.exists() and (manifest_path.parent / name).is_file():
        view_path = manifest_path.parent / name
    release_path = checkpoint_path(manifest["archived_model"]) / name
    if view_path.samefile(release_path):
        raise ValueError(
            "Both paths resolve to the same file. Use the preserved serving view."
        )
    view, before = scan(view_path, view_sha, reference)
    release, after = scan(release_path, release_sha, reference)
    for path, record in ((view_path, view), (release_path, release)):
        if identity(path.stat()) != record["identity"]:
            raise ValueError(f"Shard replaced since reading: {path}")

    changed = {}
    moved = []
    for key in sorted(before.keys() | after.keys()):
        left, right = before.get(key), after.get(key)
        if (
            left is None
            or right is None
            or any(
                left[field] != right[field] for field in ("dtype", "shape", "sha256")
            )
        ):
            changed[key] = {"view": left, "release": right}
        if (
            left is not None
            and right is not None
            and (
                left["start"] - view["data_start"]
                != right["start"] - release["data_start"]
                or left["end"] - view["data_start"]
                != right["end"] - release["data_start"]
            )
        ):
            moved.append(key)
    status = "identical"
    if changed:
        status = "tensor_differences"
    elif view_sha != release_sha:
        status = "header_or_layout_only"
    return {
        "view_manifest": str(manifest_path),
        "view_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "reference_revision": reference["revision"],
        "tensor_key": reference["tensor_key"],
        "view": view,
        "release": release,
        "summary": {
            "status": status,
            "header_equal": view["header_sha256"] == release["header_sha256"],
            "changed_tensor_count": len(changed),
            "changed_layout_count": len(moved),
        },
        "changed_tensors": changed,
        "changed_relative_intervals": moved,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--view-manifest", type=Path)
    source.add_argument(
        "--find-view-for",
        metavar="REPLAY_DIR_NAME",
        help="Find the saved view by its recorded replay report",
    )
    cli.add_argument(
        "--search-root",
        type=Path,
        default=WEIGHTS_ROOT.parent,
        help="Directory to search for manifests (default: %(default)s)",
    )
    args = cli.parse_args()
    started = monotonic()
    manifest_path = args.view_manifest
    if manifest_path is None:
        print("SEARCH", args.search_root, args.find_view_for, flush=True)
        try:
            manifest_path = find_view(args.search_root, args.find_view_for)
        except ValueError as exc:
            cli.error(str(exc))
    manifest_path = manifest_path.resolve(strict=True)
    print("VIEW_MANIFEST", manifest_path, flush=True)
    report = compare(manifest_path, json.loads(REFERENCE.read_bytes()))
    view_dir = Path(report["view"]["path"]).parent.resolve()
    parent = view_dir.parent
    if parent.is_relative_to(Path(report["release"]["path"]).parent.resolve()):
        raise ValueError(
            "Choose a preserved serving view outside the release model directory"
        )
    directory = Path(tempfile.mkdtemp(prefix="l35_shard_diff_", dir=parent))
    destination = directory / "comparison.json"
    report["elapsed_s"] = round(monotonic() - started, 1)
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print("SHARD_DIFF", json.dumps(report["summary"]))
    print(
        "CHANGED_KEYS", json.dumps(list(report["changed_tensors"])[:20]), "(first 20)"
    )
    print("REPORT", destination, "elapsed_s", report["elapsed_s"])


if __name__ == "__main__":
    main()
