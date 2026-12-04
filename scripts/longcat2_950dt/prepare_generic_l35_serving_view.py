"""Build a full-checkpoint serving view with only L35 dense0 up replaced."""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from time import monotonic

from verify_generic_l35_duplicate_bytes import read_shard_header
from verify_generic_l35_published_up import REFERENCE

INDEX = "model.safetensors.index.json"
MANIFEST = "l35_serving_view.json"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_shard(src, dst, raw, ref, original_shard_sha, original_tensor_sha):
    # The service enumerates every tensor in a selected shard. Keeping its header
    # and index intact gives the loader exactly one copy of the target key.
    header = read_shard_header(src)
    tensor = header["tensors"][ref["tensor_key"]]
    start, end = ref["absolute_byte_interval"]
    if (
        header["shard_size"] != ref["shard_bytes"]
        or (tensor["start"], tensor["end"]) != (start, end)
        or tensor["dtype"] != ref["dtype"]
        or tensor["shape"] != ref["shape"]
    ):
        raise ValueError(
            "Archived shard tensor layout differs from the published layout"
        )
    if raw.stat().st_size != end - start:
        raise ValueError("Wrong published tensor size")
    replacement = raw.read_bytes()
    if hashlib.sha256(replacement).hexdigest() != ref["tensor_sha256"]:
        raise ValueError("Wrong published tensor SHA-256")

    shutil.copyfile(src, dst)
    if sha(dst) != original_shard_sha:
        raise ValueError("Copied shard differs from the archived original")
    with dst.open("r+b") as stream:
        stream.seek(start)
        if hashlib.sha256(stream.read(end - start)).hexdigest() != original_tensor_sha:
            raise ValueError("Original up bytes differ from the replay input")
        stream.seek(start)
        stream.write(replacement)
    with dst.open("rb") as stream:
        stream.seek(start)
        if hashlib.sha256(stream.read(end - start)).hexdigest() != ref["tensor_sha256"]:
            raise ValueError("Readback of published tensor failed")
    return sha(dst)


def prepare(report_path, output):
    replay_bytes = report_path.read_bytes()
    replay = json.loads(replay_bytes)
    meta = replay["meta"]
    if set(replay["arms"]) != {"archived_fp8", "published_up"}:
        raise ValueError("Expected the two-arm native FP8 published up replay")
    release_bytes = Path(meta["release_report"]).read_bytes()
    if hashlib.sha256(release_bytes).hexdigest() != meta["release_report_sha256"]:
        raise ValueError("Release report changed since the native FP8 replay")
    release = json.loads(release_bytes)
    groups = release["release_sources"]["weight_groups"]
    ref = json.loads(REFERENCE.read_bytes())
    key, name = ref["tensor_key"], ref["shard_name"]
    if (
        groups["evidence_sha256"] != sha(REFERENCE)
        or meta["tensor_key"] != key
        or meta["target_shape"] != ref["shape"]
        or meta["weight_sha256"]
        != {
            "archived_fp8": groups["archived_tensor_sha256"],
            "published_up": ref["tensor_sha256"],
        }
    ):
        raise ValueError("Replay and release weights differ")
    model = Path(meta["archived_model"]).resolve(strict=True)
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new model directory: {output}")
    if output.resolve().is_relative_to(model):
        raise ValueError("Place the new model view outside the source checkpoint")
    for file in (INDEX, "config.json"):
        if sha(model / file) != release["archived_checkpoint_files_sha256"][file]:
            raise ValueError(f"Original checkpoint metadata changed: {file}")
    index = json.loads((model / INDEX).read_bytes())["weight_map"]
    if index[key] != name:
        raise ValueError(f"Unexpected index entry for {key}")
    for filename in set(index.values()):
        if Path(filename).name != filename or not (model / filename).is_file():
            raise ValueError(f"Missing or invalid indexed model shard: {filename}")
    original_sha = release["archived_shards"][name]["sha256"]
    # A private staging directory also ensures partial copies never become models.
    with tempfile.TemporaryDirectory(prefix=".l35_serve_", dir=output.parent) as tmp:
        staged = Path(tmp) / "model"
        staged.mkdir()
        for item in model.iterdir():
            if item.name == MANIFEST:
                raise ValueError(
                    f"Source checkpoint already has a view manifest: {item}"
                )
            if item.name != name and not item.name.startswith("."):
                (staged / item.name).symlink_to(item, target_is_directory=item.is_dir())
        patched_sha = build_shard(
            model / name,
            staged / name,
            report_path.parent / "published_up.bin",
            ref,
            original_sha,
            meta["weight_sha256"]["archived_fp8"],
        )
        manifest = {
            "archived_model": str(model),
            "published_model": str(output.resolve()),
            "replay_report": str(report_path),
            "replay_sha256": hashlib.sha256(replay_bytes).hexdigest(),
            "tensor_key": key,
            "weight_sha256": meta["weight_sha256"],
            "shard": name,
            "shard_sha256": {"archived_fp8": original_sha, "published_up": patched_sha},
            "release_shard_sha256": ref["shard_sha256"],
            "entire_shard_matches_release": patched_sha == ref["shard_sha256"],
            "index_sha256": release["archived_checkpoint_files_sha256"][INDEX],
            "reference_revision": ref["revision"],
        }
        (staged / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n")
        staged.rename(output)
    return manifest


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--replay-report",
        required=True,
        type=Path,
        help="l35_published_replay_*/comparison.json",
    )
    cli.add_argument(
        "--output",
        type=Path,
        help="New directory on storage visible to all serving hosts. Default: serving_published_up beside the replay report",
    )
    args = cli.parse_args()
    report = args.replay_report.resolve(strict=True)
    output = args.output or report.parent / "serving_published_up"
    start = monotonic()
    manifest = prepare(report, output)
    print("SERVING_VIEW", json.dumps(manifest), flush=True)
    print(
        "REPORT",
        output / MANIFEST,
        "elapsed_s",
        round(monotonic() - start, 1),
        flush=True,
    )


if __name__ == "__main__":
    main()
