"""Hash the 141 local LongCat FP8 release shards plus config and index, read-only."""

import argparse
import hashlib
import json
import os
import stat
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import monotonic

from checkpoint_checksums import read_sha256sums
from checkpoint_paths import WEIGHTS_ROOT

MANIFEST = Path(__file__).with_name("references") / "longcat_fp8_423382aa.sha256"
INDEX = "model.safetensors.index.json"


def identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def hash_file(path, expected):
    start = monotonic()
    result = {"expected_sha256": expected, "bytes_read": 0}
    try:
        before = path.stat()
        if not stat.S_ISREG(before.st_mode):
            raise OSError(f"Expected a regular file: {path}")
        with path.open("rb") as source:
            version = identity(os.fstat(source.fileno()))
            if version != identity(before):
                raise OSError("File changed before hashing")
            digest = hashlib.file_digest(source, "sha256").hexdigest()
            result.update(bytes_read=before.st_size, sha256=digest, identity=version)
            if version != identity(os.fstat(source.fileno())):
                raise OSError("File changed during hashing")
        result["status"] = "match" if digest == expected else "mismatch"
    except OSError as exc:
        result.update(status="unreadable_or_changed", error=str(exc))
    result["elapsed_s"] = round(monotonic() - start, 3)
    return result


def audit(root, expected, workers):
    sizes = {}
    for name in expected:
        try:
            sizes[name] = (root / name).stat().st_size
        except OSError:
            sizes[name] = 0
    scanned = 0
    hashed_shard = False
    pending_bytes = sum(sizes.values())
    results = {}
    start = monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {
            pool.submit(hash_file, root / name, digest): name
            for name, digest in expected.items()
        }
        for done in as_completed(jobs):
            name = jobs[done]
            entry = results[name] = done.result()
            scanned += entry["bytes_read"]
            pending_bytes -= sizes[name]
            elapsed = monotonic() - start
            if name.endswith(".safetensors") and entry["bytes_read"]:
                hashed_shard = True
            eta = round(pending_bytes * elapsed / scanned) if hashed_shard else None
            print(
                "FILE",
                name,
                entry["status"],
                "elapsed_s",
                entry["elapsed_s"],
                "done",
                len(results),
                "/",
                len(expected),
                "eta_s",
                eta,
                flush=True,
            )

    # Detect links retargeted and files replaced while other workers were hashing.
    for name, entry in results.items():
        if "identity" in entry:
            try:
                if identity((root / name).stat()) != entry["identity"]:
                    raise OSError("File changed since hashing")
            except OSError as exc:
                entry.update(status="unreadable_or_changed", error=str(exc))
    extra = sorted(p.name for p in root.glob("*.safetensors") if p.name not in expected)
    problems = {
        name: row["status"]
        for name, row in sorted(results.items())
        if row["status"] != "match"
    }
    return {
        "status": "match" if not problems and not extra else "attention",
        "expected_files": len(expected),
        "matched_files": len(expected) - len(problems),
        "problems": problems,
        "extra_safetensors": extra,
        "bytes_hashed": scanned,
        "elapsed_s": round(monotonic() - start, 3),
        "files": dict(sorted(results.items())),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, default=WEIGHTS_ROOT / "LongCat-2.0-FP8")
    cli.add_argument(
        "--workers", type=int, default=2, help="Concurrent filesystem readers"
    )
    cli.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Parent for a fresh report directory",
    )
    args = cli.parse_args()
    root = args.model.resolve(strict=True)
    out = args.out_dir.resolve()
    if not root.is_dir() or out.is_relative_to(root) or args.workers < 1:
        cli.error(
            "Use a model directory, a separate output directory and positive worker count"
        )
    expected, manifest = read_sha256sums(MANIFEST)
    required = {f"model-{i:05d}-of-00141.safetensors" for i in range(1, 142)}
    if set(expected) != required | {INDEX, "config.json"}:
        raise ValueError(
            "Pinned release manifest must cover all 141 shards plus config and index"
        )
    out.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="fp8_shard_audit_", dir=out))
    print("RUN", run, "MODEL", root, "CPU_READERS", args.workers, flush=True)
    summary = audit(root, expected, args.workers)
    summary.update(model=str(root), manifest=manifest, workers=args.workers)
    path = run / "comparison.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    print(
        "SHARD_AUDIT",
        json.dumps({k: v for k, v in summary.items() if k != "files"}),
        flush=True,
    )
    print("REPORT", path, flush=True)
    return int(summary["status"] != "match")


if __name__ == "__main__":
    raise SystemExit(main())
