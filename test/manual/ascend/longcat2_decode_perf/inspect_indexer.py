"""Read installed kernel provenance and existing Indexer profiler counters."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlparse


def provenance(source=None):
    result = {}
    try:
        dist = importlib.metadata.distribution("sgl-kernel-npu")
        result.update(version=dist.version, distribution_root=str(dist.locate_file("")))
        direct = json.loads(dist.read_text("direct_url.json") or "null")
        if direct and "url" in direct:
            parsed = urlparse(direct["url"])
            direct["url"] = parsed._replace(netloc=parsed.netloc.rsplit("@", 1)[-1],
                                             query="", fragment="").geturl()
        result["direct_url"] = direct
        if source is None and direct:
            url = urlparse(direct.get("url", ""))
            if url.scheme == "file" and url.netloc in ("", "localhost"):
                candidate = Path(unquote(url.path))
                if candidate.is_dir():
                    source = candidate
    except importlib.metadata.PackageNotFoundError:
        result["distribution"] = "sgl-kernel-npu distribution metadata not found"
    if source is not None:
        result["source_checkout"] = str(source.resolve())
        for label, args in (("head", ["rev-parse", "HEAD"]),
                            ("branch", ["branch", "--show-current"]),
                            ("status", ["status", "--short"])):
            try:
                cmd = subprocess.run(["git", "-C", str(source), *args], capture_output=True,
                                     text=True, timeout=10)
                result[label] = cmd.stdout.strip() if cmd.returncode == 0 else cmd.stderr.strip()
            except (OSError, subprocess.TimeoutExpired) as exc:
                result[label] = str(exc)
        result["source_hashes"] = {}
        for suffix in ("op_host/lightning_indexer_tiling.cpp",
                       "op_kernel/lightning_indexer_kernel.h",
                       "op_kernel/lightning_indexer_service_vector.h"):
            path = source / "csrc/indexer/mlp_lightning_indexer" / suffix
            if path.is_file():
                result["source_hashes"][suffix] = hashlib.sha256(path.read_bytes()).hexdigest()
        result["caveat"] = "Checkout HEAD/status alone does not prove the installed binary was built from it"
    return result


def inspect(folder):
    found = False
    for file in sorted(folder.rglob("kernel_details.csv")):
        with file.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if "mlplightningindexer" in (row.get("Name", "") + row.get("Type", "")).replace("_", "").lower():
                    print("INDEXER_COUNTERS", json.dumps({"file": str(file), "row": row}, ensure_ascii=False))
                    found = True
                    break
        if found:
            break  # One complete row first; preserve unknown vendor counter names.
    if not found:
        raise SystemExit("No MlpLightningIndexer task in existing profiler CSV")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--kernel-source", type=Path)
    args = parser.parse_args()
    print("KERNEL_PROVENANCE", json.dumps(provenance(args.kernel_source), ensure_ascii=False))
    inspect(args.folder)
