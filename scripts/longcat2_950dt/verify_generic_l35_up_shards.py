"""Locate repeated L35 up weight bytes on disk and verify optional offline release evidence."""

import argparse
import json
import tempfile
from pathlib import Path
from time import monotonic

import torch
from checkpoint_paths import checkpoint_path
from verify_generic_l35_branches import file_sha, read_json
from verify_generic_l35_duplicate_bytes import duplicate_extents
from verify_generic_l35_parallel import save_comparison
from verify_generic_l35_shard_reference import audit_shard_sources
from verify_generic_l35_up_tiles import fingerprint_groups
from verify_generic_l35_weight_catalog import WeightCatalog
from verify_generic_l35_weight_layout import TARGET, swap_inputs


def load_target(tiles):
    structure = read_json(Path(tiles["structure_report"]), tiles["structure_sha256"])
    layout = read_json(Path(structure["layout_report"]), structure["layout_sha256"])
    swap_sha, audits, _ = swap_inputs(Path(layout["swap_report"]))
    if tiles["layout_sha256"] != structure["layout_sha256"] or any(
        report["swap_sha256"] != swap_sha for report in (tiles, structure, layout)
    ):
        raise ValueError(
            "Tile, structure and layout reports refer to different interventions"
        )
    expected = audits["fp8"]["checkpoint_up_proj"]
    if any(
        report["verified_target_operands"]["fp8"] != expected
        for report in (tiles, structure, layout)
    ):
        raise ValueError("Archived FP8 target operands disagree")
    catalog = WeightCatalog(checkpoint_path(audits["fp8"]["model"]), "fp8")
    if any(
        catalog.metadata[k] != tiles["checkpoints"]["fp8"][k]
        for k in ("config_sha256", "index_sha256")
    ):
        raise ValueError(
            "Local FP8 checkpoint index or config changed since the tile audit"
        )
    up = catalog.matrix(TARGET, expected=expected)
    groups = fingerprint_groups(up, "fp8")
    if groups != tiles["raw_groups"]["fp8"]:
        raise ValueError("FP8 group code or scale hashes changed since the tile audit")
    return catalog, up, groups


def file_version(path):
    st = Path(path).stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


@torch.inference_mode()
def run(args):
    start = monotonic()
    torch.set_num_threads(args.cpu_threads)
    path = args.tiles_report.resolve(strict=True)
    sha = file_sha(path)
    tiles = read_json(path, sha)
    out = Path(tempfile.mkdtemp(prefix="l35_up_shards_", dir=path.parent))
    print("RUN", out, "CPU_THREADS", args.cpu_threads, flush=True)
    catalog, up, groups = load_target(tiles)
    meta = up.metadata
    paths = {meta["weight_shard"], meta["scale_shard"]}
    versions = {p: file_version(p) for p in paths}
    physical = duplicate_extents(meta["weight_shard"], meta["weight_key"], groups)
    if physical["codes_sha256"] != meta["verified_archive"]["weight_sha256"]:
        raise ValueError(
            "Physical weight digest differs from the tensor used in the intervention"
        )
    for row in physical["ranges"]:
        print("BYTE_RANGE", json.dumps(row), flush=True)
    sources = audit_shard_sources(
        catalog.path,
        up,
        groups,
        sha256_manifest=args.sha256sums,
        reference_fp8=args.reference_fp8,
    )
    if any(file_version(p) != version for p, version in versions.items()):
        raise ValueError("Target shard changed during the physical audit")
    for name, shard in sources["local_shards"].items():
        print("SHARD", name, json.dumps(shard), flush=True)
    if sources["reference"] is not None:
        print("REFERENCE_COPY", json.dumps(sources["reference"]["summary"]), flush=True)
    elapsed = round(monotonic() - start, 1)
    report = save_comparison(
        out,
        {
            "tiles_report": str(path),
            "tiles_sha256": sha,
            "swap_sha256": tiles["swap_sha256"],
            "checkpoint": catalog.metadata,
            "verified_target_operands": meta["verified_archive"],
            "physical": physical,
            "sources": sources,
            "elapsed_s": elapsed,
        },
    )
    status = sources["manifest_status"]
    print("REPORT", report, "MANIFEST_STATUS", status, "elapsed_s", elapsed, flush=True)
    return int(status in {"mismatch", "incomplete"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tiles-report", required=True, type=Path)
    cli.add_argument("--cpu-threads", default=4, type=int)
    cli.add_argument(
        "--sha256sums",
        type=Path,
        help="Trusted same-release GNU SHA256SUMS with checkpoint-relative shard names",
    )
    cli.add_argument(
        "--reference-fp8",
        type=Path,
        help="Independent FP8 checkpoint from the same release",
    )
    args = cli.parse_args()
    if args.cpu_threads < 1:
        cli.error("--cpu-threads must be positive")
    raise SystemExit(run(args))
