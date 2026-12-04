"""Audit the physical 128x128 layout of GPQA 71 L35 dense0 up on CPU."""

import argparse
import json
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path
from time import monotonic

import torch
from checkpoint_paths import checkpoint_path
from verify_generic_l35_branches import file_sha, read_json
from verify_generic_l35_dense import digest
from verify_generic_l35_parallel import save_comparison
from verify_generic_l35_tile_map import map_tiles
from verify_generic_l35_tile_scales import audit_tile_scales
from verify_generic_l35_up_reference import BLOCK
from verify_generic_l35_up_structure import load_weights
from verify_generic_l35_weight_catalog import WeightCatalog
from verify_generic_l35_weight_layout import (
    PROJECTORS,
    TARGET,
    swap_inputs,
    vector_metrics,
)


def fingerprint_groups(up, fmt):
    codes, scales = up.encoded_operands()
    # For an FP8 block this is one row of the scale grid; for INT8 this
    # is one multiplier for each of the 128 physical output rows.
    parts = []
    for offset in range(0, codes.shape[0], BLOCK):
        tile_scales = (
            scales[offset // BLOCK : offset // BLOCK + 1]
            if fmt == "fp8"
            else scales[offset : offset + BLOCK]
        )
        parts.append(
            {
                "group": offset // BLOCK,
                "codes_sha256": digest(codes[offset : offset + BLOCK]),
                "scale_sha256": digest(tile_scales),
            }
        )
    return parts


def by_code(groups):
    result = defaultdict(list)
    for g in groups:
        result[g["codes_sha256"]].append(g["group"])
    return result


def compare_copy(up, fmt, archived, path):
    reader = WeightCatalog(path.resolve(strict=True), fmt)
    return compare_copy_operands(
        up, fmt, archived, reader.matrix(TARGET), reader.metadata
    )


def compare_copy_operands(up, fmt, archived, other, checkpoint):
    if (
        other.shape != up.shape
        or other.metadata["effective_weight_scheme"]
        != up.metadata["effective_weight_scheme"]
    ):
        raise ValueError(f"Incompatible {fmt} reference copy")
    counterpart = fingerprint_groups(other, fmt)
    lookup = by_code(counterpart)
    rows = []
    for actual, ref in zip(archived, counterpart, strict=True):
        rows.append(
            {
                "group": actual["group"],
                "codes_equal_in_place": actual["codes_sha256"] == ref["codes_sha256"],
                "scales_equal_in_place": actual["scale_sha256"] == ref["scale_sha256"],
                "identical_code_groups_in_copy": lookup.get(actual["codes_sha256"], []),
            }
        )
    return {
        "checkpoint": checkpoint,
        "summary": {
            "groups": len(rows),
            "code_groups_equal_in_place": sum(g["codes_equal_in_place"] for g in rows),
            "scale_groups_equal_in_place": sum(
                g["scales_equal_in_place"] for g in rows
            ),
            "weight_shard_is_same_file": Path(up.metadata["weight_shard"]).samefile(
                other.metadata["weight_shard"]
            ),
            "scale_shard_is_same_file": Path(up.metadata["scale_shard"]).samefile(
                other.metadata["scale_shard"]
            ),
        },
        "groups": rows,
        "copy_raw_hashes": counterpart,
    }


def offset_runs(mapping):
    """Compress consecutive source groups with a validated, K-independent shift."""
    summary = mapping["summary"]
    n = summary["output_groups"]
    targets = defaultdict(list)
    for tile in mapping["tiles"]:
        if tile["accepted"]:
            targets[tile["source_group"]].append(tile["target_group"])
    offsets = []
    for source in range(n):
        dest = targets[source]
        offset = None
        if len(dest) == summary["tested_k_blocks"] and len(set(dest)) == 1:
            offset = (dest[0] - source) % n
        offsets.append(offset)
    runs = []
    for shift, group in groupby(enumerate(offsets), key=lambda item: item[1]):
        bounds = [source for source, _ in group]
        runs.append(
            {"first": bounds[0], "last": bounds[-1], "offset_mod_groups": shift}
        )
    return runs


def paired_controls(weights):
    # Include every output group and every K block in the original coordinates.
    # A BF16 source, when supplied, anchors each quantized file independently.
    rng = torch.Generator().manual_seed(953871)
    pairs = [("fp8", "int8")]
    if "bf16" in weights:
        pairs += [("fp8", "bf16"), ("int8", "bf16")]
    result = {}
    for part in PROJECTORS:
        projections = {fmt: src[1][part] for fmt, src in weights.items()}
        n, h = projections["fp8"].shape
        if any(w.shape != (n, h) for w in projections.values()):
            raise ValueError(f"Different {part} shapes")
        rows, cols = [
            torch.cat(
                [
                    start
                    + torch.randperm(min(BLOCK, size - start), generator=rng)[:count]
                    for start in range(0, size, BLOCK)
                ]
            )
            for size, count in ((n, 4), (h, 8))
        ]
        samples = {fmt: w.sample(rows, cols) for fmt, w in projections.items()}
        result[part] = {
            f"{a}_vs_{b}": vector_metrics(samples[a], samples[b]) for a, b in pairs
        }
    return result


@torch.inference_mode()
def run(args):
    start = monotonic()
    torch.set_num_threads(args.cpu_threads)
    archive_path = args.structure_report.resolve(strict=True)
    archive_sha = file_sha(archive_path)
    structure = read_json(archive_path, archive_sha)
    layout = read_json(Path(structure["layout_report"]), structure["layout_sha256"])
    swap_sha, audits, _ = swap_inputs(Path(layout["swap_report"]))
    if swap_sha != layout["swap_sha256"] or swap_sha != structure["swap_sha256"]:
        raise ValueError("Structure and layout refer to different interventions")
    excluded = {
        row["source_channel"]
        for row in layout["channel_matching"]["fp8_vs_int8"]["rows"]
    }
    excluded.update(structure["row_rules"]["new_rows"])
    output = Path(tempfile.mkdtemp(prefix="l35_up_tiles_", dir=archive_path.parent))
    print("RUN", output, "CPU_THREADS", args.cpu_threads, flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = {}
        for fmt in ("fp8", "int8"):
            expected = audits[fmt]["checkpoint_up_proj"]
            if any(
                report["verified_target_operands"][fmt] != expected
                for report in (layout, structure)
            ):
                raise ValueError(
                    f"{fmt}: target weight or scale digest differs across reports"
                )
            jobs[fmt] = pool.submit(
                load_weights, fmt, checkpoint_path(audits[fmt]["model"]), expected
            )
        if args.bf16_reference:
            jobs["bf16"] = pool.submit(
                load_weights, "bf16", args.bf16_reference.resolve(strict=True)
            )
        weights = {fmt: job.result() for fmt, job in jobs.items()}
    for fmt in ("fp8", "int8"):
        for key in ("config_sha256", "index_sha256"):
            if weights[fmt][0][key] != structure["checkpoints"][fmt][key]:
                raise ValueError(
                    f"{fmt}: checkpoint {key} differs from structure report"
                )
    fp = weights["fp8"][1]["up_proj"]
    it = weights["int8"][1]["up_proj"]
    raw, copies = {}, {}
    for fmt, up, copy in (
        ("fp8", fp, args.reference_fp8),
        ("int8", it, args.reference_int8),
    ):
        raw[fmt] = fingerprint_groups(up, fmt)
        repeats = [group for group in by_code(raw[fmt]).values() if len(group) > 1]
        print("DUPLICATE_RAW_GROUPS", fmt, json.dumps(repeats), flush=True)
        if copy:
            copies[fmt] = compare_copy(up, fmt, raw[fmt], copy)
            print("REFERENCE_COPY", fmt, json.dumps(copies[fmt]["summary"]), flush=True)
    controls = paired_controls(weights)
    print("SAME_COORDINATES", json.dumps(controls), flush=True)
    mapping = map_tiles(fp, it, excluded_rows=sorted(excluded))
    print("TILE_MAP", json.dumps(mapping["summary"]), flush=True)
    runs = offset_runs(mapping)
    print("GROUP_RANGES", json.dumps(runs), flush=True)
    scales = audit_tile_scales(fp, it, mapping)
    print("PHYSICAL_SCALES", json.dumps(scales["summary"]), flush=True)
    elapsed = round(monotonic() - start, 1)
    path = save_comparison(
        output,
        {
            "structure_report": str(archive_path),
            "structure_sha256": archive_sha,
            "layout_sha256": structure["layout_sha256"],
            "swap_sha256": swap_sha,
            "verified_target_operands": structure["verified_target_operands"],
            "checkpoints": {fmt: src[0] for fmt, src in weights.items()},
            "raw_groups": raw,
            "reference_copies": copies,
            "original_coordinate_sample": controls,
            "tile_map": mapping,
            "forward_all_k_offset_runs": runs,
            "tile_scales": scales,
            "elapsed_s": elapsed,
        },
    )
    print("REPORT", path, "elapsed_s", elapsed, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--structure-report", required=True, type=Path)
    cli.add_argument("--cpu-threads", default=4, type=int)
    cli.add_argument(
        "--bf16-reference", type=Path, help="Known common upstream BF16 checkpoint"
    )
    cli.add_argument(
        "--reference-fp8",
        type=Path,
        help="Separate trusted copy of the same FP8 release",
    )
    cli.add_argument(
        "--reference-int8",
        type=Path,
        help="Separate trusted copy of the same INT8 release",
    )
    args = cli.parse_args()
    if args.cpu_threads < 1:
        cli.error("--cpu-threads must be positive")
    run(args)
