"""Probe the row matches found in the L35 dense0 up weights using only checkpoints."""

import argparse
import json
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic

import torch
from checkpoint_paths import checkpoint_path
from verify_generic_l35_branches import file_sha, read_json
from verify_generic_l35_parallel import save_comparison
from verify_generic_l35_up_blocks import analyze_row_fits
from verify_generic_l35_up_storage import storage_candidates
from verify_generic_l35_weight_catalog import WeightCatalog
from verify_generic_l35_weight_layout import (
    BASE,
    PROJECTORS,
    swap_inputs,
    vector_metrics,
)


def load_weights(fmt, path, expected=None):
    cat = WeightCatalog(path, fmt)
    matrices = {
        part: cat.matrix(
            f"{BASE}.{part}", expected=expected if part == "up_proj" else None
        )
        for part in PROJECTORS
    }
    return cat.metadata, matrices


def row_rules(up_fp, up_int, archive):
    # Infer the index rules from the archived strong pairs. Test on new source
    # rows using columns outside the archived nearest-neighbor search.
    n, width = up_fp.shape
    observed = archive["rows"]
    excluded_rows = {r["source_channel"] for r in observed}
    excluded_cols = set(archive["discovery_input_columns"])
    rng = torch.Generator().manual_seed(350720)
    test_rows = [
        r for r in torch.randperm(n, generator=rng).tolist() if r not in excluded_rows
    ][:192]
    test_cols = [
        c
        for c in torch.randperm(width, generator=rng).tolist()
        if c not in excluded_cols
    ][:512]
    rows = torch.tensor(test_rows, dtype=torch.long)
    cols = torch.tensor(test_cols, dtype=torch.long)
    strong = [
        (r["source_channel"], r["target_channel"])
        for r in observed
        if r["strong_match"]
    ]
    fp = up_fp.sample(rows, cols).double()
    results = []
    for rule in ("same_index", "cyclic_offset", "xor_mask"):
        if rule == "same_index":
            arg, predicted = 0, rows
            support = sum(x == y for x, y in strong)
        else:
            if not strong:
                continue
            counts = Counter(
                (y - x) % n if rule == "cyclic_offset" else x ^ y for x, y in strong
            )
            arg, support = min(counts.items(), key=lambda item: (-item[1], item[0]))
            predicted = (rows + arg) % n if rule == "cyclic_offset" else rows ^ arg
        valid = predicted < n
        left = fp[valid]
        right = up_int.sample(predicted[valid], cols).double()
        norm = left.norm(dim=1) * right.norm(dim=1)
        usable = norm > 0
        cosine = ((left * right).sum(dim=1)[usable] / norm[usable]).clamp(-1, 1)
        results.append(
            {
                "rule": rule,
                "parameter": arg,
                "support_among_archived_strong": support,
                "new_rows_in_range": int(valid.sum()),
                "nonzero_pairs": cosine.numel(),
                "new_positive_cosine_at_least_0.9": int((cosine >= 0.9).sum()),
                "new_negative_cosine_at_most_minus_0.9": int((cosine <= -0.9).sum()),
                "median_signed_cosine": cosine.quantile(0.5).item()
                if cosine.numel()
                else None,
            }
        )
    offsets = Counter((y - x) % n for x, y in strong)
    return {
        "archived_strong": len(strong),
        "most_frequent_cyclic_offsets": offsets.most_common(5),
        "same_position_within_128_rows": sum(x % 128 == y % 128 for x, y in strong),
        "new_rows": test_rows,
        "new_columns": test_cols,
        "rules": results,
    }


@torch.inference_mode()
def run(args):
    start = monotonic()
    path = args.layout_report.resolve(strict=True)
    sha = file_sha(path)
    layout = read_json(path, sha)
    parent_sha, audits, _ = swap_inputs(Path(layout["swap_report"]))
    if parent_sha != layout["swap_sha256"]:
        raise ValueError(
            "Layout and intervention reports refer to different checkpoints"
        )
    torch.set_num_threads(args.cpu_threads)
    output = Path(tempfile.mkdtemp(prefix="l35_up_structure_", dir=path.parent))
    print("RUN", output, "CPU_THREADS", args.cpu_threads, flush=True)
    sources = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for fmt in ("fp8", "int8"):
            expected = audits[fmt]["checkpoint_up_proj"]
            if layout["verified_target_operands"][fmt] != expected:
                raise ValueError(
                    f"{fmt}: weight key or scale disagrees with the operand audit"
                )
            ckpt = checkpoint_path(audits[fmt]["model"]).resolve(strict=True)
            sources[fmt] = pool.submit(load_weights, fmt, ckpt, expected)
        if args.bf16_reference:
            sources["bf16"] = pool.submit(
                load_weights, "bf16", args.bf16_reference.resolve(strict=True)
            )
        weights = {fmt: job.result() for fmt, job in sources.items()}
    for fmt in ("fp8", "int8"):
        current = weights[fmt][0]
        old = layout["catalog"][fmt]["checkpoint"]
        if any(current[key] != old[key] for key in ("config_sha256", "index_sha256")):
            raise ValueError(
                f"{fmt}: checkpoint metadata changed since the layout audit"
            )
    fp, it = weights["fp8"][1], weights["int8"][1]
    match = layout["channel_matching"]["fp8_vs_int8"]
    # This CPU comparison has stable integer row IDs; downstream tests use those
    # IDs and fit new factors. Do not use printed or rounded cosine values as input.
    rows = match["rows"]
    if (
        len({r["source_channel"] for r in rows}) != len(rows)
        or len(rows) != match["summary"]["query_count"]
        or sum(r["strong_match"] for r in rows) != match["summary"]["strong_matches"]
        or match["summary"]["target_count"] != it["up_proj"].shape[0]
    ):
        raise ValueError("Archived row map and summary disagree")
    fits = {}
    for name in PROJECTORS:
        fits[name] = analyze_row_fits(
            fp[name], it[name], match, same_index_only=(name != "up_proj")
        )
        for mode, cohorts in fits[name]["summary"].items():
            for cohort, summary in cohorts.items():
                if name != "up_proj" and cohort != "all":
                    continue
                brief = {
                    key: summary[key]
                    for key in (
                        "rows",
                        "global_evaluable",
                        "block_evaluable",
                        "trim_evaluable",
                        "median_global_rel_l2",
                        "median_block_rel_l2",
                        "fraction_block_rel_l2_le_0_15",
                        "median_trimmed_aligned_cosine",
                    )
                }
                print("ROW_FIT", name, mode, cohort, json.dumps(brief), flush=True)
    rules = row_rules(fp["up_proj"], it["up_proj"], match)
    print(
        "ROW_RULES",
        json.dumps(
            {k: v for k, v in rules.items() if k not in ("new_rows", "new_columns")}
        ),
        flush=True,
    )
    layouts = storage_candidates(fp, it)
    for direction in ("source_up_on_target", "target_up_on_source"):
        print(
            "LAYOUT", direction, json.dumps(layouts[direction]["best"][:2]), flush=True
        )
    anchor = {}
    if "bf16" in weights:
        rng = torch.Generator().manual_seed(35123)
        for key in PROJECTORS:
            ref = weights["bf16"][1][key]
            if ref.shape != fp[key].shape or ref.shape != it[key].shape:
                raise ValueError(f"BF16 source dimensions disagree for {key}")
            sample_rows = torch.randperm(ref.shape[0], generator=rng)[:256]
            sample_cols = torch.randperm(ref.shape[1], generator=rng)[:512]
            sample = ref.sample(sample_rows, sample_cols)
            anchor[key] = {
                fmt: vector_metrics(
                    weights[fmt][1][key].sample(sample_rows, sample_cols), sample
                )
                for fmt in ("fp8", "int8")
            }
        print("BF16_REFERENCE", json.dumps(anchor), flush=True)
    elapsed = round(monotonic() - start, 1)
    out = save_comparison(
        output,
        {
            "layout_report": str(path),
            "layout_sha256": sha,
            "swap_sha256": parent_sha,
            "checkpoints": {fmt: src[0] for fmt, src in weights.items()},
            "verified_target_operands": layout["verified_target_operands"],
            "row_fits": fits,
            "row_rules": rules,
            "storage_layouts": layouts,
            "bf16_same_coordinates": anchor,
            "elapsed_s": elapsed,
        },
    )
    print("REPORT", out, "elapsed_s", elapsed, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--layout-report", required=True, type=Path)
    cli.add_argument("--cpu-threads", default=4, type=int)
    cli.add_argument(
        "--bf16-reference", type=Path, help="Independent upstream BF16 checkpoint"
    )
    args = cli.parse_args()
    if args.cpu_threads < 1:
        cli.error("--cpu-threads must be positive")
    run(args)
