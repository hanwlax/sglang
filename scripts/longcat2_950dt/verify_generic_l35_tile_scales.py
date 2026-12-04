"""Test where the stored FP8 and INT8 multipliers belong on independently matched up tiles."""

import math
from collections import Counter, defaultdict
from statistics import median

import torch
from verify_generic_l35_up_reference import BLOCK


def _codes(weight, rows, cols):
    # Select by storage byte because advanced CPU indexing of FP8 is unavailable in some builds.
    result = (
        weight.view(torch.uint8)[rows[:, :, None], cols].view(weight.dtype).double()
    )
    if not result.isfinite().all():
        raise ValueError("Nonfinite sampled weight encoding")
    return result


def _batch(raw, sources, targets, k, fit_rows, test_rows, fit_cols, test_cols):
    fw, fs, iw, ins = raw
    sf = fs[sources, k].double()
    df = fs[targets, k].double()
    if not torch.isfinite(torch.stack((sf, df))).all():
        raise ValueError("Nonfinite FP8 tile scale")

    def operands(offsets, columns):
        rr = sources[:, None] * BLOCK + offsets
        tt = targets[:, None] * BLOCK + offsets
        qf, qi = _codes(fw, rr, columns), _codes(iw, tt, columns)
        reference = qi * ins[tt, None].double()
        if not reference.isfinite().all():
            raise ValueError("Nonfinite INT8 tile reference")
        return qf, qi, reference, rr, tt

    xf, _, yf, _, _ = operands(fit_rows, fit_cols)
    # One scalar for the entire FP8 tile, fitted to INT8 effective weights.
    gain = (xf * yf).sum((1, 2)) / xf.square().sum((1, 2))
    x, y, ref, rr, tt = operands(test_rows, test_cols)
    current = x * sf[:, None, None]
    int8_repaired = y * ins[rr, None].double()
    if not int8_repaired.isfinite().all():
        raise ValueError("Nonfinite source-row INT8 scale")
    diffs = {
        "original_at_target": _codes(fw, tt, test_cols) * df[:, None, None] - ref,
        "aligned_native": current - ref,
        "fp8_codes_with_target_group_scale": x * df[:, None, None] - ref,
        "int8_codes_with_source_row_scale": current - int8_repaired,
        "fp8_codes_with_fitted_tile_scale": x * gain[:, None, None] - ref,
    }
    energy = ref.square().sum((1, 2)).tolist()
    errors = {key: diff.square().sum((1, 2)).tolist() for key, diff in diffs.items()}
    rows = []
    for i, (src, tgt) in enumerate(zip(sources.tolist(), targets.tolist())):
        rows.append(
            {
                "source_group": src,
                "target_group": tgt,
                "k_block": k,
                "fit_cells": xf.shape[1] * xf.shape[2],
                "test_cells": x.shape[1] * x.shape[2],
                "fp8_scale_at_source": sf[i].item(),
                "fp8_scale_at_target": df[i].item(),
                "fit_fp8_scale": gain[i].item() if gain[i].isfinite() else None,
                "int8_native_test_energy": energy[i],
                "squared_errors": {
                    key: v[i] if math.isfinite(v[i]) else None
                    for key, v in errors.items()
                },
            }
        )
    return rows


def _summary(rows):
    stats = {}
    for arm in rows[0]["squared_errors"] if rows else ():
        usable = [
            (r["squared_errors"][arm], r["int8_native_test_energy"])
            for r in rows
            if r["squared_errors"][arm] is not None and r["int8_native_test_energy"] > 0
        ]
        per_tile = [math.sqrt(e / y) for e, y in usable]
        stats[arm] = {
            "evaluable": len(usable),
            "median_rel_l2": median(per_tile) if usable else None,
            "pooled_rel_l2": math.sqrt(
                sum(e for e, y in usable) / sum(y for e, y in usable)
            )
            if usable
            else None,
            "fraction_rel_l2_le_0_15": sum(v <= 0.15 for v in per_tile) / len(usable)
            if usable
            else None,
        }
    return {"tested_tiles": len(rows), "arms": stats}


@torch.inference_mode()
def audit_tile_scales(fp, it, mapping, *, seed=35129):
    """For FP8 group s matched to INT8 group t, compare physical scale assignments on fresh cells."""
    fw, fs = fp.encoded_operands()
    iw, ins = it.encoded_operands()
    n, width = fw.shape
    if (
        fw.dtype != torch.float8_e4m3fn
        or iw.dtype != torch.int8
        or fw.shape != iw.shape
        or tuple(fs.shape) != (math.ceil(n / BLOCK), math.ceil(width / BLOCK))
        or tuple(ins.shape) != (n,)
    ):
        raise ValueError(
            "Expected FP8 E4M3FN with 128x128 scales and INT8 with per-output multipliers"
        )
    sampling = mapping["sampling"]
    used = set(sampling["fit_row_offsets"]) | set(sampling["holdout_row_offsets"])
    rng = torch.Generator().manual_seed(seed)
    row_order = [
        r for r in torch.randperm(BLOCK, generator=rng).tolist() if r not in used
    ]
    col_order = torch.randperm(BLOCK, generator=rng).tolist()
    batches = defaultdict(list)
    abstentions = Counter()
    for tile in mapping["tiles"]:
        if not tile["accepted"]:
            continue
        src, tgt, k = tile["source_group"], tile["target_group"], tile["k_block"]
        if not (
            0 <= src < fs.shape[0] and 0 <= tgt < fs.shape[0] and 0 <= k < fs.shape[1]
        ):
            raise ValueError("Tile coordinate outside the weight matrix")
        height = min(BLOCK, n - max(src, tgt) * BLOCK)
        batches[k, height].append(tile)
    results = []
    for (k, height), tiles in sorted(batches.items()):
        free_rows = [r for r in row_order if r < height]
        columns = [c + k * BLOCK for c in col_order if c + k * BLOCK < width]
        nr, nc = min(24, len(free_rows) // 2), min(48, len(columns) // 2)
        if nr == 0 or nc == 0:
            abstentions["insufficient_disjoint_cells"] += len(tiles)
            continue
        rows = _batch(
            (fw, fs, iw, ins),
            torch.tensor([tile["source_group"] for tile in tiles]),
            torch.tensor([tile["target_group"] for tile in tiles]),
            k,
            torch.tensor(free_rows[:nr]),
            torch.tensor(free_rows[nr : 2 * nr]),
            torch.tensor(columns[:nc]),
            torch.tensor(columns[nc : 2 * nc]),
        )
        for row, tile in zip(rows, tiles):
            row["mutual"] = tile["mutual"]
        results.extend(rows)
    return {
        "summary": {
            "all_tiles": len(mapping["tiles"]),
            "accepted_tiles": sum(len(b) for b in batches.values()),
            "skipped": dict(abstentions),
            "accepted": _summary(results),
            "reciprocal": _summary([r for r in results if r["mutual"]]),
        },
        "comparison": "All relative errors use native INT8 energy at target_group. Only fitted_tile_scale learns a coefficient.",
        "sampling": {
            "seed": seed,
            "unused_row_order": row_order,
            "column_order": col_order,
            "max_rows_per_split": 24,
            "max_columns_per_split": 48,
        },
        "tiles": results,
    }
