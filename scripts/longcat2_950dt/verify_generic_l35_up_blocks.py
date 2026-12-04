"""Cross-fit a single gain or 128-column gains for previously paired L35 up rows."""

import math
from statistics import median

import torch
from verify_generic_l35_up_reference import BLOCK
from verify_generic_l35_weight_matching import _row_stats, _sample, _value


def _partition(width, discovery, seed):
    excluded = torch.zeros(width, dtype=torch.bool)
    if len(set(discovery)) != len(discovery) or any(
        i < 0 or i >= width for i in discovery
    ):
        raise ValueError("Invalid archived discovery columns")
    excluded[discovery] = True
    generator = torch.Generator().manual_seed(seed)
    pieces = []
    skipped = []
    for start in range(0, width, BLOCK):
        available = torch.where(~excluded[start : start + BLOCK])[0] + start
        if len(available) < 2:
            skipped.extend(available.tolist())
            continue
        permuted = available[torch.randperm(len(available), generator=generator)]
        fit, test = permuted.split(
            [len(permuted) // 2, len(permuted) - len(permuted) // 2]
        )
        pieces.append((fit, test))
    if not pieces:
        raise ValueError("Need at least two unused coordinates in one block")
    return pieces, skipped


def _summarize(rows):
    def values(key):
        return [row[key] for row in rows if row[key] is not None]

    def med(key):
        data = values(key)
        return median(data) if data else None

    def rate(key, condition):
        data = values(key)
        return sum(condition(v) for v in data) / len(data) if data else None

    return {
        "rows": len(rows),
        "global_evaluable": len(values("global_rel_l2")),
        "block_evaluable": len(values("block_rel_l2")),
        "trim_evaluable": len(values("trimmed_aligned_cosine")),
        "median_global_factor": med("global_factor"),
        "median_test_cosine": med("test_cosine"),
        "median_best_possible_single_gain_rel_l2_on_test": med(
            "single_gain_lower_bound"
        ),
        "median_global_rel_l2": med("global_rel_l2"),
        "median_block_rel_l2": med("block_rel_l2"),
        "fraction_global_rel_l2_le_0_15": rate("global_rel_l2", lambda v: v <= 0.15),
        "fraction_block_rel_l2_le_0_15": rate("block_rel_l2", lambda v: v <= 0.15),
        "fraction_block_improves_rel_l2_by_0_05": rate(
            "absolute_improvement", lambda v: v >= 0.05
        ),
        "median_trimmed_aligned_cosine": med("trimmed_aligned_cosine"),
        "fraction_trimmed_aligned_cosine_ge_0_90": rate(
            "trimmed_aligned_cosine", lambda v: v >= 0.9
        ),
        "median_trimmed_source_energy_fraction": med("trimmed_source_energy_fraction"),
        "median_trimmed_target_energy_fraction": med("trimmed_target_energy_fraction"),
        "median_nonzero_support_jaccard": med("nonzero_support_jaccard"),
    }


def _row_fits(left, right, pieces):
    fit_cols, test_cols = (torch.cat(cols) for cols in zip(*pieces))
    lfit, rfit = left[:, fit_cols], right[:, fit_cols]
    ltest, rtest = left[:, test_cols], right[:, test_cols]
    factor = (lfit * rfit).sum(1) / rfit.square().sum(1)
    global_stats = _row_stats(ltest, rtest, factor)
    predictions = []
    unfitted = torch.zeros(len(left), dtype=torch.int)
    for fit, test in pieces:
        lblock, rblock = left[:, fit], right[:, fit]
        energy = rblock.square().sum(1)
        # A block with zero training predictor has no identifiable gain. Its
        # held-out prediction is still well-defined if the predictor there is zero.
        prediction = ((lblock * rblock).sum(1) / energy)[:, None] * right[:, test]
        missing = energy == 0
        unfitted += missing
        prediction[missing & (right[:, test] == 0).all(1)] = 0
        predictions.append(prediction)
    block_error = (ltest - torch.cat(predictions, 1)).norm(dim=1) / ltest.norm(dim=1)

    # Sensitivity to a small number of extremes. Exclude the union of each
    # endpoint's largest 1% by absolute value. This never reselects a matched row.
    k = max(1, math.ceil(ltest.shape[1] * 0.01))
    keep = torch.ones_like(ltest, dtype=torch.bool)
    for side in (ltest, rtest):
        indices = side.abs().argsort(dim=1, descending=True, stable=True)[:, :k]
        keep.scatter_(1, indices, False)
    ltrim, rtrim = ltest * keep, rtest * keep
    aligned = _row_stats(ltrim, rtrim)["cosine"] * factor.sign()
    trimmed_cos = torch.where(factor.isfinite() & (factor != 0), aligned, float("nan"))
    lnz, rnz = ltest != 0, rtest != 0
    return {
        "global_factor": factor,
        "test_cosine": global_stats["cosine"],
        "single_gain_lower_bound": (1 - global_stats["cosine"].square())
        .clamp_min(0)
        .sqrt(),
        "global_rel_l2": global_stats["relative_error"],
        "block_rel_l2": block_error,
        "absolute_improvement": global_stats["relative_error"] - block_error,
        "blocks_without_fit_signal": unfitted,
        "trimmed_aligned_cosine": trimmed_cos,
        "trimmed_source_energy_fraction": ltrim.square().sum(1) / ltest.square().sum(1),
        "trimmed_target_energy_fraction": rtrim.square().sum(1) / rtest.square().sum(1),
        "nonzero_support_jaccard": (lnz & rnz).sum(1).double() / (lnz | rnz).sum(1),
    }


@torch.inference_mode()
def analyze_row_fits(left, right, matching, *, same_index_only=False, seed=20722):
    """Use the original FP8->INT8 row pairs and leave its discovery columns out of both sets."""
    if tuple(left.shape) != tuple(right.shape):
        raise ValueError("Weight shapes disagree")
    n, width = left.shape
    archived = matching["rows"]
    queries = [row["source_channel"] for row in archived]
    if (
        not queries
        or len(set(queries)) != len(queries)
        or any(i < 0 or i >= n for i in queries)
    ):
        raise ValueError("Invalid archived source rows")
    discovery = matching["discovery_input_columns"]
    pieces, skipped = _partition(width, discovery, seed)
    query = torch.tensor(queries)
    columns = torch.arange(width)
    source = _sample(left, query, columns).double()
    summaries, details = {}, {}
    for mode in ["same_index"] if same_index_only else ["mapped", "same_index"]:
        records = []
        pairs = [
            (
                i,
                row["source_channel"]
                if mode == "same_index"
                else row["target_channel"],
            )
            for i, row in enumerate(archived)
        ]
        pairs = [(i, j) for i, j in pairs if j is not None]
        if pairs:
            indices, targets = zip(*pairs)
            target = _sample(right, torch.tensor(targets), columns).double()
            stats = _row_fits(source[list(indices)], target, pieces)
            for ix, (i, j) in enumerate(pairs):
                records.append(
                    {
                        "source_channel": queries[i],
                        "target_channel": j,
                        "archived_strong": archived[i]["strong_match"],
                        **{key: _value(vector, ix) for key, vector in stats.items()},
                    }
                )
        details[mode] = records
        summaries[mode] = {
            "all": _summarize(records),
            "archived_strong": _summarize([r for r in records if r["archived_strong"]]),
        }
    return {
        "sample": {
            "source_query_count": len(queries),
            "block_width": BLOCK,
            "seed": seed,
            "excluded_discovery_columns": discovery,
            "fit_columns": torch.cat([f for f, _ in pieces]).tolist(),
            "test_columns": torch.cat([t for _, t in pieces]).tolist(),
            "skipped_insufficient_block_columns": skipped,
            "trim_fraction_per_endpoint": 0.01,
        },
        "summary": summaries,
        "rows": details,
    }
