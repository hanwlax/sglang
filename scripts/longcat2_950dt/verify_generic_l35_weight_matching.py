"""Test whether FFN channel order and scaling explain cross-checkpoint weight differences."""

import math
from statistics import median

import torch


def _sample(matrix, rows, columns):
    values = matrix.sample(rows, columns).float()
    if values.shape != (len(rows), len(columns)) or not torch.isfinite(values).all():
        raise ValueError("Unexpected shape or nonfinite checkpoint sample")
    return values


def _row_stats(left, right, factor=None):
    # Test left ~= factor * right. When supplied, the factor was estimated
    # on other data (the discovery subset of up, including for down).
    left, right = left.double(), right.double()
    lnorm = left.norm(dim=1)
    rnorm = right.norm(dim=1)
    dot = (left * right).sum(dim=1)
    valid = (lnorm > 0) & (rnorm > 0)
    cosine = torch.where(valid, dot / (lnorm * rnorm), float("nan"))
    slope = torch.where(valid, dot / rnorm.square(), float("nan"))
    scale = slope if factor is None else factor
    rel = (left - scale[:, None] * right).norm(dim=1) / lnorm
    return {
        "cosine": cosine.clamp(-1, 1),
        "fitted_factor": slope,
        "relative_error": torch.where(valid, rel, float("nan")),
    }


def _pair_tests(left, right, source_rows, matched, columns, factors):
    sample = _sample(left, source_rows, columns)
    target_ids, inverse = torch.cat((source_rows, matched)).unique(return_inverse=True)
    targets = _sample(right, target_ids, columns)
    same_rows, match_rows = inverse.chunk(2)
    return {
        "same_index": _row_stats(sample, targets[same_rows], factors),
        "mapped": _row_stats(sample, targets[match_rows], factors),
    }


def _summary_stat(vector, *, absolute=False):
    values = [v for v in vector.tolist() if math.isfinite(v)]
    if absolute:
        values = [abs(v) for v in values]
    return median(values) if values else None


def _value(vector, i):
    v = vector[i].item()
    return v if math.isfinite(v) else None


@torch.inference_mode()
def match_channels(source, target, *, seed=71):
    """Match sampled source up rows to all target rows. Down must be in [FFN,H] order."""
    up = source["up_proj"]
    n, width = up.shape
    if min(n, width) < 2:
        raise ValueError(
            "Channel search requires at least two channels and two features"
        )
    for key in ("up_proj", "gate_proj", "down_proj"):
        if target[key].shape != source[key].shape or source[key].shape[0] != n:
            raise ValueError(f"Checkpoint FFN dimensions disagree for {key}")
    rng = torch.Generator().manual_seed(seed)
    query = torch.randperm(n, generator=rng)[: min(192, n)].sort().values
    feature_order = torch.randperm(width, generator=rng)
    nfit = min(256, width // 2)
    fit_cols = feature_order[:nfit].sort().values
    held_cols = feature_order[nfit:].sort().values
    left = _sample(up, query, fit_cols)
    unit_left = torch.nn.functional.normalize(left, dim=1)
    # 192 x 12,288 scores for LongCat. Decode only a small target tile at a time.
    scores = torch.empty((len(query), n))
    for start in range(0, n, 1024):
        rows = torch.arange(start, min(n, start + 1024))
        right = _sample(target["up_proj"], rows, fit_cols)
        score = (
            (unit_left @ torch.nn.functional.normalize(right, dim=1).T)
            .abs()
            .clamp_max_(1)
        )
        score[:, right.norm(dim=1) == 0] = -torch.inf
        scores[:, start : start + len(rows)] = score
    scores[left.norm(dim=1) == 0] = -torch.inf
    best, matched = scores.max(dim=1)
    scores.scatter_(1, matched[:, None], -torch.inf)
    runner_up, next_match = scores.max(dim=1)
    discovery = _row_stats(left, _sample(target["up_proj"], matched, fit_cols))
    scale = discovery["fitted_factor"]

    held = _pair_tests(up, target["up_proj"], query, matched, held_cols, scale)
    gate = _pair_tests(
        source["gate_proj"],
        target["gate_proj"],
        query,
        matched,
        torch.arange(source["gate_proj"].shape[1]),
        torch.ones_like(scale),
    )
    down = _pair_tests(
        source["down_proj"],
        target["down_proj"],
        query,
        matched,
        torch.arange(source["down_proj"].shape[1]),
        scale.reciprocal(),
    )
    # SiLU(gate) * up allows signed rescaling of up, if down compensates.
    # A scale or sign change to gate does not generally preserve SiLU(gate).
    cut_cos, cut_margin, cut_error = 0.90, 0.10, 0.15
    margin = best - runner_up
    strong = (
        (best >= cut_cos)
        & (runner_up.isfinite() & (margin >= cut_margin))
        & (scale.sign() * held["mapped"]["cosine"] >= cut_cos)
    )
    up_ok = strong & (held["mapped"]["relative_error"] <= cut_error)
    gate_ok = strong & (gate["mapped"]["relative_error"] <= cut_error)
    down_ok = strong & (down["mapped"]["relative_error"] <= cut_error)
    joint = up_ok & gate_ok & down_ok
    rows = []
    for i, index in enumerate(query.tolist()):
        found = bool(best[i].isfinite())
        row = {
            "source_channel": index,
            "target_channel": int(matched[i]) if found else None,
            "best_fit_abs_cosine": _value(best, i),
            "runner_up_channel": int(next_match[i])
            if runner_up[i].isfinite()
            else None,
            "runner_up_abs_cosine": _value(runner_up, i),
            "fit_margin": _value(margin, i),
            "up_factor_source_over_target_fit": _value(scale, i) if found else None,
            "strong_match": bool(strong[i]),
            "joint_consistent": bool(joint[i]),
        }
        for label, stat in (("up_heldout", held), ("gate", gate), ("down", down)):
            row[label] = {
                "same_index_cosine": _value(stat["same_index"]["cosine"], i),
                "mapped_cosine": _value(stat["mapped"]["cosine"], i) if found else None,
                "mapped_relative_error": _value(stat["mapped"]["relative_error"], i)
                if found
                else None,
            }
        rows.append(row)
    distinct = matched[strong].unique().numel()
    return {
        "summary": {
            "query_count": len(query),
            "target_count": n,
            "strong_matches": int(strong.sum()),
            "same_index_strong_matches": int((strong & (query == matched)).sum()),
            "negative_up_factor_strong_matches": int((strong & (scale < 0)).sum()),
            "distinct_targets_among_strong": distinct,
            "repeated_targets_among_strong": int(strong.sum()) - distinct,
            "strong_with_up_scale_validated": int(up_ok.sum()),
            "strong_with_unchanged_mapped_gate": int(gate_ok.sum()),
            "strong_with_reciprocal_mapped_down": int(down_ok.sum()),
            "joint_up_gate_down_consistent": int(joint.sum()),
            "median_best_fit_abs_cosine": _summary_stat(best),
            "median_heldout_cosine_abs": _summary_stat(
                held["mapped"]["cosine"][best.isfinite()], absolute=True
            ),
            "median_same_index_heldout_cosine_abs": _summary_stat(
                held["same_index"]["cosine"], absolute=True
            ),
        },
        "seed": seed,
        "discovery_input_columns": fit_cols.tolist(),
        "heldout_input_column_count": len(held_cols),
        "thresholds": {
            "min_discovery_and_sign_aligned_heldout_cosine": cut_cos,
            "min_best_minus_runner_up_abs_cosine": cut_margin,
            "max_relative_l2_for_joint_check": cut_error,
        },
        "rows": rows,
    }
