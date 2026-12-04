"""Find FP8-to-INT8 output-group matches at fixed within-group and input coordinates."""

import math
from collections import Counter

import torch
from verify_generic_l35_up_reference import BLOCK


def _directions(fit, holdout):
    """Select on discovery data alone, then score those choices on the holdout."""
    values, indices = fit.topk(2, dim=1)
    held = holdout[torch.arange(len(fit)), indices[:, 0]].tolist()
    records = []
    for source, (pair, ids, validation) in enumerate(
        zip(values.tolist(), indices.tolist(), held)
    ):
        best, runner = pair
        margin = best - runner if math.isfinite(runner) else None
        records.append(
            {
                "source_group": source,
                "target_group": ids[0] if math.isfinite(best) else None,
                "runner_up_group": ids[1] if margin is not None else None,
                "source_discovery_cosine": best if math.isfinite(best) else None,
                "source_holdout_cosine": validation
                if math.isfinite(validation)
                else None,
                "runner_up_discovery_cosine": runner if margin is not None else None,
                "discovery_margin": margin,
                "accepted": best >= 0.90
                and validation >= 0.90
                and margin is not None
                and margin >= 0.10,
            }
        )
    return records


def _classify(fit, holdout):
    forward = _directions(fit, holdout)
    reverse = _directions(fit.T, holdout.T)
    for row in forward:
        target = row["target_group"]
        back = reverse[target] if target is not None else {}
        row["reverse_best_source"] = back.get("target_group")
        row["mutual"] = bool(
            row["accepted"]
            and back["accepted"]
            and back["target_group"] == row["source_group"]
        )
    return forward, sum(r["accepted"] for r in reverse)


def _signatures(proj, rows, mask, columns):
    values = proj.sample(rows.flatten().clamp_max(proj.shape[0] - 1), columns)
    values = values.float().reshape(*rows.shape, len(columns))
    norms = values.norm(dim=2, keepdim=True)
    valid = mask & (norms[:, :, 0] > 0)
    unit = torch.where(valid[:, :, None], values / norms.clamp_min(1e-30), 0.0)
    return unit.flatten(1), valid.float()


def _scores(fp8, int8, rows, columns, exclude):
    in_range = rows < fp8.shape[0]
    left, left_mask = _signatures(fp8, rows, in_range & ~exclude, columns)
    right, right_mask = _signatures(int8, rows, in_range, columns)
    pairs = left_mask @ right_mask.T
    score = ((left @ right.T) / pairs.clamp_min(1)).clamp(-1, 1)
    # Average per-row unit-vector cosines. Zero rows at either endpoint and
    # missing coordinates of a partial physical tile carry no vote.
    return score.masked_fill(pairs < 4, -torch.inf)


def _group_score(cubes):
    stack = torch.stack(cubes)
    valid = stack.isfinite()
    coverage = valid.sum(dim=0)
    means = stack.masked_fill(~valid, 0).sum(dim=0) / coverage.clamp_min(1)
    return means.masked_fill(coverage < math.ceil(0.75 * len(cubes)), -torch.inf)


def _summary(records, group_count, reverse_accepted):
    selected = [r for r in records if r["accepted"]]
    destinations = {(r.get("k_block"), r["target_group"]) for r in selected}
    offsets = Counter(
        (r["target_group"] - r["source_group"]) % group_count for r in selected
    )
    return {
        "tested": len(records),
        "forward_accepted": len(selected),
        "reverse_accepted": reverse_accepted,
        "mutual_accepted": sum(r["mutual"] for r in selected),
        "distinct_accepted_destinations": len(destinations),
        "forward_collisions": len(selected) - len(destinations),
        "identity_accepted": sum(
            r["source_group"] == r["target_group"] for r in selected
        ),
        "forward_offset_histogram_mod_groups": dict(sorted(offsets.items())),
    }


@torch.inference_mode()
def map_tiles(fp8_up, int8_up, *, excluded_rows=(), seed=35128):
    """Search all output groups within each fixed K tile; never move within-group row offsets."""
    n, width = fp8_up.shape
    if fp8_up.shape != int8_up.shape or n <= BLOCK or width < 8:
        raise ValueError(
            "Need aligned up matrices with at least two output groups and eight features"
        )
    group_count = math.ceil(n / BLOCK)
    groups_start = torch.arange(group_count)[:, None] * BLOCK
    all_rows = groups_start + torch.arange(BLOCK)
    seen = torch.zeros(group_count * BLOCK, dtype=torch.bool)
    excluded = torch.as_tensor(sorted(set(excluded_rows)), dtype=torch.long)
    if excluded.numel() and (excluded.min() < 0 or excluded.max() >= n):
        raise ValueError("Archived source row outside the up matrix")
    seen[excluded] = True
    seen = seen.reshape(group_count, BLOCK)
    physical_rows = all_rows < n
    fresh = physical_rows & ~seen
    # Small fixtures may already have queried the entire matrix. Mark every
    # such group; the fit/holdout separation within this experiment still holds.
    fallback = fresh.sum(1) < physical_rows.sum(1).clamp_max(16)
    seen[fallback] = False
    gen = torch.Generator().manual_seed(seed)
    offsets = torch.randperm(BLOCK, generator=gen)
    fit_rows = offsets[:24].sort().values
    hold_rows = offsets[24:48].sort().values
    fit_scores, held_scores, tiles, splits = [], [], [], []
    reverse_count = 0
    complete_tiles = 0
    skipped = []
    for k, start in enumerate(range(0, width, BLOCK)):
        length = min(BLOCK, width - start)
        if length < 8:
            skipped.append(k)
            continue
        order = torch.randperm(length, generator=gen) + start
        count = min(32, length // 2)
        fit_cols, hold_cols = (
            order[:count].sort().values,
            order[count : 2 * count].sort().values,
        )
        splits.append(
            {
                "k_block": k,
                "fit_columns": fit_cols.tolist(),
                "holdout_columns": hold_cols.tolist(),
            }
        )
        fit = _scores(
            fp8_up, int8_up, groups_start + fit_rows, fit_cols, seen[:, fit_rows]
        )
        held = _scores(
            fp8_up, int8_up, groups_start + hold_rows, hold_cols, seen[:, hold_rows]
        )
        records, rev = _classify(fit, held)
        complete_tiles += int(all(r["mutual"] for r in records))
        tiles.extend({**r, "k_block": k} for r in records)
        reverse_count += rev
        fit_scores.append(fit)
        held_scores.append(held)

    groups, reverse_groups = _classify(
        _group_score(fit_scores), _group_score(held_scores)
    )
    agree_all, competing, incomplete = 0, 0, 0
    # Tiles are emitted in K-major, output-group-minor order.
    for group in groups:
        observations = tiles[group["source_group"] :: group_count]
        counts = Counter(r["target_group"] for r in observations if r["mutual"])
        group["mutual_k_target_histogram"] = dict(sorted(counts.items()))
        group["mutual_k_count"] = sum(counts.values())
        agree_all += int(len(counts) == 1 and sum(counts.values()) == len(observations))
        competing += int(len(counts) > 1)
        incomplete += int(sum(counts.values()) < len(observations))
    return {
        "summary": {
            "output_groups": group_count,
            "tested_k_blocks": len(splits),
            "whole_group": _summary(groups, group_count, reverse_groups),
            "per_tile": _summary(tiles, group_count, reverse_count),
            "k_blocks_with_complete_mutual_bijection": complete_tiles,
            "groups_one_mutual_target_for_all_tested_k": agree_all,
            "groups_more_than_one_mutual_target_across_k": competing,
            "groups_missing_mutual_matches_in_any_tested_k": incomplete,
        },
        "sampling": {
            "seed": seed,
            "fit_row_offsets": fit_rows.tolist(),
            "holdout_row_offsets": hold_rows.tolist(),
            "k_column_splits": splits,
            "untested_short_k_blocks": skipped,
            "excluded_prior_source_rows": excluded.tolist(),
            "groups_relaxing_exclusion_due_to_too_few_fresh_rows": torch.where(
                fallback
            )[0].tolist(),
        },
        "thresholds": {
            "min_positive_discovery_and_holdout_cosine": 0.90,
            "min_discovery_margin": 0.10,
            "min_nonzero_row_pairs_per_tile_score": 4,
            "min_scored_k_fraction_per_group": 0.75,
        },
        "groups": groups,
        "tiles": tiles,
    }
