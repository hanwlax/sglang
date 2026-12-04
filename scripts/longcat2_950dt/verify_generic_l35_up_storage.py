"""Look for simple coordinate repackings of effective LongCat up weights on CPU."""

import torch


def _layouts(rows, cols, shape):
    """For a logical up coordinate, return its hypothesized physical destination."""
    n, h = shape
    r, c = rows[:, None], cols[None, :]
    yield "identity", r, c, None
    offset = c * n + r
    yield "column_major_flat_buffer", offset // h, offset % h, None
    for axis, index, size in (("ffn", r, n), ("hidden", c, h)):
        for ranks in (2, 4, 8):
            for block in (1, 128):
                if size % (ranks * block) or size <= ranks * block:
                    continue
                shard = size // ranks
                rank = index // shard
                within = index % shard
                packed = ((within // block) * ranks + rank) * block + within % block
                rr, cc = (packed, c) if axis == "ffn" else (r, packed)
                yield f"{axis}_rank{ranks}_interleave{block}", rr, cc, None

    # Model a combined gate/up buffer saved as two contiguous, equally sized keys.
    # Interleave blocks per channel, per FP8 group, or per tensor-parallel shard.
    for block in sorted({1, 128, n // 8}):
        if not block or n % block or block >= n:
            continue
        for up_slot in (0, 1):
            offset = (2 * (r // block) + up_slot) * block + r % block
            yield f"gate_up_block{block}_up_slot{up_slot}", offset % n, c, offset < n


def _paired(matrix, rows, cols):
    # Projection.sample decodes Cartesian products. Bound scratch space even for
    # rectangular transpose candidates generating many unique coordinates.
    uniq_r, ri = rows.unique(return_inverse=True)
    uniq_c, ci = cols.unique(return_inverse=True)
    if uniq_r.numel() * uniq_c.numel() <= 262144:
        return matrix.sample(uniq_r, uniq_c)[ri, ci]
    return torch.cat(
        [_paired(matrix, r, c) for r, c in zip(rows.split(512), cols.split(512))]
    )


def _read(target, rows, cols, gate):
    rows, cols = torch.broadcast_tensors(rows, cols)
    if gate is None:
        return _paired(target["up_proj"], rows.flatten(), cols.flatten()).double()
    select = gate.expand_as(rows).flatten()
    result = torch.empty(select.numel(), dtype=torch.float64)
    for name, mask in (("gate_proj", select), ("up_proj", ~select)):
        if mask.any():
            result[mask] = _paired(
                target[name], rows.flatten()[mask], cols.flatten()[mask]
            ).double()
    return result


def _stats(left, right):
    left_norm, right_norm = left.norm().item(), right.norm().item()
    dot = torch.dot(left, right).item()
    cosine = (
        max(-1.0, min(1.0, dot / (left_norm * right_norm)))
        if left_norm and right_norm
        else None
    )
    gain = dot / right_norm**2 if right_norm else None
    return cosine, gain


def _direction(source, target, discovery, holdout):
    matrix = source["up_proj"]
    left = matrix.sample(*discovery).flatten().double()
    scores = {}
    for name, r, c, gate in _layouts(*discovery, matrix.shape):
        cosine, gain = _stats(left, _read(target, r, c, gate))
        scores[name] = {"layout": name, "fit_cosine": cosine, "fit_gain": gain}
    names = sorted(
        scores,
        key=lambda k: (
            abs(scores[k]["fit_cosine"]) if scores[k]["fit_cosine"] is not None else -1
        ),
        reverse=True,
    )[:5]
    left = matrix.sample(*holdout).flatten().double()
    norm = left.norm().item()
    for name, r, c, gate in _layouts(*holdout, matrix.shape):
        if name not in names and name != "identity":
            continue
        right = _read(target, r, c, gate)
        gain = scores[name]["fit_gain"]
        scores[name].update(
            heldout_cosine=_stats(left, right)[0],
            heldout_relative_l2=(left - right).norm().item() / norm if norm else None,
            heldout_relative_l2_after_fit_gain=(
                (left - gain * right).norm().item() / norm
                if norm and gain is not None
                else None
            ),
        )
    return {
        "tested": len(scores),
        "identity": scores["identity"],
        "best": [scores[name] for name in names],
    }


@torch.inference_mode()
def storage_candidates(source, target, *, seed=35071):
    """Test both directions. Each relative error is normalized by the source up norm."""
    shape = source["up_proj"].shape
    if min(shape) < 2 or any(
        cat[key].shape != shape
        for cat in (source, target)
        for key in ("gate_proj", "up_proj")
    ):
        raise ValueError("Expected corresponding gate/up matrices of the same shape")
    rng = torch.Generator().manual_seed(seed)
    nfit = min(96, shape[0] // 2)
    hfit = min(96, shape[1] // 2)
    rows = torch.randperm(shape[0], generator=rng)[: 2 * nfit]
    cols = torch.randperm(shape[1], generator=rng)[: 2 * hfit]
    discovery = (rows[:nfit], cols[:hfit])
    holdout = (rows[nfit:], cols[hfit:])
    return {
        "seed": seed,
        "rows_and_cols_per_split": [nfit, hfit],
        "source_up_on_target": _direction(source, target, discovery, holdout),
        "target_up_on_source": _direction(target, source, discovery, holdout),
    }
