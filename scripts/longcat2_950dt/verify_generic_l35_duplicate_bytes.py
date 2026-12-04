"""Verify repeated FP8 group bytes and locate their boundaries in one safetensors shard."""

import hashlib
import json
import math
import os
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

CHUNK = 1024 * 1024


def _read_at(stream, position, n):
    stream.seek(position)
    data = stream.read(n)
    if len(data) != n:
        raise ValueError(
            f"Short read at byte {position}, expected {n}, got {len(data)}"
        )
    return data


def _unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key in safetensors header")
    return result


def _header(stream):
    size = os.fstat(stream.fileno()).st_size
    length = int.from_bytes(_read_at(stream, 0, 8), "little")
    if not 0 < length <= min(100_000_000, size - 8):
        raise ValueError("Invalid safetensors header length")
    table = json.loads(_read_at(stream, 8, length), object_pairs_hook=_unique_keys)
    data_start = 8 + length
    tensors = {}
    for key, value in table.items():
        if key == "__metadata__":
            continue
        offsets, shape = value["data_offsets"], value["shape"]
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(i) is not int for i in offsets)
            or not 0 <= offsets[0] <= offsets[1] <= size - data_start
            or not isinstance(shape, list)
            or any(type(i) is not int or i < 0 for i in shape)
        ):
            raise ValueError(f"Invalid safetensors metadata for {key}")
        tensors[key] = {
            "dtype": value["dtype"],
            "shape": shape,
            "start": data_start + offsets[0],
            "end": data_start + offsets[1],
        }
    cursor = data_start
    for lo, hi in sorted((t["start"], t["end"]) for t in tensors.values()):
        if lo != cursor:
            raise ValueError(
                "Non-contiguous or overlapping tensor data in safetensors shard"
            )
        cursor = hi
    if cursor != size:
        raise ValueError("Safetensors header does not cover the shard")
    return {"data_start": data_start, "shard_size": size, "tensors": tensors}


def read_shard_header(path):
    """Tensor intervals use absolute, half-open file byte offsets."""
    with Path(path).open("rb") as stream:
        return _header(stream)


def _seeds(classes):
    # Link consecutive occurrences, keeping every repeated group connected
    # without materializing every pair within a long equal group class.
    by_distance = defaultdict(list)
    for ids in classes:
        for left, right in pairwise(ids):
            by_distance[right - left].append(left)
    for delta, starts in sorted(by_distance.items()):
        starts.sort()
        first = last = starts[0]
        for row in starts[1:]:
            if row != last + 1:
                yield first, last + 1, delta
                first = row
            last = row
        yield first, last + 1, delta


def _extend(stream, a, b, size, limit, *, backward):
    """From the two seed boundaries, compare bytes outwards, nearest first."""
    available = a if backward else size - b
    matched = 0
    while matched < min(available, limit):
        width = min(CHUNK, available - matched, limit - matched)
        shift = -matched - width if backward else matched
        left = _read_at(stream, a + shift, width)
        right = _read_at(stream, b + shift, width)
        if left != right:
            x, y = (reversed(left), reversed(right)) if backward else (left, right)
            for j, (v, w) in enumerate(zip(x, y)):
                if v != w:
                    return {
                        "reason": "unequal_bytes",
                        "extended_bytes": matched + j,
                        "first_unequal_bytes": [v, w],
                    }
        matched += width
    if matched == available:
        return {"reason": "file_edge", "extended_bytes": matched}
    # One lookahead distinguishes an exact boundary from a capped equal run.
    shift = -matched - 1 if backward else matched
    left = _read_at(stream, a + shift, 1)[0]
    right = _read_at(stream, b + shift, 1)[0]
    if left != right:
        return {
            "reason": "unequal_bytes",
            "extended_bytes": matched,
            "first_unequal_bytes": [left, right],
        }
    return {"reason": "extension_limit", "extended_bytes": matched}


def _copy_info(lo, hi, base, meta):
    touches = []
    if lo < meta["data_start"]:
        touches.append(
            {
                "part": "safetensors_header",
                "file_interval": [lo, min(hi, meta["data_start"])],
            }
        )
    for name, tensor in sorted(
        meta["tensors"].items(), key=lambda item: item[1]["start"]
    ):
        start = max(lo, tensor["start"])
        end = min(hi, tensor["end"])
        if start < end:
            touches.append({"tensor_key": name, "file_interval": [start, end]})
    return {
        "file_interval": [lo, hi],
        "relative_to_weight": [lo - base, hi - base],
        "touches": touches,
    }


def duplicate_extents(
    path, weight_key, archived_groups, *, group_rows=128, extension_limit=64 * CHUNK
):
    """Hash all archived groups, re-read repeated seeds, and extend across tensor boundaries."""
    if group_rows < 1 or extension_limit < 0:
        raise ValueError("Expected positive group size and nonnegative extension limit")
    ranges = []
    with Path(path).open("rb") as stream:
        initial = os.fstat(stream.fileno())
        meta = _header(stream)
        tensor = meta["tensors"][weight_key]
        if tensor["dtype"] not in {"F8_E4M3", "F8_E4M3FN"} or len(tensor["shape"]) != 2:
            raise ValueError(
                f"Expected a two-dimensional, byte-sized E4M3 weight for {weight_key}"
            )
        n, k = tensor["shape"]
        lo, hi = tensor["start"], tensor["end"]
        if min(n, k) <= 0 or hi - lo != n * k:
            raise ValueError("FP8 up shape and encoded size disagree")
        groups = math.ceil(n / group_rows)
        if len(archived_groups) != groups:
            raise ValueError("Wrong number of archived group hashes")
        step = group_rows * k
        hashes = defaultdict(list)
        full = hashlib.sha256()
        for i, expected in enumerate(archived_groups):
            start = lo + i * step
            data = _read_at(stream, start, min(step, hi - start))
            value = hashlib.sha256(data).hexdigest()
            if expected["group"] != i or expected["codes_sha256"] != value:
                raise ValueError(
                    f"Physical group {i} disagrees with archived weight codes"
                )
            hashes[value].append(i)
            full.update(data)
        classes = [ids for ids in hashes.values() if len(ids) > 1]
        for first, end, delta in _seeds(classes):
            a, b = lo + first * step, lo + (first + delta) * step
            length = min((end - first) * step, hi - b)
            for offset in range(0, length, CHUNK):
                chunk = min(length - offset, CHUNK)
                if _read_at(stream, a + offset, chunk) != _read_at(
                    stream, b + offset, chunk
                ):
                    raise ValueError(
                        "Duplicate SHA256 seed did not match on direct read"
                    )
            left = _extend(
                stream, a, b, meta["shard_size"], extension_limit, backward=True
            )
            right = _extend(
                stream,
                a + length,
                b + length,
                meta["shard_size"],
                extension_limit,
                backward=False,
            )
            before, after = left["extended_bytes"], right["extended_bytes"]
            ranges.append(
                {
                    "seed_group_intervals": [
                        [first, end],
                        [first + delta, end + delta],
                    ],
                    "seed_equal_bytes": length,
                    "byte_distance": b - a,
                    "equal_bytes": length + before + after,
                    "copies": [
                        _copy_info(p - before, p + length + after, lo, meta)
                        for p in (a, b)
                    ],
                    "left_boundary": left,
                    "right_boundary": right,
                }
            )
        final = os.fstat(stream.fileno())
        if (initial.st_mtime_ns, initial.st_ctime_ns, initial.st_size) != (
            final.st_mtime_ns,
            final.st_ctime_ns,
            final.st_size,
        ):
            raise ValueError("Shard changed during duplicate-byte audit")
    return {
        "tensor": {"key": weight_key, **tensor},
        "shard_size": meta["shard_size"],
        "data_start": meta["data_start"],
        "codes_sha256": full.hexdigest(),
        "group_count": groups,
        "group_rows": group_rows,
        "group_bytes": step,
        "unique_code_groups": len(hashes),
        "duplicate_classes": classes,
        "ranges": ranges,
        "extension_limit_per_side": extension_limit,
        "intervals": "half-open",
    }
