"""Check the L35 up tensors against offline, same-release FP8 provenance."""

from pathlib import Path
from time import monotonic

from checkpoint_checksums import read_sha256sums as _manifest
from checkpoint_checksums import relative_shard_name as _relative
from verify_generic_l35_branches import file_sha, read_json
from verify_generic_l35_dense import digest
from verify_generic_l35_up_tiles import compare_copy_operands
from verify_generic_l35_weight_catalog import WeightCatalog
from verify_generic_l35_weight_layout import TARGET


def _file_id(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _shards(root, up, cache):
    index = read_json(root / "model.safetensors.index.json")["weight_map"]
    shards = {}
    names = {}
    for role in ("weight", "scale"):
        key = up.metadata[f"{role}_key"]
        name = _relative(index[key])
        names[role] = name
        path = (root / name).resolve(strict=True)
        if path != Path(up.metadata[f"{role}_shard"]):
            raise ValueError(f"Index or shard link changed while examining {key}")
        identity = _file_id(path)
        if identity not in cache:
            started = monotonic()
            checksum = file_sha(path)
            if _file_id(path) != identity:
                raise ValueError(f"Shard changed during SHA-256 read: {path}")
            cache[identity] = checksum, monotonic() - started
        record = shards.setdefault(
            name,
            {
                "resolved_path": str(path),
                "bytes": identity[2],
                "sha256": cache[identity][0],
                "tensor_keys": [],
            },
        )
        record["tensor_keys"].append(key)
    return shards, names


def audit_shard_sources(
    model_path, up, raw_groups, *, sha256_manifest=None, reference_fp8=None
):
    """Hash the indexed local shard(s), optionally checking a GNU manifest and a second copy."""
    root = Path(model_path).resolve(strict=True)
    cache = {}
    local, local_names = _shards(root, up, cache)
    entries, manifest = {}, None
    if sha256_manifest is not None:
        entries, manifest = _manifest(Path(sha256_manifest).resolve(strict=True))
    for name, row in local.items():
        expected = entries.get(name)
        if manifest is None:
            status = "not_provided"
        elif expected is None:
            status = "not_listed"
        else:
            status = "match" if row["sha256"] == expected else "mismatch"
        row.update(manifest_status=status, expected_sha256=expected)
    statuses = {row["manifest_status"] for row in local.values()}
    if manifest is None:
        status = "not_provided"
    elif "mismatch" in statuses:
        status = "mismatch"
    elif "not_listed" in statuses:
        status = "incomplete"
    else:
        status = "match"

    reference = None
    if reference_fp8 is not None:
        ref_root = Path(reference_fp8).resolve(strict=True)
        reader = WeightCatalog(ref_root, "fp8")
        other = reader.matrix(TARGET)
        reference = compare_copy_operands(up, "fp8", raw_groups, other, reader.metadata)
        ref_shards, ref_names = _shards(ref_root, other, cache)
        reference["shards"] = ref_shards
        reference["tensor_bytes"] = {}
        for role, a, b in zip(
            ("weight", "scale"),
            up.encoded_operands(),
            other.encoded_operands(),
            strict=True,
        ):
            left, right = digest(a), digest(b)
            same = a.dtype == b.dtype and a.shape == b.shape and left == right
            reference["tensor_bytes"][role] = {
                "local_sha256": left,
                "reference_sha256": right,
                "local_dtype": str(a.dtype),
                "reference_dtype": str(b.dtype),
                "local_shape": list(a.shape),
                "reference_shape": list(b.shape),
                "equal": same,
            }
            reference["summary"][f"{role}_tensor_equal"] = same
            local_shard, ref_shard = (
                local[local_names[role]],
                ref_shards[ref_names[role]],
            )
            reference["summary"][f"{role}_shard_bytes_equal"] = (
                local_shard["bytes"] == ref_shard["bytes"]
                and local_shard["sha256"] == ref_shard["sha256"]
            )
        present = {group["codes_sha256"] for group in raw_groups}
        reference["reference_code_groups_absent_from_local"] = [
            group["group"]
            for group in reference["copy_raw_hashes"]
            if group["codes_sha256"] not in present
        ]
    return {
        "local_shards": local,
        "sha256_manifest": manifest,
        "manifest_status": status,
        "reference": reference,
        "hashing": {
            "unique_files": len(cache),
            "bytes_read": sum(identity[2] for identity in cache),
            "elapsed_s": round(sum(seconds for _, seconds in cache.values()), 3),
        },
    }
