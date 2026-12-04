"""Compare archived L35 FP8 shard digests with independent release metadata, entirely offline."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from time import monotonic

from checkpoint_checksums import read_sha256sums, relative_shard_name
from verify_generic_l35_parallel import save_comparison

UP = "model.layers.35.mlps.0.up_proj"
SHA256 = re.compile(r"[0-9a-f]{64}")
LFS_POINTER = re.compile(
    rb"version https://git-lfs.github.com/spec/v1\n"
    rb"oid sha256:([0-9a-f]{64})\nsize (0|[1-9][0-9]*)\n"
)


def read_evidence(path):
    data = path.read_bytes()
    report = json.loads(data)
    physical = report["physical"]
    tensor = physical["tensor"]
    verified = report["verified_target_operands"]
    checkpoint_files = {
        "config.json": report["checkpoint"]["config_sha256"],
        "model.safetensors.index.json": report["checkpoint"]["index_sha256"],
    }
    if (
        report["checkpoint"]["format"] != "fp8"
        or tensor["key"] != UP + ".weight"
        or verified["scale_key"] != "weight_scale_inv"
        or tensor["shape"] != verified["weight_shape"]
        or physical["codes_sha256"] != verified["weight_sha256"]
        or not all(
            SHA256.fullmatch(v)
            for v in (
                *checkpoint_files.values(),
                report["tiles_sha256"],
                report["swap_sha256"],
                verified["weight_sha256"],
                verified["scale_sha256"],
            )
        )
    ):
        raise ValueError(
            "Expected an archived FP8 L35 up shard report with matching tensor digests"
        )

    found = []
    shards = {}
    for name, row in report["sources"]["local_shards"].items():
        if relative_shard_name(name) != name or not SHA256.fullmatch(row["sha256"]):
            raise ValueError(f"Invalid archived shard filename or digest: {name!r}")
        if type(row["bytes"]) is not int or row["bytes"] <= 0:
            raise ValueError(f"Invalid archived byte count: {name}")
        found.extend(row["tensor_keys"])
        if (
            tensor["key"] in row["tensor_keys"]
            and row["bytes"] != physical["shard_size"]
        ):
            raise ValueError("Archived physical weight shard sizes disagree")
        shards[name] = {k: row[k] for k in ("sha256", "bytes", "tensor_keys")}
    if sorted(found) != [UP + ".weight", UP + ".weight_scale_inv"] or any(
        not shard["tensor_keys"] for shard in shards.values()
    ):
        raise ValueError("Expected the indexed weight and scale once each")

    # Check the archived byte geometry without opening the shard.
    ranges = []
    for row in physical["ranges"]:
        (a, b), (c, d) = [copy["file_interval"] for copy in row["copies"]]
        n = row["equal_bytes"]
        if not (
            0 <= a < b <= physical["shard_size"]
            and 0 <= c < d <= physical["shard_size"]
            and c - a == row["byte_distance"] > 0
            and b - a == d - c == n
            and n
            == row["seed_equal_bytes"]
            + row["left_boundary"]["extended_bytes"]
            + row["right_boundary"]["extended_bytes"]
            and all(
                copy["relative_to_weight"]
                == [p - tensor["start"] for p in copy["file_interval"]]
                for copy in row["copies"]
            )
        ):
            raise ValueError("Inconsistent archived duplicate intervals")
        ranges.append({"copies": [[a, b], [c, d]], "equal_bytes": n})
    return hashlib.sha256(data).hexdigest(), report, shards, ranges, checkpoint_files


def git(repo, *args):
    # Block lazy object downloads from a partial clone, including on older Git.
    env = {**os.environ, "GIT_ALLOW_PROTOCOL": "", "GIT_NO_LAZY_FETCH": "1"}
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE"):
        env.pop(key, None)
    result = subprocess.run(
        ["git", "--no-replace-objects", "--literal-pathspecs", "-C", str(repo), *args],
        env=env,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise ValueError(
            result.stderr.decode(errors="replace").strip() or "Git metadata unavailable"
        )
    return result.stdout


def pointer(repo, commit, name):
    record = git(repo, "ls-tree", "-lz", "--full-tree", commit, "--", name)
    if not record:
        return None
    header, filename = record.removesuffix(b"\0").split(b"\t", 1)
    mode, kind, oid, size = header.split()
    if (
        filename != name.encode()
        or mode not in (b"100644", b"100755")
        or kind != b"blob"
        or not size.isdigit()
        or int(size) > 1024
    ):
        raise ValueError(f"{name!r} is not a small regular LFS pointer at {commit}")
    match = LFS_POINTER.fullmatch(git(repo, "cat-file", "blob", oid.decode()))
    if not match:
        raise ValueError(f"{name!r} has no canonical SHA-256 LFS pointer at {commit}")
    return {"sha256": match[1].decode(), "bytes": int(match[2])}


def verdict(statuses):
    if "mismatch" in statuses:
        return "mismatch"
    if any(s != "match" for s in statuses):
        return "incomplete"
    return "match" if statuses else "not_provided"


def check_source(shards, read_expected):
    results = {}
    for name, local in shards.items():
        try:
            expected = read_expected(name)
        except (OSError, ValueError) as exc:
            results[name] = {"status": "unavailable", "error": str(exc)}
            continue
        if expected is None:
            results[name] = {"status": "not_listed"}
            continue
        matches = all(local[key] == val for key, val in expected.items())
        results[name] = {
            "status": "match" if matches else "mismatch",
            "release": expected,
        }
    return {
        "status": verdict([v["status"] for v in results.values()]),
        "shards": results,
    }


def consecutive_ranges(indices):
    """Compress sorted group IDs into half-open intervals."""
    runs = []
    for i in indices:
        if runs and runs[-1][1] == i:
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1])
    return runs


def check_weight_groups(path, report, shards, manifest_hashes):
    evidence = path.read_bytes()
    release = json.loads(evidence)
    physical = report["physical"]
    tensor = physical["tensor"]
    shard_name = next(k for k, v in shards.items() if tensor["key"] in v["tensor_keys"])
    expected = {
        "tensor_key": tensor["key"],
        "shape": tensor["shape"],
        "dtype": tensor["dtype"],
        "group_rows": physical["group_rows"],
        "group_bytes": physical["group_bytes"],
        "shard_name": shard_name,
    }
    if any(release[k] != v for k, v in expected.items()) or any(
        not isinstance(release[k], str) or not release[k]
        for k in ("repo", "revision", "source_url")
    ):
        raise ValueError(
            "Release group evidence does not identify the archived FP8 up layout"
        )
    if (
        manifest_hashes is not None
        and manifest_hashes.get(shard_name) != release["shard_sha256"]
    ):
        raise ValueError(
            f"Release group evidence and SHA256SUMS do not agree on {shard_name}"
        )

    tiles_data = Path(report["tiles_report"]).read_bytes()
    if hashlib.sha256(tiles_data).hexdigest() != report["tiles_sha256"]:
        raise ValueError("Archived tile report hash differs")
    tiles = json.loads(tiles_data)
    if tiles["verified_target_operands"]["fp8"] != report["verified_target_operands"]:
        raise ValueError("Archived tile operands differ from the shard audit")
    rows = tiles["raw_groups"]["fp8"]
    local = [row["codes_sha256"] for row in rows]
    published = release["groups"]
    count = physical["group_count"]
    if (
        [row["group"] for row in rows] != list(range(count))
        or not isinstance(published, list)
        or len(published) != count
        or not all(
            isinstance(h, str) and SHA256.fullmatch(h)
            for h in [
                *local,
                *published,
                release["tensor_sha256"],
                release["shard_sha256"],
            ]
        )
    ):
        raise ValueError("Invalid SHA-256 group list or dimensions")
    destinations = defaultdict(list)
    for i, h in enumerate(published):
        destinations[h].append(i)
    same = [i for i, (a, b) in enumerate(zip(local, published, strict=True)) if a == b]
    local_hashes = set(local)
    absent = [i for i, h in enumerate(published) if h not in local_hashes]
    tensor_equal = physical["codes_sha256"] == release["tensor_sha256"]
    if tensor_equal != (len(same) == count):
        raise ValueError(
            "Whole-tensor and complete in-place group comparisons disagree"
        )
    shard_equal = release["shard_sha256"] == shards[shard_name]["sha256"]
    if shard_equal and not tensor_equal:
        raise ValueError(
            "Matching whole-shard digest conflicts with the release tensor evidence"
        )
    return {
        "path": str(path),
        "evidence_sha256": hashlib.sha256(evidence).hexdigest(),
        "repo": release["repo"],
        "revision": release["revision"],
        "source_url": release["source_url"],
        "shard_name": shard_name,
        "release_shard_sha256": release["shard_sha256"],
        "shard_sha256_matches_archive": shard_equal,
        "release_tensor_sha256": release["tensor_sha256"],
        "archived_tensor_sha256": physical["codes_sha256"],
        "tensor_sha256_matches_archive": tensor_equal,
        "status": "match" if shard_equal and tensor_equal else "mismatch",
        "count": count,
        "same_index_count": len(same),
        "same_index_ranges_half_open": consecutive_ranges(same),
        "absent_count": len(absent),
        "release_groups_absent_ranges_half_open": consecutive_ranges(absent),
        "details": {
            "same_index_groups": same,
            "local_group_to_release_groups": [destinations.get(h, []) for h in local],
            "release_groups_absent_anywhere_locally": absent,
            "comparison_unit": "aligned complete output-row groups inside the archived up weight",
        },
    }


def main(args):
    start = monotonic()
    path = args.shards_report.resolve(strict=True)
    digest, report, shards, ranges, checkpoint_files = read_evidence(path)
    hashes = {} if args.sha256sums else None
    sources = {}
    if args.sha256sums:
        manifest = args.sha256sums.resolve()
        try:
            hashes, meta = read_sha256sums(manifest)
            summary = check_source(
                shards,
                lambda name: {"sha256": hashes[name]} if name in hashes else None,
            )
            metadata_checks = {
                name: {
                    "archived_sha256": local_sha,
                    "release_sha256": hashes[name],
                    "status": "match" if hashes[name] == local_sha else "mismatch",
                }
                for name, local_sha in checkpoint_files.items()
                if name in hashes
            }
            sources["manifest"] = {
                **meta,
                **summary,
                "checkpoint_files": metadata_checks,
                "status": verdict(
                    [
                        summary["status"],
                        *(c["status"] for c in metadata_checks.values()),
                    ]
                ),
            }
        except (OSError, ValueError) as exc:
            sources["manifest"] = {
                "path": str(manifest),
                "status": "incomplete",
                "error": str(exc),
            }
    if args.git_repo:
        repo = args.git_repo.resolve()
        source = {"repo": str(repo), "requested_revision": args.revision}
        try:
            if git(repo, "rev-parse", "--is-bare-repository").strip() != b"true" and (
                Path(
                    os.fsdecode(git(repo, "rev-parse", "--show-toplevel").rstrip(b"\n"))
                ).resolve()
                != repo
            ):
                raise ValueError("Use the root of the release repository")
            commit = (
                git(
                    repo,
                    "rev-parse",
                    "--verify",
                    "--end-of-options",
                    args.revision + "^{commit}",
                )
                .decode()
                .strip()
            )
            source["commit"] = commit
            source.update(
                check_source(shards, lambda name: pointer(repo, commit, name))
            )
        except (OSError, ValueError) as exc:
            source.update(status="incomplete", error=str(exc))
        sources["git_lfs"] = source

    if args.weight_groups:
        group_path = args.weight_groups.resolve()
        try:
            sources["weight_groups"] = check_weight_groups(
                group_path, report, shards, hashes
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            sources["weight_groups"] = {
                "path": str(group_path),
                "status": "incomplete",
                "error": str(exc),
            }

    status = verdict([s["status"] for s in sources.values()])
    for name, shard in shards.items():
        print("ARCHIVED_SHARD", name, json.dumps(shard), flush=True)
    for label, source in sources.items():
        print(
            "RELEASE_SOURCE",
            label,
            json.dumps({k: v for k, v in source.items() if k != "details"}),
            flush=True,
        )
    out = Path(tempfile.mkdtemp(prefix="l35_release_hashes_", dir=path.parent))
    elapsed = round(monotonic() - start, 3)
    dest = save_comparison(
        out,
        {
            "shards_report": str(path),
            "shards_report_sha256": digest,
            "shards_reread": False,
            "archived_shards": shards,
            "archived_checkpoint_files_sha256": checkpoint_files,
            "archived_equal_ranges": ranges,
            "release_sources": sources,
            "status": status,
            "elapsed_s": elapsed,
        },
    )
    print("REPORT", dest, "STATUS", status, "elapsed_s", elapsed, flush=True)
    return int(status in {"mismatch", "incomplete"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--shards-report", type=Path, required=True)
    cli.add_argument(
        "--sha256sums",
        type=Path,
        help="Same-release GNU SHA256SUMS, paths relative to checkpoint root",
    )
    cli.add_argument(
        "--git-repo",
        type=Path,
        help="Root of a trusted, local, same-release model Git repository",
    )
    cli.add_argument(
        "--revision", help="Release commit or tag; its resolved commit is recorded"
    )
    cli.add_argument(
        "--weight-groups",
        type=Path,
        help="Same-release FP8 up weight and complete ordered group SHA-256 evidence",
    )
    args = cli.parse_args()
    if bool(args.git_repo) != bool(args.revision):
        cli.error("--git-repo and --revision must be supplied together")
    raise SystemExit(main(args))
