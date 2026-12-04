"""Read GNU SHA256SUMS entries keyed by checkpoint-relative filenames."""

import hashlib
import re
from pathlib import PurePosixPath


def relative_shard_name(name):
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a checkpoint-relative shard name: {name!r}")
    return str(path)


def read_sha256sums(path):
    data = path.read_bytes()
    entries = {}
    escapes = {"\\": "\\", "n": "\n", "r": "\r"}
    for line_no, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        if not line or line.startswith("#"):
            continue
        entry = re.fullmatch(r"(\\?)([0-9a-fA-F]{64}) [ *](.+)", line)
        if not entry:
            raise ValueError(f"{path}:{line_no}: expected a GNU sha256sum record")
        escaped, checksum, name = entry.groups()
        if escaped:
            try:
                name = re.sub(r"\\(.)", lambda m: escapes[m[1]], name)
            except KeyError as error:
                raise ValueError(
                    f"{path}:{line_no}: invalid filename escape"
                ) from error
        name = relative_shard_name(name)
        checksum = checksum.lower()
        if entries.setdefault(name, checksum) != checksum:
            raise ValueError(f"{path}:{line_no}: conflicting digests for {name!r}")
    return entries, {"path": str(path), "sha256": hashlib.sha256(data).hexdigest()}
