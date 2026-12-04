"""Materialize the pinned release's raw L35 dense up projection for CPU replay."""

import hashlib
import json
import os
from http.client import IncompleteRead
from pathlib import Path
from socket import gaierror
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

REFERENCE = Path(__file__).with_name("references") / "l35_fp8_up_groups.json"
CHUNK = 8 << 20


def _fetch_range(ref, start, stop):
    interval = f"{start}-{stop - 1}"
    length = stop - start
    expected_range = f"bytes {interval}/{ref['shard_bytes']}"
    request = Request(
        ref["source_url"],
        headers={"Range": f"bytes={interval}", "Accept-Encoding": "identity"},
    )
    for attempt in range(3):
        try:
            with urlopen(request, timeout=60) as response:
                if (
                    response.status != 206
                    or response.headers.get("Content-Range") != expected_range
                    or response.headers.get("Content-Encoding", "identity")
                    != "identity"
                    or int(response.headers.get("Content-Length", length)) != length
                ):
                    raise ValueError(
                        f"Expected a partial response for {expected_range}"
                    )
                data = response.read(length + 1)
            if len(data) != length:
                raise ValueError(f"Incorrect response length for {expected_range}")
            return data
        except (URLError, ConnectionError, TimeoutError, IncompleteRead) as exc:
            if isinstance(exc, HTTPError):
                exc.close()
                transient = exc.code in (408, 429, 500, 502, 503, 504)
            else:
                reason = getattr(exc, "reason", exc)
                transient = isinstance(
                    reason, (ConnectionError, TimeoutError, IncompleteRead, gaierror)
                )
            if not transient or attempt == 2:
                raise RuntimeError(
                    f"Could not fetch the published tensor range {interval}: {exc}. "
                    "Supply a local raw tensor or official shard with --source-fp8."
                ) from exc
            sleep(2**attempt)


def _published_chunks(ref, start, stop):
    for offset in range(start, stop, CHUNK):
        yield _fetch_range(ref, offset, min(offset + CHUNK, stop))


def _local_chunks(source, ref, start, stop):
    directory = source.is_dir()
    path = source / ref["shard_name"] if directory else source
    length = stop - start
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size == ref["shard_bytes"]:
            if hashlib.file_digest(stream, "sha256").hexdigest() != ref["shard_sha256"]:
                raise ValueError(f"Published shard SHA-256 mismatch: {path}")
            stream.seek(start)
        elif directory or size != length:
            raise ValueError(
                f"Expected a {length}-byte raw file or the published shard: {path}"
            )
        while length:
            data = stream.read(min(length, CHUNK))
            if not data:
                raise ValueError(f"Incomplete published tensor: {path}")
            yield data
            length -= len(data)


def _verify_raw(path, length, digest):
    with path.open("rb") as stream:
        if (
            os.fstat(stream.fileno()).st_size != length
            or hashlib.file_digest(stream, "sha256").hexdigest() != digest
        ):
            raise ValueError(f"Published tensor size or SHA-256 mismatch: {path}")


def prepare_public_up(destination: Path, source: Path | None = None) -> Path:
    """Return a verified raw file, reusing a verified destination or creating it atomically.

    An explicit source is a raw tensor, an official shard, or its containing
    directory. With no source or existing destination, fetch just the pinned
    tensor's byte ranges. The destination's parent directory must exist.
    """
    ref = json.loads(REFERENCE.read_bytes())
    start, stop = ref["absolute_byte_interval"]
    length = stop - start
    expected = ref["tensor_sha256"]
    if source is None and destination.exists():
        _verify_raw(destination, length, expected)
        return destination

    chunks = (
        _published_chunks(ref, start, stop)
        if source is None
        else _local_chunks(source, ref, start, stop)
    )
    with NamedTemporaryFile(dir=destination.parent) as tmp:
        digest = hashlib.sha256()
        for data in chunks:
            tmp.write(data)
            digest.update(data)
        if tmp.tell() != length or digest.hexdigest() != expected:
            raise ValueError("Published L35 up tensor size or SHA-256 mismatch")
        tmp.flush()
        try:
            os.link(tmp.name, destination)
        except FileExistsError:
            _verify_raw(destination, length, expected)
    return destination
