"""Checkpoint locations shared by the single-host LongCat diagnostics."""

from pathlib import Path

WEIGHTS_ROOT = Path("/mnt/share/hanwlax/weights")
OLD_WEIGHTS_ROOT = Path("/mnt/share/weight")


def checkpoint_path(value):
    """Relocate only the known weights tree, including paths in historical reports."""
    path = Path(value)
    if path.is_relative_to(OLD_WEIGHTS_ROOT):
        return WEIGHTS_ROOT / path.relative_to(OLD_WEIGHTS_ROOT)
    return path
