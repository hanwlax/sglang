"""Build read-only model views for the layer-streaming safetensors reader."""

import json
from pathlib import Path

from prepare_generic_l35_serving_view import INDEX


def make_late_layer_view(
    output, up_only_root, restored_root, shard_name, restored_keys
):
    """Read selected keys from restored 108 and all others from the up-only view."""
    index = json.loads((up_only_root / INDEX).read_bytes())
    mapping = index["weight_map"]
    files = set(mapping.values())
    alias = "restored-" + shard_name
    if alias in files or any(Path(name).name != name for name in files):
        raise ValueError("Unexpected filenames in the checkpoint index")
    if not restored_keys or any(
        mapping.get(key) != shard_name for key in restored_keys
    ):
        raise ValueError("All restored keys must belong to the compared shard")

    output.mkdir()
    (output / "config.json").symlink_to(
        (up_only_root / "config.json").resolve(strict=True)
    )
    for name in sorted(files):
        (output / name).symlink_to((up_only_root / name).resolve(strict=True))
    (output / alias).symlink_to((restored_root / shard_name).resolve(strict=True))
    for key in restored_keys:
        mapping[key] = alias
    (output / INDEX).write_text(json.dumps(index) + "\n")


def factorial_effects(arms):
    """Compare final fixed-pair gaps when restoring each layer in either order."""
    effects = {}
    for pos in arms["up_only"]["focus"]:
        rows = {
            arm: arms[arm]["focus"][pos]
            for arm in ("up_only", "restored_L35", "restored_L36", "restored_108")
        }
        if len({r["fixed_competitor"] for r in rows.values()}) != 1:
            raise ValueError(f"Different fixed competitors across arms at {pos}")
        base = rows["up_only"]["gap"]
        l35 = rows["restored_L35"]["gap"]
        l36 = rows["restored_L36"]["gap"]
        both = rows["restored_108"]["gap"]
        effects[pos] = {
            "fixed_competitor": rows["up_only"]["fixed_competitor"],
            "L35_with_previous_L36": l35 - base,
            "L35_with_restored_L36": both - l36,
            "L36_with_previous_L35": l36 - base,
            "L36_with_restored_L35": both - l35,
            "joint_change": both - base,
            "interaction": (both - l36) - (l35 - base),
        }
    return effects
