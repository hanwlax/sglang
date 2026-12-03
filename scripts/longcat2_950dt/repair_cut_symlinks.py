"""Retarget links inside relocated cut checkpoints. Default to a dry run."""

import argparse
import os
import re
import sys
import tempfile
from pathlib import Path

from checkpoint_paths import OLD_WEIGHTS_ROOT, WEIGHTS_ROOT


def fail_walk(error):
    raise error


def links_in(model):
    if model.is_symlink():
        yield model
        return
    for parent, dirs, files in os.walk(model, followlinks=False, onerror=fail_walk):
        for name in sorted(dirs + files):
            entry = Path(parent) / name
            if entry.is_symlink():
                yield entry


def repair(root, old_root, names, apply):
    if not root.is_dir():
        raise ValueError(f"Weights directory does not exist: {root}")
    if root == old_root:
        raise ValueError("The old and new weights roots are identical")
    if names:
        if any(Path(name).name != name or name in (".", "..", "") for name in names):
            raise ValueError(
                "Specify checkpoint directory names directly under --weights-root"
            )
        models = [root / name for name in sorted(set(names))]
    else:
        models = sorted(
            p
            for p in root.iterdir()
            if re.search(r"(?:^|[-_.])cut(?=$|[-_.0-9])", p.name, re.IGNORECASE)
            and (p.is_dir() or p.is_symlink())
        )
    if not models or any(not (m.is_dir() or m.is_symlink()) for m in models):
        raise ValueError(f"No matching cut checkpoint or unknown directory: {models}")
    changed = broken = healthy = 0
    for model in models:
        print(f"CHECK {model}")
        for link in links_in(model):
            raw = link.readlink()
            target = Path(os.path.normpath(link.parent / raw))
            if (
                not raw.is_absolute()
                and not link.exists()
                and not target.is_relative_to(old_root)
            ):
                old_parent = old_root / link.parent.relative_to(root)
                target = Path(os.path.normpath(old_parent / raw))
            if not target.is_relative_to(old_root):
                if link.exists():
                    healthy += 1
                else:
                    broken += 1
                    print(f"UNRESOLVED {link} -> {raw} (outside old root)")
                continue
            new = root / target.relative_to(old_root)
            if new == link or not new.exists() or new.resolve() == link:
                broken += 1
                print(f"UNRESOLVED {link} -> {raw} (invalid replacement {new})")
                continue
            relative = os.path.relpath(new, link.parent)
            if apply:
                # Build the replacement on the same filesystem and rename atomically.
                with tempfile.TemporaryDirectory(
                    dir=link.parent, prefix=".cut-link-"
                ) as tmp:
                    pending = Path(tmp) / "link"
                    pending.symlink_to(relative)
                    if link.readlink() != raw:
                        raise RuntimeError(f"Link changed during repair: {link}")
                    os.replace(pending, link)
            changed += 1
            print(f"{'FIXED' if apply else 'WOULD_FIX'} {link}: {raw} -> {relative}")
    print(
        f"SUMMARY models={len(models)} {'fixed' if apply else 'would_fix'}={changed} healthy={healthy} unresolved={broken}"
    )
    return 1 if broken else 0


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights-root", type=Path, default=WEIGHTS_ROOT)
    cli.add_argument("--old-root", type=Path, default=OLD_WEIGHTS_ROOT)
    cli.add_argument("--apply", action="store_true", help="Apply verified replacements")
    cli.add_argument("models", nargs="*", help="Optional checkpoint directory names")
    args = cli.parse_args()
    try:
        return repair(
            args.weights_root.absolute(),
            args.old_root.absolute(),
            args.models,
            args.apply,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"ERROR {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
