#!/usr/bin/env python3
"""Validate an expanded benchmark root without modifying the checkout or corpus."""

__docformat__ = "restructuredtext"

import argparse
import os
import shlex
from pathlib import Path


def get_benchmarks_root(path: Path | None = None, *, required: bool = False) -> Path:
    """Resolve explicit inputs first and preserve read-only local discovery."""
    configured = os.environ.get("VNNCOMP_EXPANDED_ROOT")
    root = path or (
        Path(configured) if configured else Path(__file__).with_name("vnncomp_benchmarks")
    )
    root = root.expanduser().resolve()
    if not required and path is None and not configured:
        return root
    if not root.is_dir() or not any(
        p.is_file() and not p.is_symlink() and not p.parent.is_symlink()
        for p in root.glob("*/instances.csv")
    ):
        raise ValueError(f"expected expanded categories with instances.csv under {root}")
    return root


def corpus_member(category: Path, name: str) -> Path:
    """Reject CSV entries and directory aliases that escape an input category."""
    relative = Path(name)
    path = category / relative
    if (
        not relative.parts
        or relative.is_absolute()
        or ".." in relative.parts
        or category.is_symlink()
        or not path.resolve().is_relative_to(category.resolve())
    ):
        raise ValueError(f"invalid benchmark member: {name!r}")
    return path


def main() -> None:
    """Print a reusable shell setting after validating the expanded directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks-root", type=Path)
    args = parser.parse_args()
    try:
        root = get_benchmarks_root(args.benchmarks_root, required=True)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"export VNNCOMP_EXPANDED_ROOT={shlex.quote(str(root))}")


if __name__ == "__main__":
    main()
