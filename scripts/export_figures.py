#!/usr/bin/env python3
"""Meta-script: copy verified notebook artifacts into the presentation submodule.

No figure is created or modified here. This only mirrors nbs/figures_out/* into
neural-ode-presentation/assets/nb_figs/ once that Stage 3 submodule exists.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "nbs" / "figures_out"
DEST = REPO / "neural-ode-presentation" / "assets" / "nb_figs"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not SRC.is_dir():
        print(f"export_figures FAILED: no source directory {SRC}")
        return 1

    files = sorted(p for p in SRC.iterdir() if p.is_file())
    if not files:
        print(f"export_figures FAILED: {SRC} is empty")
        return 1

    if not DEST.parent.is_dir():
        print(
            "export_figures SKIPPED: presentation submodule not present yet "
            f"(expected {DEST.parent}). Source artifacts are intact in {SRC}."
        )
        return 0

    if args.dry_run:
        for path in files:
            print(f"would copy {path.name} -> {DEST / path.name}")
        print(f"export_figures DRY RUN: {len(files)} file(s)")
        return 0

    DEST.mkdir(parents=True, exist_ok=True)
    for path in files:
        shutil.copy2(path, DEST / path.name)
    print(f"export_figures OK: copied {len(files)} file(s) into {DEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
