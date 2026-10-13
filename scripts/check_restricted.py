#!/usr/bin/env python3
"""Pre-commit check: refuse to commit restricted calibration assets or references to them.

    python scripts/check_restricted.py              # checks the staged files (git diff --cached)
    ln -s ../../scripts/check_restricted.py .git/hooks/pre-commit   # run it on every commit

Blocks a commit when a staged file
* mentions the restricted root (``ROMANXYZ_RESTRICTED_ROOT``; set it in your shell),
* looks like a model or weight file (optical/trace model YAML, offsets, pickles,
  checkpoints, ONNX, joblib), or
* is larger than 5 MB.
"""

from __future__ import annotations

import fnmatch
import os
import subprocess
import sys
from pathlib import Path

PATTERNS = ["*OpticalModel*.yaml", "*opticalmodel*.yaml", "*trace_offsets*", "*calibrated*model*", "*.joblib", "*.pkl",
            "*.pickle", "*.pt", "*.pth", "*.ckpt", "*.safetensors", "*.onnx", "*.h5", "*.npz"]
MAX_BYTES = 5_000_000


def staged_files() -> list[str]:
    out = subprocess.run(["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR"], capture_output=True, text=True, check=True)
    return [line for line in out.stdout.splitlines() if line]


def main() -> int:
    root = os.environ.get("ROMANXYZ_RESTRICTED_ROOT", "")
    problems = []
    for name in staged_files():
        path = Path(name)
        if any(fnmatch.fnmatch(path.name, pat) for pat in PATTERNS):
            problems.append(f"{name}: looks like a model/weight file")
        if path.exists() and path.stat().st_size > MAX_BYTES:
            problems.append(f"{name}: larger than {MAX_BYTES / 1e6:.0f} MB")
        if path.exists() and path.suffix in {".py", ".yaml", ".yml", ".md", ".toml", ".txt", ".cfg", ".ecsv", ".json"}:
            if root and root in path.read_text(errors="ignore"):
                problems.append(f"{name}: mentions the restricted root {root}")
    if problems:
        print("check_restricted: commit blocked\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
