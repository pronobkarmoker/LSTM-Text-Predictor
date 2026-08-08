"""Convenient top-level command dispatcher for training and prediction."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> int:
    """Forward all remaining arguments to the selected project command."""
    parser = argparse.ArgumentParser(description="LSTM next-word generator")
    parser.add_argument("command", choices=("train", "predict"))
    args, remaining = parser.parse_known_args()
    script = PROJECT_ROOT / "src" / f"{args.command}.py"
    return subprocess.call([sys.executable, str(script), *remaining])


if __name__ == "__main__":
    raise SystemExit(main())

