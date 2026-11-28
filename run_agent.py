#!/usr/bin/env python3
"""Run one discovery experiment from the terminal:  python run_agent.py [--csv data.csv --target label]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ggt_aes.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["run", *sys.argv[1:]]))
