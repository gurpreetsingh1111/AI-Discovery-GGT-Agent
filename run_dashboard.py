#!/usr/bin/env python3
"""Start the FastAPI dashboard without installing the package:  python run_dashboard.py [--port 8000]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ggt_aes.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(["serve", *sys.argv[1:]]))
