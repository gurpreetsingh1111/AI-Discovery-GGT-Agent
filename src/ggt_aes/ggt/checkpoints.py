"""Checkpoint registry: which of the five frozen GGT checkpoints are present on disk.

The ``checkpoints/`` folder ships empty. Drop ``seed42_checkpoint.pt`` ... ``seed2024_checkpoint.pt``
into it (plus an optional ``tokenizer.json``) and the agent/dashboard pick them up automatically.
Importing this module never imports torch.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from ..settings import Settings, get_settings


def checkpoint_status(settings: Optional[Settings] = None) -> Dict[str, Any]:
    s = settings or get_settings()
    files = s.checkpoint_files()
    rows = []
    for seed, path in files.items():
        exists = path.exists()
        rows.append({
            "seed": seed,
            "file": path.name,
            "present": exists,
            "size_mb": round(path.stat().st_size / 1_048_576, 2) if exists else None,
        })
    present = sum(r["present"] for r in rows)
    return {
        "directory": str(s.checkpoint_dir),
        "expected": len(rows),
        "present": present,
        "all_present": present == len(rows),
        "tokenizer_present": s.tokenizer_path.exists(),
        "checkpoints": rows,
        "note": (
            "All five frozen checkpoints found - GGT ranking available."
            if present == len(rows)
            else "Checkpoint folder is empty/incomplete. The agent falls back to its deterministic "
                 "uncertainty/entropy selector (this is recorded in every run)."
        ),
    }


def try_load_ggt_brain(settings: Optional[Settings] = None, device: Optional[str] = None):
    """Return (brain | None, reason). Never raises: a missing torch/checkpoint just disables GGT ranking."""
    s = settings or get_settings()
    status = checkpoint_status(s)
    if not status["all_present"]:
        missing = [r["file"] for r in status["checkpoints"] if not r["present"]]
        return None, f"missing checkpoints: {', '.join(missing)}"
    try:
        import torch  # noqa: WPS433 (lazy on purpose)
        from .brain import FiveCheckpointResearchBrain
        from .loader import load_five_frozen_gGT_checkpoints
    except Exception as exc:  # torch not installed etc.
        return None, f"GGT runtime unavailable: {type(exc).__name__}: {exc}"
    try:
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        loaded = load_five_frozen_gGT_checkpoints(s.checkpoint_files(), device=dev, verbose=False)
        tok = str(s.tokenizer_path) if s.tokenizer_path.exists() else None
        return FiveCheckpointResearchBrain(loaded, tokenizer_path=tok), "loaded"
    except Exception as exc:
        return None, f"checkpoint load failed: {type(exc).__name__}: {exc}"
