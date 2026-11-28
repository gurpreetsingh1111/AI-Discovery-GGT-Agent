"""Central, environment-driven settings (replaces the hard-coded Kaggle paths of the notebook)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

def _load_dotenv(path: Path) -> None:
    """Tiny .env reader (no extra dependency). Real environment variables always win."""
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    except OSError:
        pass


_DEFAULT_ROOT = Path(__file__).resolve().parents[2]
_load_dotenv(Path(os.environ.get("GGT_ENV_FILE", _DEFAULT_ROOT / ".env")))
PROJECT_ROOT = Path(os.environ.get("GGT_PROJECT_ROOT", _DEFAULT_ROOT)).resolve()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off", ""}


@dataclass(frozen=True)
class Settings:
    # ---- folders -----------------------------------------------------------
    project_root: Path = PROJECT_ROOT
    # The five frozen GGT checkpoints live here. The folder ships EMPTY on purpose.
    checkpoint_dir: Path = Path(os.environ.get("GGT_CHECKPOINT_DIR", PROJECT_ROOT / "checkpoints"))
    runs_dir: Path = Path(os.environ.get("GGT_RUNS_DIR", PROJECT_ROOT / "runs"))
    uploads_dir: Path = Path(os.environ.get("GGT_UPLOADS_DIR", PROJECT_ROOT / "data" / "uploads"))
    tokenizer_path: Path = Path(os.environ.get("GGT_TOKENIZER_PATH", PROJECT_ROOT / "checkpoints" / "tokenizer.json"))

    # ---- checkpoints -------------------------------------------------------
    checkpoint_seeds: tuple = (42, 123, 476, 789, 2024)
    checkpoint_pattern: str = "seed{seed}_checkpoint.pt"

    # ---- discovery agent defaults (same defaults as notebook cell 72) --------
    seed: int = int(os.environ.get("DISCOVERY_SEED", "42"))
    n_repeats: int = int(os.environ.get("DISCOVERY_N_REPEATS", "3"))
    max_rows: int = int(os.environ.get("DISCOVERY_MAX_ROWS", "5000"))
    max_experiments: int = int(os.environ.get("DISCOVERY_MAX_EXPERIMENTS", "5"))
    use_ggt_ranking: bool = _env_bool("DISCOVERY_USE_GGT_RANKING", True)

    # ---- project metadata shown on the dashboard ----------------------------
    project_title: str = os.environ.get("GGT_PROJECT_TITLE", "LLM-Free AI Discovery Scientist Agent")
    project_subtitle: str = os.environ.get(
        "GGT_PROJECT_SUBTITLE", "Gauge-Geometric Transformer (GGT) guided autonomous experimentation"
    )
    # Author-reported facts about how the GGT checkpoints were trained. Edit in .env if needed.
    training_dataset_name: str = os.environ.get(
        "GGT_TRAINING_DATASET_NAME", "Kaggle dataset 'braintotext' (TinyStories Arrow shards + tokenizer.json)"
    )
    training_dataset_size_gb: str = os.environ.get("GGT_TRAINING_DATASET_SIZE_GB", "45")
    author: str = os.environ.get("GGT_AUTHOR", "Gurpreet Singh")
    institution: str = os.environ.get("GGT_INSTITUTION", "Punjabi University, Patiala")

    # ---- dashboard -----------------------------------------------------------
    host: str = os.environ.get("GGT_HOST", "127.0.0.1")
    port: int = int(os.environ.get("GGT_PORT", "8000"))

    def checkpoint_files(self) -> dict:
        return {s: self.checkpoint_dir / self.checkpoint_pattern.format(seed=s) for s in self.checkpoint_seeds}

    def ensure_dirs(self) -> None:
        for p in (self.runs_dir, self.uploads_dir, self.checkpoint_dir):
            p.mkdir(parents=True, exist_ok=True)


def get_settings() -> Settings:
    return Settings()
