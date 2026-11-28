"""Run configuration (the notebook's cell-72 environment variables as a typed object)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict

from ..settings import get_settings


@dataclass
class DiscoveryConfig:
    data_path: str = ""            # empty -> bundled sklearn demo (mechanics smoke test only)
    target_column: str = ""        # mandatory for a user CSV; target inference is never silent
    task_type: str = "auto"        # auto | classification | regression
    seed: int = 42
    n_repeats: int = 3
    max_rows: int = 5000
    max_experiments: int = 5       # treatments after the control
    use_ggt_ranking: bool = True
    label: str = ""                # free-text label shown on the dashboard

    @classmethod
    def from_defaults(cls, **overrides: Any) -> "DiscoveryConfig":
        s = get_settings()
        base = cls(seed=s.seed, n_repeats=s.n_repeats, max_rows=s.max_rows,
                   max_experiments=s.max_experiments, use_ggt_ranking=s.use_ggt_ranking)
        for k, v in overrides.items():
            if v is not None and hasattr(base, k):
                setattr(base, k, v)
        base.validate()
        return base

    def validate(self) -> None:
        self.task_type = (self.task_type or "auto").strip().lower()
        if self.task_type not in {"auto", "classification", "regression"}:
            raise ValueError("task_type must be auto, classification, or regression")
        if self.n_repeats < 1 or self.max_experiments < 1 or self.max_rows < 20:
            raise ValueError("n_repeats/max_experiments must be >= 1 and max_rows must be >= 20")
        if self.data_path and not self.target_column:
            raise ValueError("target_column is required when using your own CSV")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
