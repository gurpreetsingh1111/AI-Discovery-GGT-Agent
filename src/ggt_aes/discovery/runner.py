"""Run one reproducible discovery experiment end-to-end (notebook cell 77 as a reusable function)."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from ..ggt.checkpoints import checkpoint_status, try_load_ggt_brain
from ..settings import Settings, get_settings
from .agent import LLMFreeDiscoveryScientistAgent
from .config import DiscoveryConfig
from .profiling import load_discovery_data

ProgressFn = Callable[[Dict[str, Any]], None]


class ObservableDiscoveryAgent(LLMFreeDiscoveryScientistAgent):
    """Same agent; only adds progress events so the dashboard can show a live run. No logic is changed."""

    def __init__(self, *args, progress: Optional[ProgressFn] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._progress = progress or (lambda _e: None)

    def _rank_candidates(self, specs, completed_ids, dataset_summary):
        ranking = super()._rank_candidates(specs, completed_ids, dataset_summary)
        if ranking:
            self._progress({"stage": "ranked", "next": ranking[0]["experiment_id"], "selector": ranking[0]["selector"]})
        return ranking

    def _execute(self, action_id, X, y, task_type, splits, scoring):
        self._progress({"stage": "running", "experiment_id": action_id})
        out = super()._execute(action_id, X, y, task_type, splits, scoring)
        self._progress({"stage": "finished", "experiment_id": action_id, "mean_score": out["mean_score"]})
        return out


def run_discovery(
    cfg: DiscoveryConfig,
    settings: Optional[Settings] = None,
    progress: Optional[ProgressFn] = None,
    ggt_brain: Any = None,
) -> Dict[str, Any]:
    """Execute the full loop and return a small summary (all artifacts are written under runs/<run_id>/)."""
    s = settings or get_settings()
    s.ensure_dirs()
    cfg.validate()
    emit = progress or (lambda _e: None)
    t0 = time.time()

    emit({"stage": "profiling"})
    X, y, profile = load_discovery_data(
        path=cfg.data_path, target_column=cfg.target_column, task_type=cfg.task_type,
        seed=cfg.seed, max_rows=cfg.max_rows,
    )

    ggt_status, ggt_reason = "disabled_by_config", "GGT ranking not requested"
    brain = None
    if cfg.use_ggt_ranking:
        if ggt_brain is not None:
            brain, ggt_reason = ggt_brain, "provided"
        else:
            emit({"stage": "loading_ggt"})
            brain, ggt_reason = try_load_ggt_brain(s)
        ggt_status = "active" if brain is not None else "unavailable_fallback"

    agent = ObservableDiscoveryAgent(
        output_root=s.runs_dir, ggt_brain=brain, use_ggt_ranking=cfg.use_ggt_ranking, seed=cfg.seed,
        n_repeats=cfg.n_repeats, task_type=profile["task_type"], progress=emit,
    )
    state = agent.run(X, y, profile, max_experiments=cfg.max_experiments)

    meta = {
        "run_id": agent.run_id,
        "label": cfg.label or profile["source"].get("name") or profile["source"].get("kind"),
        "config": cfg.to_dict(),
        "ggt_status": ggt_status,
        "ggt_status_reason": ggt_reason,
        "ranking_fallback_reason": getattr(agent, "ranking_fallback_reason", None),
        "checkpoint_status": checkpoint_status(s),
        "wall_clock_seconds": round(time.time() - t0, 3),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (agent.output_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    emit({"stage": "done", "run_id": agent.run_id})
    return {
        "run_id": agent.run_id,
        "output_dir": str(agent.output_dir),
        "workflow_audit_status": state["workflow_audit"]["workflow_audit_status"],
        "cycles_completed": state["cycles_completed"],
        "scientific_claim_status": state["scientific_claim_status"],
        "ggt_status": ggt_status,
        "wall_clock_seconds": meta["wall_clock_seconds"],
    }
