# Environment snapshot + scientific-memory helpers (patches ExperimentManager)
# (extracted from notebook cell 29; logic unchanged)
"""
reproducibility.py -- ADD AS A NEW CELL, after your experiment_manager.py
cell (needs ExperimentManager to already exist).

Your ExperimentManager already IS a persistent, queryable experiment
registry (_save_registry/_load_registry, list_experiments, get_experiment)
-- that's most of doc point 11 (scientific memory) already working. The
concrete gap is point 6's specific field list (git commit, dataset version,
model version, GPU, runtime, checkpoint path) -- ExperimentRecord's results
are already a List[Dict[str, Any]] (via _normalize_result), so this doesn't
need a new dataclass field or a rewrite of the registry: it adds a
`capture_environment_snapshot()` helper that builds that provenance dict,
meant to be merged into the same result dict you already pass to
attach_results()/append_result().

Also adds two "scientific memory" query helpers on ExperimentManager so the
agent can check "have I basically already tried this?" before proposing a
new experiment -- directly what point 11 asks for (don't repeat the same
experiment; use history to inform the next one).
"""

from .experiment_manager import ExperimentManager


import subprocess
import platform
import time
from pathlib import Path
from typing import Optional, Dict, Any, List


def capture_environment_snapshot(checkpoint_path: Optional[str] = None,
                                  dataset_version: Optional[str] = None,
                                  extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Call this once per experiment run and merge the result into the dict
    you pass to manager.attach_results()/append_result() -- e.g.:

        result = {"success": True, "mean_delta_ce": ..., "p_value": ...,
                  **capture_environment_snapshot(checkpoint_path=ckpt_path)}
        manager.append_result(experiment_id, result)

    Every field is either read from the real environment or explicitly None
    -- nothing here is guessed. If git isn't available (e.g. plain Kaggle
    session with no repo), git_commit is None, not a fabricated hash.
    """
    snapshot = {
        "captured_at": time.time(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "git_commit": None,
        "git_dirty": None,
        "gpu_name": None,
        "cuda_version": None,
        "torch_version": None,
        "checkpoint_path": checkpoint_path,
        "checkpoint_exists": Path(checkpoint_path).exists() if checkpoint_path else None,
        "dataset_version": dataset_version,
    }

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        if commit.returncode == 0:
            snapshot["git_commit"] = commit.stdout.strip()
            dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5)
            snapshot["git_dirty"] = bool(dirty.stdout.strip())
    except Exception:
        pass  # not a git repo / git not installed -- leave as None, don't guess

    try:
        import torch
        snapshot["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            snapshot["gpu_name"] = torch.cuda.get_device_name(0)
            snapshot["cuda_version"] = torch.version.cuda
    except Exception:
        pass

    if extra:
        snapshot.update(extra)
    return snapshot


def _has_tried_similar(self: "ExperimentManager", config_name: str, hypothesis_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """'Have I basically already tried this?' -- doc point 11's core ask.
    Returns every past experiment (any status) matching this config and/or
    hypothesis, so the agent (or you) can see the history before deciding
    whether running it again adds anything, rather than re-discovering that
    by accident."""
    matches = []
    for record in self.list_experiments():
        same_config = record.config_name == config_name
        same_hypothesis = hypothesis_id is None or record.hypothesis_id == hypothesis_id
        if same_config and same_hypothesis:
            matches.append({
                "experiment_id": record.experiment_id, "status": record.status,
                "seeds": record.seeds, "created_at": record.created_at,
                "n_results": len(record.results),
            })
    return matches


def _research_timeline(self: "ExperimentManager") -> List[Dict[str, Any]]:
    """Chronological E01 -> H1 supported / E02 -> H2 inconclusive style
    timeline the document's point 11 example shows -- built from whatever
    is already in the registry, ordered by creation time."""
    records = sorted(self.list_experiments(), key=lambda r: r.created_at)
    timeline = []
    for r in records:
        outcome = "no results yet"
        if r.results:
            successes = [x for x in r.results if x.get("success", True)]
            outcome = f"{len(successes)}/{len(r.results)} seed(s) succeeded"
        timeline.append({
            "experiment_id": r.experiment_id, "hypothesis_id": r.hypothesis_id,
            "config_name": r.config_name, "status": r.status, "outcome": outcome,
            "created_at": r.created_at,
        })
    return timeline


ExperimentManager.has_tried_similar = _has_tried_similar
ExperimentManager.research_timeline = _research_timeline

