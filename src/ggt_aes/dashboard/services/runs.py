"""Read-only access to finished runs under ``runs/`` (everything shown on the dashboard is real run output)."""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from ...discovery.narrative import answer_question, explain_treatment
from ...settings import Settings

RUN_ID_RE = re.compile(r"^[0-9]{8}T[0-9]{6}Z_[0-9a-f]{8}$")
DOWNLOADABLE = {
    "pre_registration.json", "dataset_profile.json", "discovery_state.json", "experiment_results.csv",
    "experiment_results.json", "experiment_lineage.jsonl", "selection_trace.json",
    "hypothesis_evidence_state.json", "workflow_audit.json", "run_meta.json",
}


class RunNotFound(KeyError):
    pass


def _json_safe(x: Any) -> Any:
    """Replace NaN/inf (invalid JSON) by None, recursively."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_safe(v) for v in x]
    return x


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


class RunStore:
    def __init__(self, settings: Settings):
        self.settings = settings

    @property
    def root(self) -> Path:
        return self.settings.runs_dir

    def run_dir(self, run_id: str) -> Path:
        if not RUN_ID_RE.match(run_id or ""):
            raise RunNotFound(run_id)
        d = (self.root / run_id).resolve()
        if d.parent != self.root.resolve() or not (d / "discovery_state.json").exists():
            raise RunNotFound(run_id)
        return d

    # ------------------------------------------------------------------ listing
    def list_runs(self) -> List[Dict[str, Any]]:
        rows = []
        if not self.root.exists():
            return rows
        for d in sorted(self.root.iterdir(), reverse=True):
            if not d.is_dir() or not RUN_ID_RE.match(d.name) or not (d / "discovery_state.json").exists():
                continue
            state = _read_json(d / "discovery_state.json", {})
            meta = _read_json(d / "run_meta.json", {})
            results = [r for r in state.get("experiment_results", []) if r.get("success")]
            treatments = [r for r in results if r.get("role") == "treatment"]
            best = max(results, key=lambda r: r["mean_score"]) if results else None
            profile = state.get("dataset_profile", {})
            rows.append(_json_safe({
                "run_id": d.name,
                "label": meta.get("label") or profile.get("source", {}).get("name") or profile.get("source", {}).get("kind"),
                "created_at_utc": state.get("created_at_utc"),
                "task_type": profile.get("task_type"),
                "rows": profile.get("usable_rows"),
                "features": profile.get("usable_features"),
                "demo_only": bool(profile.get("source", {}).get("demo_only")),
                "audit": state.get("workflow_audit", {}).get("workflow_audit_status"),
                "treatments_ok": len(treatments),
                "treatments_failed": state.get("workflow_audit", {}).get("failed_treatments", 0),
                "best_experiment": best["experiment_id"] if best else None,
                "best_score": best["mean_score"] if best else None,
                "metric": state.get("pre_registration", {}).get("primary_metric"),
                "ggt_status": meta.get("ggt_status", "unknown"),
                "wall_clock_seconds": meta.get("wall_clock_seconds"),
            }))
        return rows

    # ------------------------------------------------------------------ detail
    def load_state(self, run_id: str) -> Dict[str, Any]:
        d = self.run_dir(run_id)
        return _read_json(d / "discovery_state.json", {})

    def load_meta(self, run_id: str) -> Dict[str, Any]:
        return _read_json(self.run_dir(run_id) / "run_meta.json", {}) or {}

    def bundle(self, run_id: str) -> Dict[str, Any]:
        d = self.run_dir(run_id)
        state = _read_json(d / "discovery_state.json", {})
        meta = _read_json(d / "run_meta.json", {}) or {}
        table = []
        try:
            with (d / "experiment_results.csv").open(encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    table.append({k: (None if v in ("", None) else v) for k, v in row.items()})
        except Exception:
            pass

        results = state.get("experiment_results", [])
        control = state.get("control_experiment", {})
        models = []
        for r in results:
            models.append({
                "experiment_id": r["experiment_id"],
                "role": r.get("role"),
                "success": bool(r.get("success")),
                "mean_score": r.get("mean_score"),
                "std_score": r.get("std_score"),
                "fold_scores": r.get("fold_scores", []),
                "elapsed_seconds": r.get("elapsed_seconds"),
                "error": r.get("error"),
                "hypothesis_id": r.get("selected_hypothesis_id"),
                "status": (r.get("paired_vs_control") or {}).get("status", "control" if r.get("role") == "control" else "failed"),
                "delta": (r.get("paired_vs_control") or {}).get("mean_paired_delta"),
                "ci": (r.get("paired_vs_control") or {}).get("paired_delta_ci95_fold_level"),
                "p": (r.get("paired_vs_control") or {}).get("p_value_exploratory_only"),
                "dz": (r.get("paired_vs_control") or {}).get("cohens_dz_descriptive"),
                "min_effect": (r.get("paired_vs_control") or {}).get("minimum_meaningful_effect_pre_registered"),
            })
        # attach BH-adjusted p from the CSV table
        bh = {t["experiment_id"]: t.get("p_value_bh_adjusted_exploratory_only") for t in table}
        for m in models:
            v = bh.get(m["experiment_id"])
            m["p_bh"] = float(v) if v not in (None, "") else None

        trace = []
        for t in state.get("selection_trace", []):
            trace.append({
                "cycle": t["cycle"],
                "experiment_id": t["selected_experiment_id"],
                "hypothesis_id": t["selected_hypothesis_id"],
                "score": t.get("selected_score"),
                "ggt_affinity": t.get("ggt_affinity"),
                "selector": t.get("selector"),
                "timestamp_utc": t.get("timestamp_utc"),
                "ranking": [{"experiment_id": x["experiment_id"], "score": x["score"]} for x in t.get("ranking_at_decision", [])],
            })

        payload = {
            "run_id": run_id,
            "meta": meta,
            "dataset_profile": state.get("dataset_profile", {}),
            "pre_registration": {
                k: state.get("pre_registration", {}).get(k)
                for k in ("protocol_sha256", "registered_at_utc", "primary_metric", "metric_direction", "cv", "task_type",
                          "control_experiment_id", "selection_policy", "multiple_comparison_correction", "power_analysis_status",
                          "minimum_meaningful_effect", "selection_budget_max_treatments", "dataset_fingerprint_sha256")
            },
            "audit": state.get("workflow_audit", {}),
            "hypotheses": list(state.get("hypotheses", {}).values()),
            "models": models,
            "control": {"experiment_id": control.get("experiment_id"), "mean_score": control.get("mean_score")},
            "trace": trace,
            "lineage_records": state.get("lineage_records", 0),
            "llm_calls": state.get("llm_calls", 0),
            "ggt_ranker_used": state.get("ggt_ranker_used"),
            "ggt_ranker_role": state.get("ggt_ranker_role"),
            "gGT_retrained": state.get("gGT_retrained", False),
            "scientific_claim_status": state.get("scientific_claim_status"),
            "required_next_validation": state.get("required_next_validation"),
            "created_at_utc": state.get("created_at_utc"),
            "files": sorted(n for n in DOWNLOADABLE if (d / n).exists()),
        }
        return _json_safe(payload)

    # ------------------------------------------------------------------ narrative / Q&A / files
    def explain(self, run_id: str, experiment_id: str) -> Optional[str]:
        return explain_treatment(self.load_state(run_id), experiment_id)

    def ask(self, run_id: str, question: str) -> str:
        return answer_question(self.load_state(run_id), self.load_meta(run_id), question)

    def file_path(self, run_id: str, name: str) -> Path:
        if name not in DOWNLOADABLE:
            raise RunNotFound(name)
        p = self.run_dir(run_id) / name
        if not p.exists():
            raise RunNotFound(name)
        return p
