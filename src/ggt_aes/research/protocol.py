"""Research-integrity protocol + non-vacuous audit (notebook cell 50, without notebook globals)."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional

RESEARCH_QUESTION = (
    "Can an LLM-free AI Discovery Scientist Agent execute a reproducible "
    "experimental loop that records hypotheses, actual outcomes, evidence updates, "
    "and provenance on a declared machine-learning dataset?"
)

CONTROL_TREATMENT_PROTOCOL: Dict[str, Any] = {
    "project_type": "LLM-free autonomous scientific-experimentation agent",
    "research_question": RESEARCH_QUESTION,
    "primary_objective": "Demonstrate and audit the end-to-end agent workflow; GGT is existing prior work, not the primary claim under test.",
    "primary_workflow_checks": [
        "dataset_profiled_and_fingerprinted",
        "protocol_preregistered_before_results",
        "control_and_selected_treatments_actually_executed",
        "outcomes_and_failures_recorded",
        "hypothesis_evidence_state_updated",
        "experiment_lineage_and_dashboard_saved",
        "external_general_purpose_llm_calls_equal_zero",
    ],
    "secondary_ggt_ablation": {
        "control_policy": "rule/statistics-driven selection with GGT ranking disabled",
        "treatment_policy": "same selection workflow with frozen GGT ranking signal enabled",
        "status": "OPTIONAL_SECONDARY_COMPARISON; NOT REQUIRED TO CLAIM THE AGENT WORKFLOW EXECUTED",
    },
    "ggt_parameters": "frozen during inference / selection",
    "training_policy": "reuse existing GGT checkpoints; do not retrain them in project mode",
    "scientific_claim_status": "UNVERIFIED_UNTIL_REAL_RESULTS",
    "training_launched_by_protocol": False,
}


def write_protocol(protocol_dir: Path) -> Path:
    protocol_dir = Path(protocol_dir)
    protocol_dir.mkdir(parents=True, exist_ok=True)
    path = protocol_dir / "control_treatment_protocol.json"
    path.write_text(json.dumps({**CONTROL_TREATMENT_PROTOCOL, "created_at": time.time()}, indent=2), encoding="utf-8")
    return path


def audit_checkpoint(checkpoint: Path, protocol_dir: Optional[Path] = None) -> Dict[str, Any]:
    checkpoint = Path(checkpoint)
    result = {
        "checkpoint_exists": checkpoint.exists(),
        "checkpoint_path": str(checkpoint),
        "status": "READY" if checkpoint.exists() else "MISSING",
        "scientific_result_established": False,
    }
    if protocol_dir is not None:
        Path(protocol_dir).mkdir(parents=True, exist_ok=True)
        (Path(protocol_dir) / "checkpoint_audit.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def audit_autonomous_discovery(controller=None, agent=None, catalog=None, *, ggt_brain=None,
                               state_file: Optional[Path] = None, protocol_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Non-vacuous audit of the legacy controller workflow: an empty run can never PASS."""
    state = getattr(agent, "research_state", {}) if agent is not None else {}
    completed = state.get("completed_experiments", [])
    selection = state.get("selection_history", [])
    lineage = state.get("lineage", [])

    duplicate_ids, seen = [], set()
    for item in completed:
        if not isinstance(item, dict):
            continue
        eid = item.get("experiment_id")
        if eid in seen:
            duplicate_ids.append(eid)
        seen.add(eid)

    try:
        catalog_items = catalog.enabled() if callable(getattr(catalog, "enabled", None)) else (
            catalog.all() if callable(getattr(catalog, "all", None)) else list(catalog or []))
    except Exception:
        catalog_items = []

    cycles_completed = int(state.get("cycles_completed", 0) or 0)
    checks = {
        "checkpoint_loaded": ggt_brain is not None,
        "research_state_persistent": bool(state_file and Path(state_file).exists()),
        "controller_configured": controller is not None,
        "catalog_nonempty": len(catalog_items) > 0,
        "at_least_one_completed_experiment": len(completed) > 0,
        "at_least_one_completed_cycle": cycles_completed > 0,
        "selection_trace_nonempty_and_complete": len(selection) > 0 and len(selection) >= len(completed),
        "lineage_nonempty_and_complete": len(lineage) > 0 and len(lineage) >= len(completed),
        "no_duplicate_completed_ids": len(duplicate_ids) == 0,
    }
    audit = {
        "time": time.time(),
        "checks": checks,
        "duplicate_completed_ids": duplicate_ids,
        "status": "PASS" if all(checks.values()) else "ATTENTION_REQUIRED",
        "scientific_result_established": False,
        "interpretation": (
            "PASS means the non-vacuous legacy controller workflow ran; it does not prove a scientific discovery."
            if all(checks.values()) else
            "ATTENTION_REQUIRED: the legacy controller/catalog/experiment evidence is incomplete."
        ),
    }
    if protocol_dir is not None:
        Path(protocol_dir).mkdir(parents=True, exist_ok=True)
        (Path(protocol_dir) / "autonomous_discovery_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit
