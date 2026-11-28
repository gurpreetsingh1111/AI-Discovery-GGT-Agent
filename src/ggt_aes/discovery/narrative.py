"""Deterministic, template-based explanations and Q&A for a finished run. NO language model is called.

Every sentence is chosen by if/elif on numbers that exist in ``discovery_state.json``. The thresholds
(Cohen bands, p-value wording, CI-width wording) are re-used from the notebook's narrative generator.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..research.narrative_report import _ci_width_note, _effect_size_band, _p_value_language


def _fmt(x: Optional[float], n: int = 4) -> str:
    return "n/a" if x is None else f"{x:+.{n}f}"


def explain_treatment(state: Dict[str, Any], experiment_id: str) -> Optional[str]:
    results = {r["experiment_id"]: r for r in state.get("experiment_results", [])}
    r = results.get(experiment_id)
    if r is None:
        return None
    metric = state["pre_registration"]["primary_metric"]
    ctrl = state["control_experiment"]
    if r.get("role") == "control":
        return (f"**{experiment_id}** is the pre-registered control (scaled linear model). Its mean repeated-CV "
                f"`{metric}` is {ctrl['mean_score']:.4f} ± {ctrl['std_score']:.4f} over {ctrl['n_cv_scores']} paired CV scores. "
                "Every treatment is compared against these exact same folds.")
    if not r.get("success"):
        return (f"**{experiment_id}** failed and was recorded as a failure (not silently retried): "
                f"`{r.get('error', 'unknown error')}`.")
    p = r["paired_vs_control"]
    mean, (lo, hi) = p["mean_paired_delta"], p["paired_delta_ci95_fold_level"]
    dz, pv = p.get("cohens_dz_descriptive"), p.get("p_value_exploratory_only")
    hyp = state["hypotheses"].get(r.get("selected_hypothesis_id"), {})
    direction = "higher" if mean > 0 else ("lower" if mean < 0 else "identical")
    paras: List[str] = [
        f"**{experiment_id}** tested {r.get('selected_hypothesis_id')}: {hyp.get('description', '')} "
        f"Its mean `{metric}` was {r['mean_score']:.4f}, i.e. a paired difference of {_fmt(mean)} against the control "
        f"({direction} utility than the control on the same folds)."
    ]
    if pv is not None:
        paras.append(f"The exploratory paired t-test gives p={pv:.3g} — {_p_value_language(pv)}. "
                     "Repeated-CV folds are dependent, so this p-value is descriptive, not confirmatory.")
    if dz is not None:
        paras.append(f"Descriptive Cohen's dz = {dz:.2f} ({_effect_size_band(dz)} effect). The fold-level 95% interval is "
                     f"[{lo:.4f}, {hi:.4f}]; {_ci_width_note(lo, hi, mean)}")
    min_eff = p["minimum_meaningful_effect_pre_registered"]
    paras.append(f"Against the pre-registered minimum meaningful effect ({min_eff:.4g}) the status is "
                 f"**{p['status'].replace('_', ' ')}**.")
    paras.append("**Standing caveat:** this is one dataset and one repeated-CV design — a workflow demonstration, "
                 "not a scientific discovery claim. Independent held-out datasets and replication are required.")
    return "\n\n".join(paras)


def answer_question(state: Dict[str, Any], meta: Dict[str, Any], question: str) -> str:
    q = (question or "").strip().lower()
    if not q:
        return "Try: summary | best model | audit | hypotheses | explain <experiment> | ggt | next step"
    results = state.get("experiment_results", [])
    ok = [r for r in results if r.get("success")]
    for r in results:
        if r["experiment_id"].lower() in q or r["experiment_id"].lower().replace("_", " ") in q:
            return explain_treatment(state, r["experiment_id"]) or "No such experiment."
    for hid, h in state.get("hypotheses", {}).items():
        if hid.lower() in q:
            return (f"{hid}: {h['description']}\nStatus: {h['status']}\n"
                    f"Mean paired delta: {_fmt(h.get('mean_paired_delta'))}\n"
                    f"Evidence experiments: {', '.join(h.get('evidence_experiment_ids', [])) or 'none yet'}")
    if "ggt" in q or "checkpoint" in q:
        return (f"GGT ranking status: {meta.get('ggt_status')} ({meta.get('ggt_status_reason')}). "
                f"Checkpoints present: {meta.get('checkpoint_status', {}).get('present', 0)}/"
                f"{meta.get('checkpoint_status', {}).get('expected', 5)}. GGT is frozen, never retrained and never generates text.")
    if "best" in q or "winner" in q or "top" in q:
        if not ok:
            return "No successful experiment yet."
        best = max(ok, key=lambda r: r["mean_score"])
        return (f"Highest mean {state['pre_registration']['primary_metric']}: **{best['experiment_id']}** "
                f"({best['mean_score']:.4f}). Whether that is a real improvement is a separate question — see its paired interval.")
    if "audit" in q or "pass" in q or "check" in q:
        a = state["workflow_audit"]
        bad = [k for k, v in a["checks"].items() if not v]
        return (f"Workflow audit: {a['workflow_audit_status']}. Failed checks: {', '.join(bad) or 'none'}. "
                f"{a['interpretation']}")
    if "hypoth" in q:
        return "\n".join(f"- {h['hypothesis_id']}: {h['status']} (Δ={_fmt(h.get('mean_paired_delta'))})"
                         for h in state.get("hypotheses", {}).values())
    if "next" in q or "step" in q:
        return state.get("required_next_validation", "Independent replication is required.")
    if "summary" in q or "overall" in q:
        pr = state["dataset_profile"]
        return (f"Run {state['run_id']}: {pr['task_type']} task, {pr['usable_rows']} rows × {pr['usable_features']} features. "
                f"{state['cycles_completed']} treatment(s) executed after the control; audit "
                f"{state['workflow_audit']['workflow_audit_status']}; scientific claim: {state['scientific_claim_status']}; "
                f"external LLM calls: {state['llm_calls']}.")
    return "I'm a keyword-routed template filler, not a language model. Try: summary | best model | audit | hypotheses | ggt | next step"
