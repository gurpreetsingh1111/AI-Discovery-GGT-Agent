# ResearchAgent (legacy GGT-guided research cycle)
# (extracted from notebook cell 39; logic unchanged)
from .hypothesis_engine import Evidence, Hypothesis, adjudicate  # looked up via globals() in the notebook
from .reproducibility import capture_environment_snapshot

import dataclasses
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional


class ResearchAgent:
    """
    Persistent, evidence-driven autonomous research agent.

    Responsibilities:
      scientific problem -> research state -> hypothesis -> prediction
      -> experiment selection -> real experiment -> evidence -> update
      -> follow-up hypothesis -> next experiment.

    The GGT model is NEVER trained here. `ggt_research_brain` is used only
    for frozen inference/ranking after a checkpoint has already been trained.
    """

    FOLLOWUP_RULES = [
        {
            "hypothesis_id": "H6_gate_ym_interaction",
            "parents": ["H1_yang_mills", "H2_gate"],
            "experiment_id": "gate_ym_ablation",
            "description": (
                "The Yang-Mills and learned-gate effects interact: the effect of "
                "one component depends on the presence of the other."
            ),
            "reason": (
                "Test the pre-declared gate × Yang-Mills interaction after both "
                "component hypotheses have been observed."
            ),
            "priority": 35,
        },
        {
            "hypothesis_id": "H7_gate_curvature_interaction",
            "parents": ["H2_gate", "H3_curvature"],
            "experiment_id": "gate_curvature_ablation",
            "description": (
                "The learned-gate and curvature effects interact rather than acting "
                "independently."
            ),
            "reason": (
                "Test the pre-declared gate × curvature interaction after both "
                "component hypotheses have been observed."
            ),
            "priority": 25,
        },
        {
            "hypothesis_id": "H8_gate_geodesic_interaction",
            "parents": ["H2_gate", "H5_geodesic"],
            "experiment_id": "gate_geodesic_ablation",
            "description": (
                "The learned-gate and geodesic-attention effects interact in the "
                "validation behaviour of the model."
            ),
            "reason": (
                "Test the pre-declared gate × geodesic interaction after both "
                "component hypotheses have been observed."
            ),
            "priority": 15,
        },
    ]

    def __init__(
        self,
        ggt_model=None,
        ggt_research_brain=None,
        experiment_controller=None,
        dataset_profiler=None,
        experiment_manager=None,
        hypothesis_engine=None,
        report_generator=None,
        output_dir="runs/legacy_research_agent",
    ):
        self.ggt_model = ggt_model
        self.ggt_research_brain = ggt_research_brain
        self.experiment_controller = experiment_controller
        self.dataset_profiler = dataset_profiler
        self.experiment_manager = experiment_manager
        self.hypothesis_engine = hypothesis_engine
        self.report_generator = report_generator

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.history: List[Dict[str, Any]] = []
        self.research_question = ""
        self.research_state: Dict[str, Any] = self._default_state()
        self._load_research_state()

    def _default_state(self) -> Dict[str, Any]:
        return {
            "research_question": "",
            "dataset": {},
            "task_type": "unknown",
            "hypotheses": [],
            "active_hypotheses": [],
            "pending_hypotheses": [],
            "completed_experiments": [],
            "evidence_history": [],
            "followup_hypotheses": [],
            "prediction_history": [],
            "selection_history": [],
            "lineage": [],
            "cycles_completed": 0,
            "updated_at": time.time(),
        }

    def _serialize(self, value):
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, dict):
            return {str(k): self._serialize(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._serialize(v) for v in value]
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            try:
                return self._serialize(dataclasses.asdict(value))
            except Exception:
                pass
        if hasattr(value, "tolist"):
            try:
                return self._serialize(value.tolist())
            except Exception:
                pass
        if hasattr(value, "item"):
            try:
                return value.item()
            except Exception:
                pass
        if hasattr(value, "as_dict"):
            try:
                return self._serialize(value.as_dict())
            except Exception:
                pass
        return str(value)

    def _save_json(self, filename: str, data: Dict[str, Any]) -> str:
        path = self.output_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self._serialize(data), f, indent=2, default=str)
        return str(path)

    def _load_research_state(self) -> None:
        path = self.output_dir / "research_state.json"
        if not path.exists():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            state = payload.get("research_state", payload)
            if isinstance(state, dict):
                base = self._default_state()
                base.update(state)
                self.research_state = base
                self.research_question = str(base.get("research_question", ""))
        except Exception as exc:
            print(f"[RESEARCH STATE] Existing state could not be loaded: {exc}")

    def _sync_hypothesis_snapshot(self) -> None:
        if self.experiment_controller is None:
            return
        hypotheses = getattr(self.experiment_controller, "hypotheses", {})
        if not isinstance(hypotheses, dict):
            return
        snapshot = {}
        for hid, h in hypotheses.items():
            snapshot[str(hid)] = {
                "alpha": float(getattr(h, "alpha", 1.0)),
                "beta": float(getattr(h, "beta", 1.0)),
                "status": getattr(h, "status", "untested"),
                "description": getattr(h, "description", ""),
                "metric": getattr(h, "metric", "ValPPL"),
                "expected_direction": getattr(h, "expected_direction", "lower_is_better"),
                "evidence": self._serialize(getattr(h, "evidence", [])),
                "registered_hash": getattr(h, "registered_hash", None),
                "min_effect": getattr(h, "min_effect", None),
                "final_status": getattr(h, "final_status", None),
                "holm_p": getattr(h, "holm_p", None),
            }
        self.research_state["hypotheses_snapshot"] = snapshot

    def restore_hypotheses(self, hypotheses: Dict[str, Any]) -> None:
        saved = self.research_state.get("hypotheses_snapshot", {})
        if not isinstance(saved, dict):
            return
        evidence_cls = globals().get("Evidence")
        for hid, h in hypotheses.items():
            item = saved.get(str(hid))
            if not isinstance(item, dict):
                continue
            try:
                h.alpha = float(item.get("alpha", h.alpha))
                h.beta = float(item.get("beta", h.beta))
                h.status = item.get("status", h.status)
            except Exception:
                pass
            saved_hash = item.get("registered_hash")
            if saved_hash and getattr(h, "registered_hash", None) and saved_hash != h.registered_hash:
                msg = f"{hid}: pre-registration (thresholds/min_effect/direction) changed between sessions"
                print("[PRE-REGISTRATION WARNING]", msg)
                self.research_state.setdefault("prereg_warnings", []).append(msg)
            serialized_evidence = item.get("evidence", [])
            if evidence_cls is not None and isinstance(serialized_evidence, list):
                restored = []
                for raw in serialized_evidence:
                    if not isinstance(raw, dict):
                        continue
                    try:
                        required = {
                            "experiment_id": raw.get("experiment_id", "restored"),
                            "delta_metric": float(raw.get("delta_metric", raw.get("mean_delta_ce", 0.0))),
                            "p_value": float(raw.get("p_value", raw.get("paired_t_p_ce", 1.0))),
                            "effect_size": float(raw.get("effect_size", raw.get("cohens_d_ce", 0.0))),
                            "n_seeds": int(raw.get("n_seeds", 1)),
                            "supports_hypothesis": bool(raw.get("supports_hypothesis", False)),
                            "note": str(raw.get("note", "restored_from_persistent_state")),
                        }
                        _names = {f.name for f in dataclasses.fields(evidence_cls)} if dataclasses.is_dataclass(evidence_cls) else set()
                        _extra = {k: v for k, v in raw.items() if k in _names and k not in required}
                        try:
                            restored.append(evidence_cls(**required, **_extra))   # keep mean/std/CI fields, not only p-value
                        except Exception:
                            restored.append(evidence_cls(**required))
                    except Exception:
                        continue
                if restored:
                    h.evidence = restored
                    if hasattr(h, "recompute"):                      # v2 engine: rebuild posterior from the restored evidence
                        try:
                            h.recompute()
                        except Exception:
                            pass

    def analyze_evidence(self, experiment_id: str, baseline_paths: List[str], ablation_paths: List[str]):
        evidence_engine = None
        if self.experiment_controller is not None:
            evidence_engine = getattr(self.experiment_controller, "evidence_engine", None)
        if evidence_engine is None:
            evidence_engine = self.hypothesis_engine
        if evidence_engine is None or not callable(getattr(evidence_engine, "compare", None)):
            raise RuntimeError("No evidence engine with compare() is configured.")
        evidence = evidence_engine.compare(
            experiment_id=experiment_id,
            baseline_paths=baseline_paths,
            ablation_paths=ablation_paths,
        )
        self.history.append({
            "type": "evidence",
            "experiment_id": experiment_id,
            "evidence": self._serialize(evidence),
            "timestamp": time.time(),
        })
        self.research_state["evidence_history"].append({
            "experiment_id": experiment_id,
            "evidence": self._serialize(evidence),
            "timestamp": time.time(),
        })
        self._sync_hypothesis_snapshot()
        self._save_research_state()
        self.save_history()
        return evidence

    def _interpret_result_legacy(self, evidence) -> Dict[str, Any]:
        if evidence is None:
            return {
                "status": "unknown",
                "confidence": 0.0,
                "interpretation": "No statistical evidence available.",
            }
        supports = getattr(evidence, "supports_hypothesis", None)
        p_value = getattr(evidence, "paired_t_p_ce", None)
        if p_value is None:
            p_value = getattr(evidence, "p_value", None)
        if supports is True:
            status = "supported"
        elif supports is False:
            status = "inconclusive"     # a non-significant result is not evidence AGAINST the hypothesis
        else:
            status = "inconclusive"
        try:
            confidence = 0.0            # 1 - p is not a probability; the hypothesis posterior is used when available
        except Exception:
            confidence = 0.0
        interpretation = {
            "supported": "The observed experiment provides statistical evidence supporting the tested hypothesis.",
            "not_supported": "The observed experiment does not support the tested hypothesis under the current evaluation protocol.",
            "inconclusive": "The available evidence is inconclusive and should not be interpreted as proof of superiority.",
        }[status]
        return {
            "status": status,
            "confidence": confidence,
            "interpretation": interpretation,
            "p_value": p_value,
        }

    def _find_hypothesis_for_evidence(self, evidence):
        eid = getattr(evidence, "experiment_id", None)
        hs = getattr(self.experiment_controller, "hypotheses", {}) if self.experiment_controller is not None else {}
        for h in (hs.values() if isinstance(hs, dict) else hs):
            if any(getattr(e, "experiment_id", None) == eid for e in getattr(h, "evidence", [])):
                return h
        return None

    def interpret_result(self, evidence, hypothesis=None) -> Dict[str, Any]:
        if evidence is None:
            return self._interpret_result_legacy(None)
        hypothesis = hypothesis or self._find_hypothesis_for_evidence(evidence)
        post = getattr(hypothesis, "posterior", None) if hypothesis is not None else None
        if post and "p_benefit" in post:
            status = getattr(hypothesis, "status", "inconclusive")
            final = getattr(hypothesis, "final_status", status)
            text = {
                "supported": "Posterior probability of a meaningful benefit is high and the paired test is significant.",
                "not_supported": "A meaningful benefit is ruled out by the posterior (not merely non-significant).",
                "inconclusive": "Evidence is inconclusive; absence of significance is NOT evidence against the hypothesis.",
            }.get(status, "Evidence is inconclusive.")
            if final == "supported_uncorrected":
                text += " It does not survive family-wise (Holm) correction."
            return {"status": status, "final_status": final, "confidence": float(post["p_benefit"]),
                    "p_value": post.get("p_one_sided"), "credible_interval_95": post.get("ci95"),
                    "interpretation": text, "model": "bayesian_pooled_v2"}
        out = self._interpret_result_legacy(evidence)
        out["model"] = "legacy_significance_only"
        return out

    def _capture_provenance(self, experiment) -> Dict[str, Any]:
        capture = globals().get("capture_environment_snapshot")
        if not callable(capture):
            return {}
        cp = getattr(self.ggt_research_brain, "checkpoint_path", None) if self.ggt_research_brain is not None else None
        try:
            return capture(checkpoint_path=str(cp) if cp else None, extra={
                "experiment_id": self._experiment_value(experiment, "experiment_id"),
                "hypothesis_id": self._experiment_value(experiment, "hypothesis_id"),
                "config_name": self._experiment_value(experiment, "config_name"),
                "seeds": self._experiment_value(experiment, "seeds", []),
                "train_steps": self._experiment_value(experiment, "train_steps")})
        except Exception as exc:
            return {"provenance_error": str(exc)}

    def _hypothesis_state(self, hypothesis_id) -> Dict[str, Any]:
        hs = getattr(self.experiment_controller, "hypotheses", {}) if self.experiment_controller is not None else {}
        h = hs.get(hypothesis_id) if isinstance(hs, dict) else None
        if h is None:
            return {}
        return self._serialize({"status": getattr(h, "status", None), "final_status": getattr(h, "final_status", None),
                                "posterior_probability": getattr(h, "posterior_probability", None), "holm_p": getattr(h, "holm_p", None),
                                "posterior": getattr(h, "posterior", None),
                                "prereg_intact": h.prereg_intact() if hasattr(h, "prereg_intact") else None})

    def _save_research_state(self) -> str:
        self.research_state["updated_at"] = time.time()
        return self._save_json(
            "research_state.json",
            {"research_state": self.research_state},
        )

    def save_history(self) -> str:
        return self._save_json(
            "research_history.json",
            {"history": self.history},
        )

    def _append_lineage(self, record: Dict[str, Any]) -> None:
        path = self.output_dir / "experiment_lineage.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(self._serialize(record), default=str) + "\n")
        self.research_state["lineage"].append(self._serialize(record))

    def _call_component(self, component, method_names, *args, **kwargs):
        if component is None:
            return None
        for name in method_names:
            method = getattr(component, name, None)
            if not callable(method):
                continue
            try:
                return method(*args, **kwargs)
            except TypeError:
                continue
        return None

    def _call_variants(self, component, method_names, variants):
        if component is None:
            return None
        for name in method_names:
            method = getattr(component, name, None)
            if not callable(method):
                continue
            for args, kwargs in variants:
                try:
                    return method(*args, **kwargs)
                except TypeError:
                    continue
        return None

    def profile_dataset(self, dataset_path: str) -> Dict[str, Any]:
        if self.dataset_profiler is not None:
            result = self._call_component(
                self.dataset_profiler,
                ["profile", "profile_dataset", "analyze", "inspect"],
                dataset_path,
            )
            if result is not None:
                return self._normalize_profile(result, dataset_path)

        path = Path(dataset_path)
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        suffix = path.suffix.lower()
        profile = {
            "dataset_path": str(path),
            "dataset_name": path.name,
            "file_type": suffix,
            "size_bytes": path.stat().st_size,
            "task_type": "unknown",
        }
        if suffix in {".csv", ".json", ".parquet", ".arrow"}:
            profile["structured_data"] = True
        elif suffix in {".txt", ".md"}:
            profile["structured_data"] = False
            profile["task_type"] = "nlp"
        return profile

    def _normalize_profile(self, profile, dataset_path):
        result = dict(profile) if isinstance(profile, dict) else {"profile": str(profile)}
        result.setdefault("dataset_path", str(dataset_path))
        result.setdefault("task_type", "unknown")
        return result

    def detect_task(self, profile: Dict[str, Any]) -> str:
        if self.dataset_profiler is not None:
            result = self._call_component(
                self.dataset_profiler,
                ["detect_task", "infer_task", "detect_task_type"],
                profile,
            )
            if result is not None:
                if isinstance(result, dict):
                    return str(result.get("task_type", result.get("task", "unknown")))
                return str(result)

        task = profile.get("task_type")
        if task not in {None, "", "unknown"}:
            return task
        file_type = profile.get("file_type", "")
        if file_type in {".txt", ".md"}:
            return "nlp"
        target_type = profile.get("target_type", "")
        if profile.get("target_column") is not None:
            if target_type in {"categorical", "classification"}:
                return "classification"
            if target_type in {"continuous", "numeric", "regression"}:
                return "regression"
        return "unknown"

    def understand_dataset(self, dataset_path: str) -> Dict[str, Any]:
        profile = self.profile_dataset(dataset_path)
        profile["task_type"] = self.detect_task(profile)
        return profile

    def generate_hypotheses(self, profile: Dict[str, Any], user_query: str = "") -> List[Dict[str, Any]]:
        if self.hypothesis_engine is not None:
            result = self._call_variants(
                self.hypothesis_engine,
                ["generate", "generate_hypotheses", "propose"],
                [((profile, user_query), {}), ((profile,), {}), ((), {"profile": profile, "user_query": user_query})],
            )
            if result is not None:
                return self._normalize_hypotheses(result)

        task = profile.get("task_type", "unknown")
        if task == "nlp":
            return [
                {"id": "H1", "description": "The learned language representation improves language-model performance.", "status": "untested"},
                {"id": "H2", "description": "The proposed architecture generalizes beyond its training distribution.", "status": "untested"},
            ]
        if task == "classification":
            return [
                {"id": "H1", "description": "A stronger representation improves validation performance.", "status": "untested"},
                {"id": "H2", "description": "Regularization improves generalization.", "status": "untested"},
            ]
        if task == "regression":
            return [
                {"id": "H1", "description": "Learned representations reduce prediction error.", "status": "untested"},
                {"id": "H2", "description": "Regularization improves out-of-sample performance.", "status": "untested"},
            ]
        return [{"id": "H1", "description": "The selected architecture provides measurable improvement over the baseline.", "status": "untested"}]

    def _normalize_hypotheses(self, hypotheses) -> List[Dict[str, Any]]:
        if hypotheses is None:
            return []
        if isinstance(hypotheses, dict):
            if "id" in hypotheses or "hypothesis_id" in hypotheses or "description" in hypotheses:
                hypotheses = [hypotheses]
            else:
                hypotheses = [
                    {"id": k, **(v if isinstance(v, dict) else {"description": str(v)})}
                    for k, v in hypotheses.items()
                ]
        out = []
        for item in hypotheses:
            if isinstance(item, dict):
                entry = dict(item)
                entry.setdefault("id", entry.get("hypothesis_id", f"H{len(out)+1}"))
                entry.setdefault("description", entry.get("text", entry.get("claim", "")))
                entry.setdefault("status", "untested")
                out.append(entry)
            else:
                out.append({"id": str(item), "description": str(item), "status": "untested"})
        return out

    def initialize_research_state(self, user_query: str, dataset_path: Optional[str] = None) -> Dict[str, Any]:
        profile = self.understand_dataset(dataset_path) if dataset_path else {}
        initial = self.generate_hypotheses(profile, user_query) if profile else []
        self.research_question = user_query
        self.research_state["research_question"] = user_query
        self.research_state["dataset"] = profile
        self.research_state["task_type"] = profile.get("task_type", "unknown")
        if initial and not self.research_state.get("hypotheses"):
            self.research_state["hypotheses"] = initial
        self.research_state["active_hypotheses"] = [x.get("id") for x in self.research_state.get("hypotheses", []) if isinstance(x, dict) and x.get("id")]
        self._sync_hypothesis_snapshot()
        self._save_research_state()
        return dict(self.research_state)

    def get_research_context(self) -> Dict[str, Any]:
        return self._serialize(dict(self.research_state))

    def _extract_experiment(self, result):
        if isinstance(result, tuple) and len(result) == 2:
            return result[0]
        if isinstance(result, dict):
            return result.get("experiment")
        return getattr(result, "experiment", None)

    def _extract_evidence(self, result):
        if isinstance(result, tuple) and len(result) == 2:
            return result[1]
        if isinstance(result, dict):
            return result.get("evidence") or result.get("statistical_evidence")
        return getattr(result, "evidence", None)

    def _experiment_value(self, experiment, name, default=None):
        if experiment is None:
            return default
        if isinstance(experiment, dict):
            return experiment.get(name, default)
        return getattr(experiment, name, default)

    def _hypothesis_for_experiment(self, experiment):
        hid = self._experiment_value(experiment, "hypothesis_id")
        if hid is None or self.experiment_controller is None:
            return None
        hypotheses = getattr(self.experiment_controller, "hypotheses", {})
        if isinstance(hypotheses, dict):
            return hypotheses.get(hid)
        for h in hypotheses:
            if getattr(h, "hypothesis_id", None) == hid:
                return h
        return None

    def _pre_register_prediction(self, experiment):
        hypothesis = self._hypothesis_for_experiment(experiment)
        if hypothesis is None or not hasattr(hypothesis, "set_prediction"):
            return None
        experiment_id = self._experiment_value(experiment, "experiment_id", "unknown")
        predictions = getattr(hypothesis, "_predictions", [])
        if any(getattr(p, "experiment_id", None) == experiment_id and getattr(p, "observed_delta", None) is None for p in predictions):
            return None
        history = list(getattr(hypothesis, "evidence", []))
        magnitudes = []
        for e in history:
            delta = getattr(e, "delta_metric", None)
            if delta is None:
                delta = getattr(e, "mean_delta_ce", None)
            if delta is not None:
                try:
                    magnitudes.append(abs(float(delta)))
                except Exception:
                    pass
        magnitude = float(sorted(magnitudes)[len(magnitudes)//2]) if magnitudes else 0.01
        direction = getattr(hypothesis, "expected_direction", "lower_is_better")
        # Ablation-vs-baseline convention: removal of a helpful component is
        # predicted to worsen the validation metric, so delta > 0 for CE/PPL.
        predicted_delta = magnitude if direction == "lower_is_better" else -magnitude
        prediction = hypothesis.set_prediction(
            experiment_id=experiment_id,
            predicted_delta=predicted_delta,
            rationale=(
                "Pre-registered directional prediction derived from the hypothesis "
                "metric direction and prior observed effect magnitudes; it is resolved "
                "only after the real multi-seed experiment completes."
            ),
        )
        record = {
            "experiment_id": experiment_id,
            "hypothesis_id": getattr(hypothesis, "hypothesis_id", None),
            "predicted_delta": predicted_delta,
            "predicted_direction": getattr(prediction, "predicted_direction", None),
            "rationale": getattr(prediction, "rationale", ""),
            "timestamp": time.time(),
        }
        self.research_state["prediction_history"].append(record)
        return record

    def _resolve_prediction(self, experiment, evidence):
        hypothesis = self._hypothesis_for_experiment(experiment)
        if hypothesis is None or not hasattr(hypothesis, "resolve_prediction"):
            return None
        experiment_id = self._experiment_value(experiment, "experiment_id", "unknown")
        delta = getattr(evidence, "delta_metric", None)
        if delta is None:
            delta = getattr(evidence, "mean_delta_ce", None)
        if delta is None:
            return None
        prediction = hypothesis.resolve_prediction(experiment_id, float(delta))
        if prediction is None:
            return None
        return {
            "experiment_id": experiment_id,
            "observed_delta": float(delta),
            "was_correct_direction": prediction.was_correct_direction,
            "magnitude_error": prediction.magnitude_error,
        }

    def _hypothesis_observed(self, hypothesis_id: str) -> bool:
        if self.experiment_controller is None:
            return False
        hypotheses = getattr(self.experiment_controller, "hypotheses", {})
        h = hypotheses.get(hypothesis_id) if isinstance(hypotheses, dict) else None
        if h is None:
            return False
        try:
            return h.n_observations() > 0
        except Exception:
            return False

    def _activate_dynamic_experiment(self, experiment_id: str, hypothesis_id: str) -> bool:
        if self.experiment_controller is None:
            return False
        catalog = getattr(self.experiment_controller, "experiment_catalog", None)
        if not isinstance(catalog, list):
            try:
                catalog = list(catalog)
            except Exception:
                return False
        changed = False
        new_catalog = []
        for exp in catalog:
            if getattr(exp, "experiment_id", None) == experiment_id and getattr(exp, "hypothesis_id", None) != hypothesis_id:
                try:
                    exp = replace(exp, hypothesis_id=hypothesis_id)
                except Exception:
                    pass
                changed = True
            new_catalog.append(exp)
        if changed:
            self.experiment_controller.experiment_catalog = new_catalog
            selector = getattr(self.experiment_controller, "selector", None)
            if selector is not None and hasattr(selector, "catalog"):
                selector.catalog = list(new_catalog)
                selector._id_to_def = {getattr(x, "experiment_id", None): x for x in new_catalog}
        return changed

    def _generate_followup_hypotheses(self, completed_experiment=None, evidence=None) -> List[Dict[str, Any]]:
        hypotheses = getattr(self.experiment_controller, "hypotheses", {}) if self.experiment_controller is not None else {}
        candidates = []
        for rule in self.FOLLOWUP_RULES:
            hid = rule["hypothesis_id"]
            if isinstance(hypotheses, dict) and hid in hypotheses:
                continue
            if all(self._hypothesis_observed(parent) for parent in rule["parents"]):
                candidates.append(dict(rule))

        # Non-executable scientific follow-up suggestions from the hypothesis
        # object are still persisted when a negative/inconclusive result arrives.
        if completed_experiment is not None:
            parent = self._hypothesis_for_experiment(completed_experiment)
            if parent is not None and hasattr(parent, "propose_followup"):
                try:
                    suggestion = parent.propose_followup()
                except Exception:
                    suggestion = None
                if suggestion:
                    self.research_state["followup_hypotheses"].append({
                        "type": "non_executable_followup",
                        **self._serialize(suggestion),
                    })

        if not candidates:
            return []

        # GGT ranks the executable follow-up candidates using the frozen model.
        ranked = []
        brain = self.ggt_research_brain
        state_text = ""
        if brain is not None:
            try:
                state_text = brain.build_state_text(hypotheses, getattr(getattr(self.experiment_controller, "selector", None).selector, "history", []))
            except Exception:
                state_text = "Autonomous scientific research state."

        for candidate in candidates:
            score = 0.0
            if brain is not None:
                text = (
                    f"Follow-up hypothesis {candidate['hypothesis_id']}. "
                    f"{candidate['description']} "
                    f"Experiment={candidate['experiment_id']}. "
                    f"Reason={candidate['reason']}."
                )
                try:
                    score = float(brain.candidate_affinity(state_text, text))
                except Exception:
                    score = 0.0
            candidate["ggt_affinity"] = score
            ranked.append(candidate)

        ranked.sort(key=lambda x: (x.get("ggt_affinity", 0.0), x.get("priority", 0)), reverse=True)
        selected = ranked[:1]

        # Create real Hypothesis objects and activate the corresponding
        # pre-declared catalog experiment. No new training configuration is invented.
        Hypothesis = globals().get("Hypothesis")
        for item in selected:
            if Hypothesis is None or not isinstance(hypotheses, dict):
                continue
            _kw = dict(hypothesis_id=item["hypothesis_id"], description=item["description"], metric="ValPPL", expected_direction="lower_is_better")
            try:
                try:
                    hypotheses[item["hypothesis_id"]] = Hypothesis(**_kw, kind="interaction")
                except TypeError:                                   # older Hypothesis class without v2 fields
                    hypotheses[item["hypothesis_id"]] = Hypothesis(**_kw)
            except Exception:
                continue
            self.research_state.setdefault("methodology_warnings", []).append(
                f"{item['hypothesis_id']}: interaction claim needs a 4-cell difference-in-differences contrast; "
                f"the catalog experiment is a joint-removal ablation, which does not by itself test interaction.")
            self._activate_dynamic_experiment(
                item["experiment_id"],
                item["hypothesis_id"],
            )
            self.research_state["followup_hypotheses"].append({
                "type": "activated",
                **self._serialize(item),
                "activated_at": time.time(),
            })
            self.research_state["pending_hypotheses"].append(item["hypothesis_id"])

        return selected

    def _record_cycle(self, experiment, evidence, elapsed_seconds: float, prediction, prediction_result, followups):
        adjudicate_fn = globals().get("adjudicate")          # v2 engine: Holm over the WHOLE registered family
        _hs = getattr(self.experiment_controller, "hypotheses", {}) if self.experiment_controller is not None else {}
        if callable(adjudicate_fn) and _hs:
            try:
                self.research_state["family_adjudication"] = self._serialize(adjudicate_fn(_hs))
            except Exception:
                pass
        hypothesis_id = self._experiment_value(experiment, "hypothesis_id")
        experiment_id = self._experiment_value(experiment, "experiment_id")
        status = getattr(evidence, "supports_hypothesis", None)
        p_value = getattr(evidence, "paired_t_p_ce", None)
        if p_value is None:
            p_value = getattr(evidence, "p_value", None)
        effect = getattr(evidence, "cohens_d_ce", None)
        if effect is None:
            effect = getattr(evidence, "effect_size", None)

        selector = getattr(self.experiment_controller, "selector", None)
        raw_selector = getattr(selector, "selector", selector)
        selection_trace = getattr(selector, "last_selection_trace", [])
        last_selection = selection_trace[-1] if selection_trace else None

        record = {
            "timestamp": time.time(),
            "cycle": int(self.research_state.get("cycles_completed", 0)) + 1,
            "experiment_id": experiment_id,
            "hypothesis_id": hypothesis_id,
            "config_name": self._experiment_value(experiment, "config_name"),
            "seeds": self._experiment_value(experiment, "seeds", []),
            "train_steps": self._experiment_value(experiment, "train_steps"),
            "supports_hypothesis": status,
            "p_value": p_value,
            "effect_size": effect,
            "prediction": prediction,
            "prediction_resolution": prediction_result,
            "selection_trace": last_selection,
            "ggt_checkpoint": str(getattr(self.ggt_research_brain, "checkpoint_path", "")) if self.ggt_research_brain is not None else None,
            "evidence": self._serialize(evidence),
            "elapsed_seconds": elapsed_seconds,
            "followups": self._serialize(followups),
            "provenance": self._capture_provenance(experiment),
            "hypothesis_state": self._hypothesis_state(hypothesis_id),
        }
        self.research_state["completed_experiments"].append({
            "experiment_id": experiment_id,
            "hypothesis_id": hypothesis_id,
            "config_name": self._experiment_value(experiment, "config_name"),
            "seeds": self._experiment_value(experiment, "seeds", []),
            "status": status,
            "p_value": p_value,
            "effect_size": effect,
        })
        self.research_state["evidence_history"].append(record)
        self.research_state["selection_history"].append(last_selection)
        self.research_state["cycles_completed"] = int(self.research_state.get("cycles_completed", 0)) + 1
        self.research_state["last_experiment"] = self._serialize(experiment)
        self.research_state["last_evidence"] = self._serialize(evidence)
        self._append_lineage(record)
        self._sync_hypothesis_snapshot()
        self._save_research_state()
        return record

    def select_experiments(self, max_experiments: int = 1):
        if max_experiments <= 0:
            raise ValueError("max_experiments must be greater than zero.")
        if self.experiment_controller is None:
            raise RuntimeError("Experiment controller is not configured.")
        selector = getattr(self.experiment_controller, "selector", None)
        catalog = getattr(self.experiment_controller, "experiment_catalog", None)
        if selector is None or catalog is None:
            raise RuntimeError("Experiment controller is missing selector or catalog.")
        experiments = []
        for _ in range(max_experiments):
            experiment = selector.select_next_experiment(catalog)
            if experiment is None:
                break
            experiments.append(experiment)
        return experiments

    def run_experiment_cycle(self):
        if self.experiment_controller is None:
            raise RuntimeError("Experiment controller is not configured.")

        start = time.time()

        # Preview the same deterministic selection once so the prediction exists
        # BEFORE the real experiment starts.
        preview = None
        try:
            selected = self.select_experiments(1)
            preview = selected[0] if selected else None
        except Exception:
            preview = None

        prediction = self._pre_register_prediction(preview) if preview is not None else None

        result = self.experiment_controller.run_one_cycle()
        experiment = self._extract_experiment(result)
        evidence = self._extract_evidence(result)
        prediction_result = self._resolve_prediction(experiment, evidence)
        followups = self._generate_followup_hypotheses(
            completed_experiment=experiment,
            evidence=evidence,
        )

        cycle_record = self._record_cycle(
            experiment,
            evidence,
            time.time() - start,
            prediction,
            prediction_result,
            followups,
        )

        self.history.append({
            "type": "experiment_cycle",
            "cycle": cycle_record["cycle"],
            "result": self._serialize(result),
            "cycle_record": cycle_record,
            "timestamp": time.time(),
        })
        self.save_history()
        return result

    def run_autonomous_cycles(self, max_cycles: int):
        if max_cycles <= 0:
            raise ValueError("max_cycles must be greater than zero.")
        results = []
        for _ in range(max_cycles):
            results.append(self.run_experiment_cycle())
        return results

    def build_research_state(self, user_query: str, dataset_path: Optional[str] = None):
        return self.initialize_research_state(user_query, dataset_path)

    def research(self, user_query: str, dataset_path: Optional[str] = None, run_experiments: bool = False, max_cycles: int = 1):
        state = self.build_research_state(user_query, dataset_path)
        result = {
            "query": user_query,
            "dataset": state.get("dataset", {}),
            "task_type": state.get("task_type", "unknown"),
            "hypotheses": state.get("hypotheses", []),
            "experiments": [],
            "research_state": self.get_research_context(),
        }
        if run_experiments:
            result["experiments"] = self.run_autonomous_cycles(max_cycles)
        result["research_state"] = self.get_research_context()
        result["saved_result"] = self._save_json("research_result.json", result)
        self.history.append({"type": "research_request", "result": self._serialize(result), "timestamp": time.time()})
        self.save_history()
        return result

    def ask(self, query: str, dataset_path: Optional[str] = None, run_experiments: bool = False, max_cycles: int = 1):
        if not isinstance(query, str):
            raise TypeError("query must be a string.")
        query = query.strip()
        if not query:
            raise ValueError("query cannot be empty.")
        lowered = query.lower()
        if dataset_path is None and lowered in {"summary", "status", "research state", "research_state"}:
            return {"query": query, "status": "ok", "research_state": self.get_research_context()}
        if dataset_path is None and lowered in {"results", "history"}:
            return {
                "query": query,
                "status": "ok",
                "completed_experiments": self.research_state.get("completed_experiments", []),
                "evidence_history": self.research_state.get("evidence_history", []),
            }
        if dataset_path is None and lowered in {"lineage", "research lineage", "timeline"}:
            return {
                "query": query,
                "status": "ok",
                "lineage": self.research_state.get("lineage", []),
            }
        return self.research(query, dataset_path, run_experiments, max_cycles)

    def status(self):
        controller_status = None
        if self.experiment_controller is not None:
            method = getattr(self.experiment_controller, "status", None)
            if callable(method):
                try:
                    controller_status = method()
                except Exception as exc:
                    controller_status = {"error": str(exc)}
        return {
            "agent": "ResearchAgent",
            "model_loaded": self.ggt_model is not None,
            "ggt_research_brain_loaded": self.ggt_research_brain is not None,
            "experiment_controller": self.experiment_controller is not None,
            "experiment_manager": self.experiment_manager is not None,
            "hypothesis_engine": self.hypothesis_engine is not None,
            "cycles_completed": self.research_state.get("cycles_completed", 0),
            "completed_experiments": len(self.research_state.get("completed_experiments", [])),
            "followups_generated": len(self.research_state.get("followup_hypotheses", [])),
            "output_dir": str(self.output_dir),
            "controller_status": controller_status,
        }


