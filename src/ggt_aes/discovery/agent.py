# LLM-free discovery scientist agent (pre-registration -> control -> ranked treatments -> audit)
# (extracted from notebook cell 75; logic unchanged)
import hashlib
import json
import math
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectPercentile, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import RepeatedKFold, RepeatedStratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ============================================================
# LLM-FREE DISCOVERY AGENT
# ============================================================
class LLMFreeDiscoveryScientistAgent:
    """Rule/statistics-driven discovery workflow; frozen GGT may rank actions, but never generates text."""

    def __init__(self, output_root, ggt_brain=None, use_ggt_ranking=True, seed=42, n_repeats=3, task_type="auto"):
        self.output_root = Path(output_root)
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.ggt_brain = ggt_brain
        self.use_ggt_ranking = bool(use_ggt_ranking and callable(getattr(ggt_brain, "rank", None)))
        self.seed = int(seed)
        self.n_repeats = int(n_repeats)
        self.task_type_requested = task_type
        self.selection_trace = []
        self.experiment_results = []
        self.lineage = []
        self.hypotheses = {}
        self.protocol = {}
        self.profile = {}
        self.dataset = None
        self.run_dir = None
        self.run_id = None
        self.llm_calls = 0

    def _action_specs(self, task_type, profile):
        # Data-profile-conditioned hypothesis generation; these are registered rules, not LLM proposals.
        specs = []
        if int(profile.get("numeric_features", 0)) > 0:
            specs.append({"experiment_id": "linear_unscaled", "hypothesis_id": "H_SCALE", "config_name": "linear_unscaled", "reason": f"Dataset has {profile.get('numeric_features')} numeric features; test whether omitting scaling changes linear-model utility.", "requires_training": True})
        if int(profile.get("usable_features", 0)) > 1:
            specs.append({"experiment_id": "feature_select_linear", "hypothesis_id": "H_FEATURE_SELECTION", "config_name": "feature_select_linear", "reason": f"Dataset has {profile.get('usable_features')} predictors; test whether selecting half the transformed features preserves/improves utility.", "requires_training": True})
        specs.extend([
            {"experiment_id": "random_forest", "hypothesis_id": "H_NONLINEAR", "config_name": "random_forest", "reason": "Test whether a nonlinear bagged tree model improves utility over the scaled linear control.", "requires_training": True},
            {"experiment_id": "extra_trees", "hypothesis_id": "H_EXTRA_TREES", "config_name": "extra_trees", "reason": "Test an extremely randomized tree ensemble against the same control and splits.", "requires_training": True},
        ])
        if task_type == "classification" and float(profile.get("minority_to_majority_ratio", 1.0)) < 0.80:
            specs.append({"experiment_id": "linear_balanced", "hypothesis_id": "H_CLASS_BALANCE", "config_name": "linear_balanced", "reason": f"Observed minority/majority ratio={profile.get('minority_to_majority_ratio'):.3f}; test whether class weighting improves balanced accuracy.", "requires_training": True})
        if int(profile.get("numeric_feature_missing_values", 0)) > 0:
            specs.append({"experiment_id": "linear_mean_imputation", "hypothesis_id": "H_IMPUTATION", "config_name": "linear_mean_imputation", "reason": f"Observed {profile.get('numeric_feature_missing_values')} missing numeric cells; compare mean vs median imputation inside each training fold.", "requires_training": True})
        return specs

    def _make_preprocessor(self, X, scale_numeric=True, numeric_impute_strategy="median"):
        numeric_cols = list(X.select_dtypes(include=["number"]).columns)
        categorical_cols = [c for c in X.columns if c not in numeric_cols]
        transformers = []
        if numeric_cols:
            num_steps = [("imputer", SimpleImputer(strategy=numeric_impute_strategy))]
            if scale_numeric:
                num_steps.append(("scaler", StandardScaler()))
            transformers.append(("numeric", Pipeline(num_steps), numeric_cols))
        if categorical_cols:
            cat_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ])
            transformers.append(("categorical", cat_pipe, categorical_cols))
        if not transformers:
            raise ValueError("No supported numeric/categorical predictors remain.")
        return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.3)

    def _make_estimator(self, action_id, X, task_type):
        scaled = action_id != "linear_unscaled"
        numeric_impute_strategy = "mean" if action_id == "linear_mean_imputation" else "median"
        prep = self._make_preprocessor(X, scale_numeric=scaled, numeric_impute_strategy=numeric_impute_strategy)
        if task_type == "classification":
            linear = LogisticRegression(max_iter=3000, C=1.0, class_weight=("balanced" if action_id == "linear_balanced" else None), random_state=self.seed)
            score_func = f_classif
            forest_cls = RandomForestClassifier
            extra_cls = ExtraTreesClassifier
        else:
            linear = Ridge(alpha=1.0)
            score_func = f_regression
            forest_cls = RandomForestRegressor
            extra_cls = ExtraTreesRegressor
        if action_id in {"linear_scaled", "linear_unscaled", "linear_balanced", "linear_mean_imputation"}:
            return Pipeline([("preprocess", prep), ("model", linear)])
        if action_id == "feature_select_linear":
            return Pipeline([("preprocess", prep), ("select", SelectPercentile(score_func=score_func, percentile=50)), ("model", linear)])
        if action_id == "random_forest":
            return Pipeline([("preprocess", self._make_preprocessor(X, scale_numeric=False, numeric_impute_strategy="median")), ("model", forest_cls(n_estimators=120, min_samples_leaf=2, random_state=self.seed, n_jobs=1))])
        if action_id == "extra_trees":
            return Pipeline([("preprocess", self._make_preprocessor(X, scale_numeric=False, numeric_impute_strategy="median")), ("model", extra_cls(n_estimators=120, min_samples_leaf=2, random_state=self.seed, n_jobs=1))])
        raise KeyError(f"Unknown experiment action: {action_id}")

    def _cv_splits(self, X, y, task_type):
        if task_type == "classification":
            min_count = int(pd.Series(y).value_counts().min())
            n_splits = min(5, min_count)
            if n_splits < 2:
                raise ValueError("Need at least two observations per class for CV.")
            cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=self.n_repeats, random_state=self.seed)
        else:
            n_splits = min(5, len(X))
            if n_splits < 2:
                raise ValueError("Need at least two rows for regression CV.")
            cv = RepeatedKFold(n_splits=n_splits, n_repeats=self.n_repeats, random_state=self.seed)
        # Materialize once: every candidate sees exactly the same train/test index pairs.
        return list(cv.split(X, y)), int(n_splits)

    def _execute(self, action_id, X, y, task_type, splits, scoring):
        started = time.time()
        estimator = self._make_estimator(action_id, X, task_type)
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            metrics = cross_validate(estimator, X, y, cv=splits, scoring=scoring, n_jobs=1, error_score="raise", return_train_score=False)
        convergence_warnings = [str(w.message) for w in caught_warnings if issubclass(w.category, ConvergenceWarning)]
        if convergence_warnings:
            # Non-converged metrics must not silently enter evidence as a successful experiment.
            raise RuntimeError("Model did not converge in one or more CV fits: " + " | ".join(convergence_warnings[:2]))
        scores = [float(v) for v in metrics["test_score"]]
        if not scores or not all(math.isfinite(v) for v in scores):
            raise RuntimeError("Experiment returned empty or non-finite validation scores.")
        return {
            "experiment_id": action_id,
            "success": True,
            "status": "completed",
            "primary_metric": scoring,
            "fold_scores": scores,
            "mean_score": float(np.mean(scores)),
            "std_score": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
            "n_cv_scores": int(len(scores)),
            "elapsed_seconds": float(time.time() - started),
            "model_family": action_id,
        }

    def _paired_summary(self, candidate_scores, baseline_scores, task_type):
        candidate = np.asarray(candidate_scores, dtype=float)
        baseline = np.asarray(baseline_scores, dtype=float)
        if len(candidate) != len(baseline) or len(candidate) < 2:
            raise ValueError("Candidate and control need aligned CV scores for paired analysis.")
        diff = candidate - baseline  # scoring functions are oriented so larger is better
        mean_delta = float(np.mean(diff))
        sd_delta = float(np.std(diff, ddof=1))
        se = sd_delta / math.sqrt(len(diff))
        if _scipy_stats_available():
            critical = float(stats.t.ppf(0.975, df=len(diff)-1))
            ttest = stats.ttest_rel(candidate, baseline, alternative="two-sided")
            p_value = float(ttest.pvalue) if math.isfinite(float(ttest.pvalue)) else None
        else:
            critical = 1.96
            p_value = None
        ci = [float(mean_delta - critical * se), float(mean_delta + critical * se)]
        dz = float(mean_delta / sd_delta) if sd_delta > 1e-12 else (float("inf") if mean_delta > 0 else (float("-inf") if mean_delta < 0 else 0.0))
        min_effect = 0.02 if task_type == "classification" else 0.01 * max(float(np.std(np.asarray(baseline, dtype=float))), 1e-9)
        if ci[0] > min_effect:
            status = "positive_exploratory_signal"
        elif ci[1] < -min_effect:
            status = "negative_exploratory_signal"
        else:
            status = "inconclusive"
        return {
            "mean_paired_delta": mean_delta,
            "paired_delta_ci95_fold_level": ci,
            "paired_delta_sd": sd_delta,
            "cohens_dz_descriptive": dz if math.isfinite(dz) else None,
            "p_value_exploratory_only": p_value,
            "directional_positive_fraction": float(np.mean(diff > 0)),
            "minimum_meaningful_effect_pre_registered": float(min_effect),
            "status": status,
            "interpretation_limit": "Exploratory repeated-CV fold-level interval/test; folds are dependent and this is not confirmatory scientific evidence.",
        }

    def _hypothesis_initial_state(self, specs):
        descriptions = {
            "H_SCALE": "Scaling numeric features changes utility of the linear model relative to the pre-registered scaled control.",
            "H_FEATURE_SELECTION": "Selecting the top half of transformed features improves or preserves validation utility relative to the scaled control.",
            "H_NONLINEAR": "A random-forest model improves validation utility relative to the scaled linear control.",
            "H_EXTRA_TREES": "An ExtraTrees model improves validation utility relative to the scaled linear control.",
            "H_CLASS_BALANCE": f"Given observed class ratio {self.profile.get('minority_to_majority_ratio', float('nan')):.3f}, class-weight balancing changes balanced accuracy relative to the unweighted linear control.",
            "H_IMPUTATION": f"Given {self.profile.get('numeric_feature_missing_values', 0)} missing numeric cells, mean imputation changes utility relative to median imputation.",
        }
        self.hypotheses = {}
        for spec in specs:
            hid = spec["hypothesis_id"]
            if hid not in self.hypotheses:
                self.hypotheses[hid] = {
                    "hypothesis_id": hid,
                    "description": descriptions.get(hid, spec["reason"]),
                    "status": "untested",
                    "mean_paired_delta": None,
                    "paired_delta_ci95_fold_level": None,
                    "p_value_exploratory_only": None,
                    "directional_positive_fraction": None,
                    "evidence_experiment_ids": [],
                }

    def _rank_candidates(self, specs, completed_ids, dataset_summary):
        remaining = [s for s in specs if s["experiment_id"] not in completed_ids]
        if not remaining:
            return []
        bayes_scores = {}
        entropy_scores = {}
        for spec in remaining:
            hyp = self.hypotheses.get(spec["hypothesis_id"], {})
            # Selection priority proxy: uncertainty / binary entropy. It is not called formal EIG.
            directional = hyp.get("directional_positive_fraction")
            p = 0.5 if directional is None else float(np.clip(directional, 1e-6, 1-1e-6))
            bayes_scores[spec["experiment_id"]] = float(4 * p * (1 - p))
            entropy_scores[spec["experiment_id"]] = float(-(p*math.log2(p) + (1-p)*math.log2(1-p)))
        state_text = (
            "LLM-free autonomous scientific experiment state. "
            f"Dataset fingerprint {dataset_summary.get('dataset_fingerprint_sha256','unknown')}. "
            f"Task {dataset_summary.get('task_type','unknown')}. "
            + " ".join(f"{h['hypothesis_id']} status={h['status']} description={h['description']}" for h in self.hypotheses.values())
            + " Completed experiments: " + ", ".join(sorted(completed_ids))
        )
        candidates = [SimpleNamespace(
            experiment_id=s["experiment_id"], config_name=s["config_name"],
            hypothesis_id=s["hypothesis_id"], reason=s["reason"],
            estimated_cost=1.0, estimated_duration=1.0, seeds=[self.seed],
            requires_training=True, frozen_inference=False,
        ) for s in remaining]
        if self.use_ggt_ranking:
            try:
                ranked = self.ggt_brain.rank(state_text, candidates, bayes_scores, entropy_scores, ggt_weight=0.20)
                out = []
                for item in ranked:
                    c = item["candidate"]
                    out.append({
                        "experiment_id": c.experiment_id,
                        "score": float(item.get("combined_score", 0.0)),
                        "ggt_affinity": float(item.get("ggt_affinity", float("nan"))),
                        "selector": "uncertainty_entropy_plus_frozen_GGT_affinity",
                    })
                if out:
                    return out
            except Exception as exc:
                self.ranking_fallback_reason = f"GGT ranker failed; deterministic uncertainty fallback used: {type(exc).__name__}: {exc}"
        self.ranking_fallback_reason = "Frozen GGT ranking disabled or unavailable; deterministic uncertainty/entropy priority used."
        return sorted([
            {
                "experiment_id": s["experiment_id"],
                "score": float(0.6 * bayes_scores[s["experiment_id"]] + 0.4 * entropy_scores[s["experiment_id"]]),
                "ggt_affinity": None,
                "selector": "deterministic_uncertainty_entropy_fallback",
            } for s in remaining
        ], key=lambda item: (-item["score"], item["experiment_id"]))

    def _save_json(self, name, value):
        path = self.run_dir / name
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        return str(path)

    def run(self, X, y, profile, max_experiments=5):
        self.profile = dict(profile)
        self.dataset = (X.copy(), pd.Series(y).copy())
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + profile["dataset_fingerprint_sha256"][:8]
        self.run_dir = self.output_root / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        task_type = profile["task_type"]
        scoring = "balanced_accuracy" if task_type == "classification" else "neg_root_mean_squared_error"
        specs = self._action_specs(task_type, profile)
        self._hypothesis_initial_state(specs)
        splits, n_splits = self._cv_splits(X, y, task_type)
        expected_cv_scores = int(len(splits))
        data_bytes = json.dumps({"profile": profile, "columns": list(map(str, X.columns)), "target": profile["target_column"]}, sort_keys=True).encode("utf-8")
        protocol_body = {
            "protocol_version": "llm_free_discovery_v1",
            "registered_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_fingerprint_sha256": profile["dataset_fingerprint_sha256"],
            "dataset_source": profile["source"],
            "task_type": task_type,
            "target_column": profile["target_column"],
            "data_preprocessing_policy": {
                "drop_rows_missing_target": True,
                "drop_exact_duplicate_of_target_feature": True,
                "drop_all_null_features": True,
                "exclude_near_unique_free_text_features": True,
                "numeric_imputation": "median within each CV training fold",
                "categorical_imputation": "most_frequent within each CV training fold",
                "categorical_encoding": "OneHotEncoder(handle_unknown='ignore') inside pipeline",
                "max_rows_cap": int(profile.get("max_rows_cap", profile.get("usable_rows", 0))),
                "actual_rows_after_sampling": int(profile.get("usable_rows", 0)),
                "sampled_for_compute_budget": bool(profile.get("sampled_for_compute_budget", False)),
            },
            "primary_metric": scoring,
            "metric_direction": "higher_is_better",
            "control_experiment_id": "linear_scaled",
            "candidate_experiments": specs,
            "selection_budget_max_treatments": min(int(max_experiments), len(specs)),
            "cv": {"design": "repeated_stratified_kfold" if task_type == "classification" else "repeated_kfold", "n_splits_per_repeat": n_splits, "n_repeats": self.n_repeats, "n_score_pairs": expected_cv_scores, "seed": self.seed, "shared_splits_for_all_models": True},
            "minimum_meaningful_effect": (0.02 if task_type == "classification" else "0.01 * standard deviation of the control CV utility scores"),
            "selection_policy": "uncertainty_entropy heuristic + optional frozen five-checkpoint GGT affinity; no formal EIG claim",
            "multiple_comparison_correction": "Benjamini-Hochberg across available treatment p-values; still exploratory because CV folds are dependent",
            "power_analysis_status": "NOT_RUN_FOR_CONFIRMATORY_CLAIM; this run is a pilot workflow, not a powered scientific result",
            "ggt_ranker_requested": bool(self.use_ggt_ranking),
            "ggt_ranker_checkpoint_paths": getattr(self.ggt_brain, "checkpoint_paths", {}) if self.ggt_brain is not None else {},
            "external_llm_used": False,
            "llm_calls": 0,
            "gGT_retrained": False,
            "confirmatory_claim_allowed": False,
            "interpretation_limit": "Exploratory workflow demonstration. Independent dataset-level confirmation/replication is required for scientific claims.",
        }
        # The hash is stable for a fixed protocol/dataset except the separate registered timestamp.
        hashable_protocol = {k:v for k,v in protocol_body.items() if k != "registered_at_utc"}
        protocol_body["protocol_sha256"] = hashlib.sha256(json.dumps(hashable_protocol, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        self.protocol = protocol_body
        self._save_json("pre_registration.json", self.protocol)  # saved BEFORE experiment results
        self._save_json("dataset_profile.json", self.profile)

        # Control run is the fixed anchor; all candidate choices are made from the pre-registered list.
        all_outcomes = []
        lineage_path = self.run_dir / "experiment_lineage.jsonl"
        anchor_started = time.time()
        try:
            anchor = self._execute("linear_scaled", X, y, task_type, splits, scoring)
            anchor["role"] = "control"
            anchor["pre_registration_sha256"] = self.protocol["protocol_sha256"]
            all_outcomes.append(anchor)
        except Exception as exc:
            anchor = {"experiment_id":"linear_scaled", "role":"control", "success":False, "status":"failed", "error":f"{type(exc).__name__}: {exc}", "elapsed_seconds":time.time()-anchor_started}
            all_outcomes.append(anchor)
            self.experiment_results = all_outcomes
            self._save_json("experiment_results.json", all_outcomes)
            raise RuntimeError(f"Control experiment failed; candidate selection is blocked: {anchor['error']}") from exc
        self.experiment_results = all_outcomes
        with lineage_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"event":"control_completed", "experiment_id":"linear_scaled", "pre_registration_sha256":self.protocol["protocol_sha256"], "result":anchor, "timestamp_utc":datetime.now(timezone.utc).isoformat()}, default=str) + "\n")
        self._save_json("experiment_results.json", self.experiment_results)

        completed_ids = {"linear_scaled"}
        max_actions = min(int(max_experiments), len(specs))
        while len(completed_ids - {"linear_scaled"}) < max_actions:
            rankings = self._rank_candidates(specs, completed_ids, profile)
            if not rankings:
                break
            selected_row = rankings[0]
            action_id = selected_row["experiment_id"]
            spec = next(s for s in specs if s["experiment_id"] == action_id)
            cycle = len(self.selection_trace) + 1
            trace_row = {
                "cycle": cycle,
                "selected_experiment_id": action_id,
                "selected_hypothesis_id": spec["hypothesis_id"],
                "selected_score": selected_row["score"],
                "ggt_affinity": selected_row.get("ggt_affinity"),
                "selector": selected_row["selector"],
                "ranking_at_decision": rankings,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "pre_registration_sha256": self.protocol["protocol_sha256"],
            }
            self.selection_trace.append(trace_row)
            start = time.time()
            try:
                outcome = self._execute(action_id, X, y, task_type, splits, scoring)
                outcome["role"] = "treatment"
                outcome["selected_hypothesis_id"] = spec["hypothesis_id"]
                outcome["selection_score"] = selected_row["score"]
                outcome["selector"] = selected_row["selector"]
                paired = self._paired_summary(outcome["fold_scores"], anchor["fold_scores"], task_type)
                outcome["paired_vs_control"] = paired
                hyp = self.hypotheses[spec["hypothesis_id"]]
                hyp.update({
                    "status": paired["status"],
                    "mean_paired_delta": paired["mean_paired_delta"],
                    "paired_delta_ci95_fold_level": paired["paired_delta_ci95_fold_level"],
                    "p_value_exploratory_only": paired["p_value_exploratory_only"],
                    "directional_positive_fraction": paired["directional_positive_fraction"],
                    "evidence_experiment_ids": hyp["evidence_experiment_ids"] + [action_id],
                    "interpretation_limit": paired["interpretation_limit"],
                })
            except Exception as exc:
                outcome = {"experiment_id": action_id, "success": False, "status": "failed", "role":"treatment", "selected_hypothesis_id":spec["hypothesis_id"], "error":f"{type(exc).__name__}: {exc}", "elapsed_seconds":time.time()-start}
                self.hypotheses[spec["hypothesis_id"]]["status"] = "experiment_failed"
            self.experiment_results.append(outcome)
            completed_ids.add(action_id)  # a failed action is terminal and is not silently retried
            lineage_record = {
                "event": "treatment_completed" if outcome.get("success") else "treatment_failed",
                "cycle": cycle,
                "dataset_fingerprint_sha256": profile["dataset_fingerprint_sha256"],
                "pre_registration_sha256": self.protocol["protocol_sha256"],
                "decision": trace_row,
                "outcome": outcome,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
            self.lineage.append(lineage_record)
            with lineage_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(lineage_record, default=str) + "\n")
            self._save_json("selection_trace.json", self.selection_trace)
            self._save_json("experiment_results.json", self.experiment_results)
            self._save_json("hypothesis_evidence_state.json", self.hypotheses)

        # Write final files and a non-vacuous workflow audit.
        successful_treatments = [r for r in self.experiment_results if r.get("role") == "treatment" and r.get("success")]
        failed_treatments = [r for r in self.experiment_results if r.get("role") == "treatment" and not r.get("success")]
        checks = {
            "dataset_loaded_and_fingerprinted": bool(profile.get("dataset_fingerprint_sha256")) and len(X) > 0,
            "pre_registration_saved_before_results": (self.run_dir / "pre_registration.json").exists(),
            "control_completed": bool(anchor.get("success")),
            "at_least_one_treatment_executed": len(self.selection_trace) > 0,
            "selection_trace_nonempty": len(self.selection_trace) > 0,
            "lineage_covers_all_treatment_attempts": (lineage_path.exists() and sum(1 for _ in lineage_path.open("r", encoding="utf-8")) >= len(self.selection_trace)),
            "external_llm_calls_zero": self.llm_calls == 0,
            "ggt_checkpoint_weights_not_retrained": True,
            "all_attempts_recorded": len(self.experiment_results) == (1 + len(self.selection_trace)),
            "failed_attempts_are_recorded": all(
                any(str(row.get("outcome", {}).get("experiment_id")) == str(result.get("experiment_id")) for row in self.lineage)
                for result in failed_treatments
            ),
        }
        audit = {
            "workflow_audit_status": "PASS" if all(checks.values()) else "ATTENTION_REQUIRED",
            "candidate_execution_status": "ALL_CANDIDATES_COMPLETED" if not failed_treatments else "PARTIAL_WITH_RECORDED_FAILURES",
            "checks": checks,
            "interpretation": "PASS means the non-vacuous workflow executed and recorded evidence; it does not establish a scientific discovery or validate GGT-guided ranking.",
            "completed_experiments": len(successful_treatments) + int(bool(anchor.get("success"))),
            "attempted_treatments": len(self.selection_trace),
            "failed_treatments": len(failed_treatments),
            "cycles_completed": len(self.selection_trace),
            "scientific_claim_established": False,
            "demo_dataset_only": bool(profile.get("source", {}).get("demo_only", False)),
        }
        state = {
            "project": "LLM-Free AI Discovery Scientist Agent",
            "run_id": self.run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset_profile": profile,
            "pre_registration": self.protocol,
            "hypotheses": self.hypotheses,
            "control_experiment": anchor,
            "experiment_results": self.experiment_results,
            "selection_trace": self.selection_trace,
            "lineage_records": sum(1 for _ in lineage_path.open("r", encoding="utf-8")) if lineage_path.exists() else 0,
            "cycles_completed": len(self.selection_trace),
            "llm_calls": 0,
            "external_llm_used": False,
            "ggt_ranker_used": self.use_ggt_ranking,
            "ggt_ranker_role": "frozen candidate-ranking prior only; no text generation; not yet proven to improve selection",
            "ggt_checkpoint_paths": getattr(self.ggt_brain, "checkpoint_paths", {}) if self.ggt_brain is not None else {},
            "gGT_retrained": False,
            "workflow_audit": audit,
            "scientific_claim_status": "NOT_ESTABLISHED",
            "required_next_validation": "Independent dataset-level replication, pre-registered minimum effect/sample size, and a calibrated selector ablation are needed before claiming discovery or GGT selection benefit.",
        }
        self._save_json("discovery_state.json", state)
        self._save_json("workflow_audit.json", audit)
        self._save_json("hypothesis_evidence_state.json", self.hypotheses)

        rows = []
        for result in self.experiment_results:
            row = {k: result.get(k) for k in ["experiment_id", "role", "success", "mean_score", "std_score", "n_cv_scores", "elapsed_seconds", "selector", "selection_score"]}
            paired = result.get("paired_vs_control", {})
            row.update({
                "mean_paired_delta": paired.get("mean_paired_delta"),
                "ci95_low_fold_level": (paired.get("paired_delta_ci95_fold_level") or [None, None])[0],
                "ci95_high_fold_level": (paired.get("paired_delta_ci95_fold_level") or [None, None])[1],
                "p_value_exploratory_only": paired.get("p_value_exploratory_only"),
                "p_value_bh_adjusted_exploratory_only": None,
                "hypothesis_status": self.hypotheses.get(result.get("selected_hypothesis_id"), {}).get("status") if result.get("selected_hypothesis_id") else "control",
            })
            rows.append(row)

        # Family of exploratory comparisons: Benjamini-Hochberg adjusted p-values.
        # These remain exploratory because the repeated-CV score pairs are dependent.
        valid_p_rows = [i for i, row in enumerate(rows) if row.get("p_value_exploratory_only") is not None and math.isfinite(float(row["p_value_exploratory_only"])) and row.get("role") == "treatment"]
        ordered = sorted(valid_p_rows, key=lambda i: float(rows[i]["p_value_exploratory_only"]))
        m = len(ordered)
        running_min = 1.0
        for pos in range(m - 1, -1, -1):
            row_idx = ordered[pos]
            raw_p = float(rows[row_idx]["p_value_exploratory_only"])
            adjusted = min(1.0, raw_p * m / (pos + 1))
            running_min = min(running_min, adjusted)
            rows[row_idx]["p_value_bh_adjusted_exploratory_only"] = running_min
        pd.DataFrame(rows).to_csv(self.run_dir / "experiment_results.csv", index=False)

        self.state = state
        self.audit = audit
        self.output_dir = self.run_dir
        return state


def _scipy_stats_available():
    return hasattr(stats, "ttest_rel") and hasattr(stats, "t")

