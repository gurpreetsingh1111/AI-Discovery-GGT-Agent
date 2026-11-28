# Bayesian experiment selector
# (extracted from notebook cell 21; logic unchanged)
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import math
import random


@dataclass
class ExperimentCandidate:
    experiment_id: str
    config_name: str
    hypothesis_id: Optional[str] = None
    reason: str = ""
    priority: float = 0.0
    estimated_cost: float = 1.0
    estimated_duration: float = 1.0
    seeds: List[int] = field(
        default_factory=lambda: [42]
    )
    train_steps: int = 0
    requires_training: bool = False
    frozen_inference: bool = True

    def validate(self) -> None:
        if not self.experiment_id.strip():
            raise ValueError(
                "experiment_id cannot be empty."
            )

        if not self.config_name.strip():
            raise ValueError(
                "config_name cannot be empty."
            )

        if self.hypothesis_id is not None:
            if not self.hypothesis_id.strip():
                raise ValueError(
                    "hypothesis_id cannot be empty."
                )

        if not self.seeds:
            raise ValueError(
                "At least one seed is required."
            )

        if any(
            not isinstance(seed, int)
            for seed in self.seeds
        ):
            raise ValueError(
                "All seeds must be integers."
            )

        if self.estimated_cost < 0:
            raise ValueError(
                "estimated_cost cannot be negative."
            )

        if self.estimated_duration < 0:
            raise ValueError(
                "estimated_duration cannot be negative."
            )

        if self.train_steps < 0:
            raise ValueError(
                "train_steps cannot be negative."
            )

        if self.requires_training:
            self.frozen_inference = False

    @property
    def seed_count(self) -> int:
        return len(self.seeds)

    def as_dict(self) -> Dict[str, Any]:
        self.validate()

        return {
            "experiment_id": self.experiment_id,
            "config_name": self.config_name,
            "hypothesis_id": self.hypothesis_id,
            "reason": self.reason,
            "priority": self.priority,
            "estimated_cost": self.estimated_cost,
            "estimated_duration": self.estimated_duration,
            "seeds": list(self.seeds),
            "train_steps": self.train_steps,
            "requires_training": self.requires_training,
            "frozen_inference": self.frozen_inference,
        }


@dataclass
class SelectorDecision:
    experiment_id: Optional[str]
    reason: str
    score: float
    remaining_budget: float
    candidates_considered: int
    training_required: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "reason": self.reason,
            "score": self.score,
            "remaining_budget": self.remaining_budget,
            "candidates_considered": self.candidates_considered,
            "training_required": self.training_required,
        }


class BayesianExperimentSelector:

    def __init__(
        self,
        budget: float = 100.0,
        seed: int = 42,
        frozen_gGT: bool = True,
        max_experiments: Optional[int] = None,
    ):
        self.initial_budget = float(budget)
        self.remaining_budget = float(budget)
        self.seed = seed
        self.frozen_gGT = frozen_gGT
        self.max_experiments = max_experiments

        self.history: List[Dict[str, Any]] = []

        self.random = random.Random(seed)

    def reset(self) -> None:
        self.remaining_budget = self.initial_budget
        self.history.clear()

    def register_result(
        self,
        experiment_id: str,
        metric: Optional[float] = None,
        p_value: Optional[float] = None,
        effect_size: Optional[float] = None,
        cost: float = 0.0,
        success: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:

        if cost < 0:
            raise ValueError(
                "cost cannot be negative."
            )

        self.remaining_budget = max(
            0.0,
            self.remaining_budget - cost,
        )

        record = {
            "experiment_id": experiment_id,
            "metric": metric,
            "p_value": p_value,
            "effect_size": effect_size,
            "cost": cost,
            "success": success,
            "metadata": metadata or {},
        }

        self.history.append(record)

    def _already_run(
        self,
        experiment_id: str,
    ) -> bool:

        return any(
            item["experiment_id"]
            == experiment_id
            for item in self.history
        )

    def _history_for(
        self,
        experiment_id: str,
    ) -> List[Dict[str, Any]]:

        return [
            item
            for item in self.history
            if item["experiment_id"]
            == experiment_id
        ]

    def _uncertainty_score(
        self,
        candidate: ExperimentCandidate,
    ) -> float:

        observations = self._history_for(
            candidate.experiment_id
        )

        if not observations:
            return 1.0

        successful = [
            x
            for x in observations
            if x["success"]
        ]

        if not successful:
            return 1.0

        p_values = [
            x["p_value"]
            for x in successful
            if x["p_value"] is not None
        ]

        effects = [
            abs(x["effect_size"])
            for x in successful
            if x["effect_size"] is not None
        ]

        uncertainty = 1.0

        if p_values:
            uncertainty *= min(
                1.0,
                sum(p_values) / len(p_values)
                + 0.1,
            )

        if effects:
            mean_effect = (
                sum(effects)
                / len(effects)
            )

            uncertainty *= 1.0 / (
                1.0 + mean_effect
            )

        return max(
            0.05,
            uncertainty,
        )

    def _novelty_score(
        self,
        candidate: ExperimentCandidate,
    ) -> float:

        if not self._already_run(
            candidate.experiment_id
        ):
            return 1.0

        observations = self._history_for(
            candidate.experiment_id
        )

        return 1.0 / (
            1.0 + len(observations)
        )

    def _hypothesis_score(
        self,
        candidate: ExperimentCandidate,
    ) -> float:

        if candidate.hypothesis_id is None:
            return 0.5

        matching = [
            x
            for x in self.history
            if x.get("metadata", {}).get(
                "hypothesis_id"
            )
            == candidate.hypothesis_id
        ]

        if not matching:
            return 1.0

        p_values = [
            x["p_value"]
            for x in matching
            if x["p_value"] is not None
        ]

        if not p_values:
            return 0.75

        mean_p = (
            sum(p_values)
            / len(p_values)
        )

        return max(
            0.1,
            1.0 - mean_p,
        )

    def score_candidate(
        self,
        candidate: ExperimentCandidate,
    ) -> float:

        candidate.validate()

        if candidate.estimated_cost <= 0:
            cost_efficiency = 1.0
        else:
            cost_efficiency = (
                1.0
                / candidate.estimated_cost
            )

        uncertainty = (
            self._uncertainty_score(
                candidate
            )
        )

        novelty = (
            self._novelty_score(
                candidate
            )
        )

        hypothesis_score = (
            self._hypothesis_score(
                candidate
            )
        )

        priority = max(
            0.0,
            candidate.priority,
        )

        duration_factor = 1.0 / (
            1.0
            + max(
                0.0,
                candidate.estimated_duration,
            )
            / 100.0
        )

        score = (
            0.25 * priority
            + 0.25 * uncertainty
            + 0.20 * novelty
            + 0.20 * hypothesis_score
            + 0.10 * duration_factor
        )

        score *= (
            1.0
            + min(
                cost_efficiency,
                1.0,
            )
        ) / 2.0

        if (
            self.frozen_gGT
            and candidate.requires_training
        ):
            score *= 0.01

        return float(score)

    def filter_candidates(
        self,
        candidates: List[
            ExperimentCandidate
        ],
    ) -> List[
        ExperimentCandidate
    ]:

        valid = []

        for candidate in candidates:

            candidate.validate()

            if self._already_run(
                candidate.experiment_id
            ):
                continue

            if (
                candidate.estimated_cost
                > self.remaining_budget
            ):
                continue

            if (
                self.frozen_gGT
                and candidate.requires_training
            ):
                continue

            valid.append(candidate)

        return valid

    def select_next(
        self,
        candidates: List[
            ExperimentCandidate
        ],
    ) -> SelectorDecision:

        if (
            self.max_experiments is not None
            and len(self.history)
            >= self.max_experiments
        ):
            return SelectorDecision(
                experiment_id=None,
                reason=(
                    "Maximum experiment "
                    "limit reached."
                ),
                score=0.0,
                remaining_budget=(
                    self.remaining_budget
                ),
                candidates_considered=0,
            )

        filtered = self.filter_candidates(
            candidates
        )

        if not filtered:

            return SelectorDecision(
                experiment_id=None,
                reason=(
                    "No executable experiment "
                    "fits the current budget "
                    "and frozen-model constraints."
                ),
                score=0.0,
                remaining_budget=(
                    self.remaining_budget
                ),
                candidates_considered=0,
            )

        scored = []

        for candidate in filtered:

            score = self.score_candidate(
                candidate
            )

            scored.append(
                (
                    score,
                    candidate
                )
            )

        scored.sort(
            key=lambda item: item[0],
            reverse=True,
        )

        best_score, best_candidate = (
            scored[0]
        )

        best_candidate.priority = (
            best_score
        )

        reason = (
            "Selected by uncertainty, "
            "novelty, hypothesis relevance, "
            "priority, and execution cost."
        )

        if self.frozen_gGT:
            reason += (
                " GGT remains frozen; "
                "no GGT retraining is required."
            )

        return SelectorDecision(
            experiment_id=(
                best_candidate.experiment_id
            ),
            reason=reason,
            score=best_score,
            remaining_budget=(
                self.remaining_budget
            ),
            candidates_considered=len(
                filtered
            ),
            training_required=(
                best_candidate.requires_training
            ),
        )

    def generate_candidates(
        self,
        hypotheses: Optional[List[Any]] = None,
        seeds: Optional[List[int]] = None,
        default_cost: float = 1.0,
        default_duration: float = 1.0,
    ) -> List[ExperimentCandidate]:

        seeds = seeds or [self.seed]

        candidates = []

        if hypotheses is None:

            configs = [
                "baseline",
                "full_ggt",
                "no_gate",
                "no_geodesic",
                "no_ym",
                "no_curvature",
                "no_gate_no_ym",
                "no_gate_no_curvature",
                "no_ym_no_curvature",
                "no_gate_no_geodesic",
            ]

            for config_name in configs:

                requires_training = (
                    config_name
                    not in {
                        "full_ggt",
                        "baseline",
                    }
                )

                candidates.append(
                    ExperimentCandidate(
                        experiment_id=(
                            f"exp_{config_name}"
                        ),
                        config_name=config_name,
                        reason=(
                            "Automatic experiment "
                            "candidate."
                        ),
                        estimated_cost=(
                            default_cost
                        ),
                        estimated_duration=(
                            default_duration
                        ),
                        seeds=list(seeds),
                        train_steps=0,
                        requires_training=(
                            requires_training
                        ),
                        frozen_inference=(
                            not requires_training
                        ),
                    )
                )

            return candidates

        for hypothesis in hypotheses:

            config_a = getattr(
                hypothesis,
                "config_a",
                "baseline",
            )

            config_b = getattr(
                hypothesis,
                "config_b",
                "baseline",
            )

            hypothesis_id = getattr(
                hypothesis,
                "hypothesis_id",
                None,
            )

            for config_name in {
                config_a,
                config_b,
            }:

                experiment_id = (
                    f"{hypothesis_id}_{config_name}"
                )

                candidates.append(
                    ExperimentCandidate(
                        experiment_id=experiment_id,
                        config_name=config_name,
                        hypothesis_id=hypothesis_id,
                        reason=getattr(
                            hypothesis,
                            "description",
                            "",
                        ),
                        estimated_cost=(
                            default_cost
                        ),
                        estimated_duration=(
                            default_duration
                        ),
                        seeds=list(seeds),
                        train_steps=0,
                        requires_training=False,
                        frozen_inference=True,
                    )
                )

        return candidates

    def budget_summary(self) -> Dict[str, Any]:

        spent = (
            self.initial_budget
            - self.remaining_budget
        )

        return {
            "initial_budget": (
                self.initial_budget
            ),
            "remaining_budget": (
                self.remaining_budget
            ),
            "spent_budget": spent,
            "experiments_completed": len(
                self.history
            ),
            "frozen_gGT": self.frozen_gGT,
        }

    def history_dataframe(self):
        import pandas as pd

        if not self.history:
            return pd.DataFrame(
                columns=[
                    "experiment_id",
                    "metric",
                    "p_value",
                    "effect_size",
                    "cost",
                    "success",
                ]
            )

        return pd.DataFrame(
            self.history
        )

    def export_history(
        self,
        path: str,
    ) -> None:

        import json

        payload = {
            "selector": self.budget_summary(),
            "history": self.history,
        }

        with open(
            path,
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                payload,
                f,
                indent=2,
            )


def default_selector(
    budget: float = 100.0,
    seed: int = 42,
) -> BayesianExperimentSelector:

    return BayesianExperimentSelector(
        budget=budget,
        seed=seed,
        frozen_gGT=True,
    )
