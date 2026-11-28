# Persistent experiment registry
# (extracted from notebook cell 27; logic unchanged)
from .hypothesis_engine import default_hypotheses

import json
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class ExperimentRecord:
    experiment_id: str
    config_name: str
    hypothesis_id: Optional[str]
    seeds: List[int]
    train_steps: int
    status: str
    reason: str
    created_at: float
    updated_at: float
    results: List[Dict[str, Any]]


class ExperimentManager:

    VALID_STATUSES = {
        "planned",
        "running",
        "completed",
        "failed",
        "cancelled",
    }

    def __init__(
        self,
        output_dir: str,
        baseline_selector: Optional[Any] = None,
        hypotheses: Optional[List[Any]] = None,
    ):

        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.baseline_selector = baseline_selector

        if self.baseline_selector is None:

            selector_class = globals().get(
                "BaselineSelector"
            )

            if selector_class is not None:

                try:
                    self.baseline_selector = (
                        selector_class()
                    )
                except Exception:
                    self.baseline_selector = None

        if hypotheses is None:

            default_hypothesis_function = globals().get(
                "default_hypotheses"
            )

            if default_hypothesis_function is not None:

                try:
                    hypotheses = (
                        default_hypothesis_function()
                    )
                except Exception:
                    hypotheses = []

            else:
                hypotheses = []

        self.hypotheses = {}

        for hypothesis in hypotheses:

            hypothesis_id = getattr(
                hypothesis,
                "hypothesis_id",
                None,
            )

            if hypothesis_id is not None:

                self.hypotheses[
                    hypothesis_id
                ] = hypothesis

        self.records = {}

        self.registry_path = (
            self.output_dir
            / "experiment_registry.json"
        )

        self._load_registry()

    def _load_registry(self):

        if not self.registry_path.exists():
            return

        try:

            with self.registry_path.open(
                "r",
                encoding="utf-8",
            ) as f:

                payload = json.load(f)

        except Exception:

            self.records = {}
            return

        if not isinstance(
            payload,
            list,
        ):
            return

        for item in payload:

            if not isinstance(
                item,
                dict,
            ):
                continue

            try:

                record = ExperimentRecord(
                    experiment_id=str(
                        item.get(
                            "experiment_id",
                            "",
                        )
                    ),
                    config_name=str(
                        item.get(
                            "config_name",
                            "",
                        )
                    ),
                    hypothesis_id=item.get(
                        "hypothesis_id"
                    ),
                    seeds=[
                        int(seed)
                        for seed in item.get(
                            "seeds",
                            [],
                        )
                    ],
                    train_steps=int(
                        item.get(
                            "train_steps",
                            0,
                        )
                    ),
                    status=str(
                        item.get(
                            "status",
                            "planned",
                        )
                    ),
                    reason=str(
                        item.get(
                            "reason",
                            "",
                        )
                    ),
                    created_at=float(
                        item.get(
                            "created_at",
                            time.time(),
                        )
                    ),
                    updated_at=float(
                        item.get(
                            "updated_at",
                            time.time(),
                        )
                    ),
                    results=list(
                        item.get(
                            "results",
                            [],
                        )
                    ),
                )

                if not record.experiment_id:
                    continue

                if (
                    record.status
                    not in self.VALID_STATUSES
                ):
                    continue

                self.records[
                    record.experiment_id
                ] = record

            except Exception:
                continue

    def _save_registry(self):

        payload = [
            asdict(record)
            for record
            in self.records.values()
        ]

        temp_path = (
            self.registry_path
            .with_suffix(".tmp")
        )

        with temp_path.open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                payload,
                f,
                indent=2,
            )

        temp_path.replace(
            self.registry_path
        )

    def _validate_experiment_object(
        self,
        experiment,
    ):

        if experiment is None:

            raise ValueError(
                "Experiment cannot be None."
            )

        experiment_id = getattr(
            experiment,
            "experiment_id",
            None,
        )

        config_name = getattr(
            experiment,
            "config_name",
            None,
        )

        seeds = getattr(
            experiment,
            "seeds",
            None,
        )

        train_steps = getattr(
            experiment,
            "train_steps",
            None,
        )

        if not experiment_id:

            raise ValueError(
                "experiment_id cannot be empty."
            )

        if not config_name:

            raise ValueError(
                "config_name cannot be empty."
            )

        if not isinstance(
            seeds,
            list,
        ):

            raise ValueError(
                "seeds must be a list."
            )

        if not seeds:

            raise ValueError(
                "At least one seed is required."
            )

        if any(
            not isinstance(
                seed,
                int,
            )
            for seed in seeds
        ):

            raise ValueError(
                "All seeds must be integers."
            )

        if len(seeds) != len(set(seeds)):

            raise ValueError(
                "Duplicate seeds are not allowed."
            )

        if not isinstance(
            train_steps,
            int,
        ):

            raise ValueError(
                "train_steps must be an integer."
            )

        if train_steps <= 0:

            raise ValueError(
                "train_steps must be greater than zero."
            )

    def _validate_hypothesis(
        self,
        hypothesis_id,
    ):

        if hypothesis_id is None:
            return

        if (
            hypothesis_id
            not in self.hypotheses
        ):

            raise ValueError(
                f"Unknown hypothesis "
                f"'{hypothesis_id}'. "
                f"Available hypotheses: "
                f"{sorted(self.hypotheses.keys())}"
            )

    def create_experiment(
        self,
        experiment,
    ):

        self._validate_experiment_object(
            experiment
        )

        experiment_id = getattr(
            experiment,
            "experiment_id",
        )

        if (
            experiment_id
            in self.records
        ):

            raise ValueError(
                f"Experiment "
                f"'{experiment_id}' "
                f"already exists."
            )

        config_name = getattr(
            experiment,
            "config_name",
        )

        seeds = list(
            getattr(
                experiment,
                "seeds",
            )
        )

        train_steps = getattr(
            experiment,
            "train_steps",
        )

        hypothesis_id = getattr(
            experiment,
            "hypothesis_id",
            None,
        )

        reason = getattr(
            experiment,
            "reason",
            "",
        )

        self._validate_hypothesis(
            hypothesis_id
        )

        now = time.time()

        record = ExperimentRecord(
            experiment_id=experiment_id,
            config_name=config_name,
            hypothesis_id=hypothesis_id,
            seeds=seeds,
            train_steps=train_steps,
            status="planned",
            reason=reason,
            created_at=now,
            updated_at=now,
            results=[],
        )

        self.records[
            experiment_id
        ] = record

        self._save_registry()

        return record

    def create_from_config(
        self,
        experiment_id: str,
        config_name: str,
        seeds: List[int],
        train_steps: int,
        hypothesis_id: Optional[str] = None,
        reason: str = "",
    ):

        if not experiment_id.strip():

            raise ValueError(
                "experiment_id cannot be empty."
            )

        if not config_name.strip():

            raise ValueError(
                "config_name cannot be empty."
            )

        if not seeds:

            raise ValueError(
                "At least one seed is required."
            )

        if len(seeds) != len(
            set(seeds)
        ):

            raise ValueError(
                "Duplicate seeds are not allowed."
            )

        if train_steps <= 0:

            raise ValueError(
                "train_steps must be greater than zero."
            )

        self._validate_hypothesis(
            hypothesis_id
        )

        record = ExperimentRecord(
            experiment_id=experiment_id,
            config_name=config_name,
            hypothesis_id=hypothesis_id,
            seeds=list(seeds),
            train_steps=train_steps,
            status="planned",
            reason=reason,
            created_at=time.time(),
            updated_at=time.time(),
            results=[],
        )

        if (
            experiment_id
            in self.records
        ):

            raise ValueError(
                f"Experiment "
                f"'{experiment_id}' "
                f"already exists."
            )

        self.records[
            experiment_id
        ] = record

        self._save_registry()

        return record

    def get_experiment(
        self,
        experiment_id: str,
    ):

        if (
            experiment_id
            not in self.records
        ):

            raise KeyError(
                f"Experiment "
                f"'{experiment_id}' "
                f"not found."
            )

        return self.records[
            experiment_id
        ]

    def has_experiment(
        self,
        experiment_id: str,
    ):

        return (
            experiment_id
            in self.records
        )

    def list_experiments(
        self,
        status: Optional[str] = None,
    ):

        if (
            status is not None
            and status
            not in self.VALID_STATUSES
        ):

            raise ValueError(
                f"Invalid status "
                f"'{status}'."
            )

        records = list(
            self.records.values()
        )

        if status is not None:

            records = [
                record
                for record
                in records
                if record.status == status
            ]

        records.sort(
            key=lambda record: (
                record.created_at,
                record.experiment_id,
            )
        )

        return records

    def update_status(
        self,
        experiment_id: str,
        status: str,
    ):

        if (
            status
            not in self.VALID_STATUSES
        ):

            raise ValueError(
                f"Invalid status "
                f"'{status}'. "
                f"Valid statuses: "
                f"{sorted(self.VALID_STATUSES)}"
            )

        record = self.get_experiment(
            experiment_id
        )

        record.status = status
        record.updated_at = time.time()

        self._save_registry()

        return record

    def mark_running(
        self,
        experiment_id: str,
    ):

        return self.update_status(
            experiment_id,
            "running",
        )

    def mark_completed(
        self,
        experiment_id: str,
    ):

        return self.update_status(
            experiment_id,
            "completed",
        )

    def mark_failed(
        self,
        experiment_id: str,
        reason: str = "",
    ):

        record = self.get_experiment(
            experiment_id
        )

        record.status = "failed"

        if reason:

            record.reason = reason

        record.updated_at = time.time()

        self._save_registry()

        return record

    def cancel(
        self,
        experiment_id: str,
        reason: str = "",
    ):

        record = self.get_experiment(
            experiment_id
        )

        record.status = "cancelled"

        if reason:

            record.reason = reason

        record.updated_at = time.time()

        self._save_registry()

        return record

    def _normalize_result(
        self,
        result,
    ):

        if hasattr(
            result,
            "__dataclass_fields__",
        ):

            return asdict(
                result
            )

        if isinstance(
            result,
            dict,
        ):

            return dict(
                result
            )

        return {
            "value": str(
                result
            )
        }

    def attach_results(
        self,
        experiment_id: str,
        results: List[Any],
    ):

        record = self.get_experiment(
            experiment_id
        )

        normalized = [
            self._normalize_result(
                result
            )
            for result
            in results
        ]

        record.results = normalized
        record.updated_at = time.time()

        if not normalized:

            record.status = "failed"

        else:

            successful = all(
                item.get(
                    "success",
                    True,
                )
                for item
                in normalized
            )

            if successful:

                record.status = "completed"

            else:

                record.status = "failed"

        self._save_registry()

        return record

    def append_result(
        self,
        experiment_id: str,
        result,
    ):

        record = self.get_experiment(
            experiment_id
        )

        normalized = (
            self._normalize_result(
                result
            )
        )

        record.results.append(
            normalized
        )

        record.updated_at = time.time()

        success = normalized.get(
            "success",
            True,
        )

        if not success:

            record.status = "failed"

        elif all(
            item.get(
                "success",
                True,
            )
            for item
            in record.results
        ):

            record.status = "completed"

        self._save_registry()

        return record

    def get_hypothesis(
        self,
        hypothesis_id: str,
    ):

        self._validate_hypothesis(
            hypothesis_id
        )

        return self.hypotheses[
            hypothesis_id
        ]

    def list_hypotheses(
        self,
    ):

        return list(
            self.hypotheses.values()
        )

    def record_evidence(
        self,
        hypothesis_id: str,
        evidence,
    ):

        hypothesis = self.get_hypothesis(
            hypothesis_id
        )

        if not hasattr(
            hypothesis,
            "update",
        ):

            raise ValueError(
                "Hypothesis object does not "
                "provide an update() method."
            )

        if hasattr(
            evidence,
            "validate",
        ):

            evidence.validate()

        hypothesis.update(
            evidence
        )

        return hypothesis

    def select_next_experiment(
        self,
    ):

        candidates = [
            hypothesis
            for hypothesis
            in self.hypotheses.values()
            if getattr(
                hypothesis,
                "status",
                "untested",
            )
            in {
                "untested",
                "testing",
                "inconclusive",
            }
        ]

        if not candidates:
            return None

        if (
            self.baseline_selector
            is not None
        ):

            for method_name in (
                "select_next",
                "select",
                "choose",
            ):

                method = getattr(
                    self.baseline_selector,
                    method_name,
                    None,
                )

                if method is None:
                    continue

                try:

                    selected = method(
                        candidates
                    )

                    if selected is None:
                        continue

                    if isinstance(
                        selected,
                        dict,
                    ):

                        return selected

                    return self._hypothesis_to_dict(
                        selected
                    )

                except Exception:
                    continue

        candidates.sort(
            key=lambda hypothesis: (
                getattr(
                    hypothesis,
                    "n_observations",
                    lambda: 0,
                )(),
                getattr(
                    hypothesis,
                    "posterior_probability",
                    0.5,
                ),
            )
        )

        return self._hypothesis_to_dict(
            candidates[0]
        )

    def _hypothesis_to_dict(
        self,
        hypothesis,
    ):

        return {
            "hypothesis_id": getattr(
                hypothesis,
                "hypothesis_id",
                None,
            ),
            "config_a": getattr(
                hypothesis,
                "config_a",
                None,
            ),
            "config_b": getattr(
                hypothesis,
                "config_b",
                None,
            ),
            "metric": getattr(
                hypothesis,
                "metric",
                "val_ppl",
            ),
            "reason": getattr(
                hypothesis,
                "description",
                "",
            ),
        }

    def experiment_summary(
        self,
        experiment_id: str,
    ):

        return asdict(
            self.get_experiment(
                experiment_id
            )
        )

    def hypothesis_summary(
        self,
        hypothesis_id: str,
    ):

        hypothesis = self.get_hypothesis(
            hypothesis_id
        )

        evidence = getattr(
            hypothesis,
            "evidence",
            [],
        )

        return {
            "hypothesis_id": getattr(
                hypothesis,
                "hypothesis_id",
                hypothesis_id,
            ),
            "description": getattr(
                hypothesis,
                "description",
                "",
            ),
            "config_a": getattr(
                hypothesis,
                "config_a",
                "",
            ),
            "config_b": getattr(
                hypothesis,
                "config_b",
                "",
            ),
            "metric": getattr(
                hypothesis,
                "metric",
                "val_ppl",
            ),
            "status": getattr(
                hypothesis,
                "status",
                "untested",
            ),
            "posterior_probability": getattr(
                hypothesis,
                "posterior_probability",
                None,
            ),
            "posterior_variance": getattr(
                hypothesis,
                "posterior_variance",
                None,
            ),
            "uncertainty": getattr(
                hypothesis,
                "uncertainty",
                None,
            ),
            "entropy": getattr(
                hypothesis,
                "entropy",
                None,
            ),
            "experiments": (
                hypothesis.n_observations()
                if hasattr(
                    hypothesis,
                    "n_observations",
                )
                else len(evidence)
            ),
            "evidence": [
                asdict(item)
                if hasattr(
                    item,
                    "__dataclass_fields__",
                )
                else dict(item)
                if isinstance(
                    item,
                    dict,
                )
                else str(item)
                for item in evidence
            ],
        }

    def save_experiment(
        self,
        experiment_id: str,
    ):

        record = self.get_experiment(
            experiment_id
        )

        experiment_dir = (
            self.output_dir
            / experiment_id
        )

        experiment_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        path = (
            experiment_dir
            / "experiment.json"
        )

        with path.open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                asdict(record),
                f,
                indent=2,
            )

        return str(path)

    def save_all(
        self,
    ):

        self._save_registry()

        for experiment_id in (
            self.records
        ):

            self.save_experiment(
                experiment_id
            )

        return str(
            self.registry_path
        )

    def experiment_count(
        self,
    ):

        return len(
            self.records
        )

    def completed_count(
        self,
    ):

        return sum(
            record.status
            == "completed"
            for record
            in self.records.values()
        )

    def failed_count(
        self,
    ):

        return sum(
            record.status
            == "failed"
            for record
            in self.records.values()
        )

    def planned_count(
        self,
    ):

        return sum(
            record.status
            == "planned"
            for record
            in self.records.values()
        )

    def running_count(
        self,
    ):

        return sum(
            record.status
            == "running"
            for record
            in self.records.values()
        )


manager = ExperimentManager


