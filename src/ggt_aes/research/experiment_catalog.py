# Experiment catalog
# (extracted from notebook cell 44; logic unchanged)
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Any
import json
from pathlib import Path


@dataclass(frozen=True)
class ExperimentDefinition:

    experiment_id: str
    config_name: str
    hypothesis_id: Optional[str]
    seeds: List[int]
    train_steps: int
    reason: str
    priority: int = 0
    enabled: bool = True

    def validate(self) -> None:

        if not isinstance(
            self.experiment_id,
            str
        ) or not self.experiment_id.strip():

            raise ValueError(
                "experiment_id cannot be empty."
            )

        if not isinstance(
            self.config_name,
            str
        ) or not self.config_name.strip():

            raise ValueError(
                "config_name cannot be empty."
            )

        if self.hypothesis_id is not None:

            if not isinstance(
                self.hypothesis_id,
                str
            ) or not self.hypothesis_id.strip():

                raise ValueError(
                    "hypothesis_id must be a non-empty string or None."
                )

        if not isinstance(
            self.seeds,
            list
        ):

            raise ValueError(
                "seeds must be a list."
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

        if any(
            seed < 0
            for seed in self.seeds
        ):

            raise ValueError(
                "Seeds must be non-negative."
            )

        if len(self.seeds) != len(
            set(self.seeds)
        ):

            raise ValueError(
                "Duplicate seeds are not allowed."
            )

        if not isinstance(
            self.train_steps,
            int
        ):

            raise ValueError(
                "train_steps must be an integer."
            )

        if self.train_steps <= 0:

            raise ValueError(
                "train_steps must be greater than zero."
            )

        if not isinstance(
            self.reason,
            str
        ):

            raise ValueError(
                "reason must be a string."
            )

        if not isinstance(
            self.priority,
            int
        ):

            raise ValueError(
                "priority must be an integer."
            )

        if not isinstance(
            self.enabled,
            bool
        ):

            raise ValueError(
                "enabled must be boolean."
            )

    def as_dict(
        self
    ) -> Dict[str, Any]:

        self.validate()

        return asdict(
            self
        )


class ExperimentCatalog:

    def __init__(
        self,
        experiments: Optional[
            List[ExperimentDefinition]
        ] = None,
    ):

        self.experiments = []

        if experiments is not None:

            for experiment in experiments:

                self.add(
                    experiment
                )

    def add(
        self,
        experiment: ExperimentDefinition,
    ) -> None:

        if not isinstance(
            experiment,
            ExperimentDefinition
        ):

            raise TypeError(
                "Expected ExperimentDefinition."
            )

        experiment.validate()

        if self.get(
            experiment.experiment_id
        ) is not None:

            raise ValueError(
                f"Duplicate experiment_id: "
                f"{experiment.experiment_id}"
            )

        self.experiments.append(
            experiment
        )

    def get(
        self,
        experiment_id: str,
    ) -> Optional[
        ExperimentDefinition
    ]:

        for experiment in self.experiments:

            if (
                experiment.experiment_id
                == experiment_id
            ):

                return experiment

        return None

    def remove(
        self,
        experiment_id: str,
    ) -> bool:

        experiment = self.get(
            experiment_id
        )

        if experiment is None:

            return False

        self.experiments.remove(
            experiment
        )

        return True

    def enable(
        self,
        experiment_id: str,
    ) -> None:

        experiment = self.get(
            experiment_id
        )

        if experiment is None:

            raise KeyError(
                f"Unknown experiment: "
                f"{experiment_id}"
            )

        index = self.experiments.index(
            experiment
        )

        self.experiments[index] = (
            ExperimentDefinition(
                experiment_id=(
                    experiment.experiment_id
                ),
                config_name=(
                    experiment.config_name
                ),
                hypothesis_id=(
                    experiment.hypothesis_id
                ),
                seeds=list(
                    experiment.seeds
                ),
                train_steps=(
                    experiment.train_steps
                ),
                reason=(
                    experiment.reason
                ),
                priority=(
                    experiment.priority
                ),
                enabled=True,
            )
        )

    def disable(
        self,
        experiment_id: str,
    ) -> None:

        experiment = self.get(
            experiment_id
        )

        if experiment is None:

            raise KeyError(
                f"Unknown experiment: "
                f"{experiment_id}"
            )

        index = self.experiments.index(
            experiment
        )

        self.experiments[index] = (
            ExperimentDefinition(
                experiment_id=(
                    experiment.experiment_id
                ),
                config_name=(
                    experiment.config_name
                ),
                hypothesis_id=(
                    experiment.hypothesis_id
                ),
                seeds=list(
                    experiment.seeds
                ),
                train_steps=(
                    experiment.train_steps
                ),
                reason=(
                    experiment.reason
                ),
                priority=(
                    experiment.priority
                ),
                enabled=False,
            )
        )

    def all(
        self,
    ) -> List[
        ExperimentDefinition
    ]:

        return list(
            self.experiments
        )

    def enabled(
        self,
    ) -> List[
        ExperimentDefinition
    ]:

        return [
            experiment
            for experiment in self.experiments
            if experiment.enabled
        ]

    def for_hypothesis(
        self,
        hypothesis_id: str,
    ) -> List[
        ExperimentDefinition
    ]:

        return [
            experiment
            for experiment in self.experiments
            if (
                experiment.hypothesis_id
                == hypothesis_id
            )
        ]

    def for_config(
        self,
        config_name: str,
    ) -> List[
        ExperimentDefinition
    ]:

        return [
            experiment
            for experiment in self.experiments
            if (
                experiment.config_name
                == config_name
            )
        ]

    def sorted_by_priority(
        self,
    ) -> List[
        ExperimentDefinition
    ]:

        return sorted(
            self.enabled(),
            key=lambda experiment: (
                -experiment.priority,
                experiment.experiment_id,
            ),
        )

    def validate(
        self,
    ) -> None:

        experiment_ids = set()

        for experiment in self.experiments:

            experiment.validate()

            if (
                experiment.experiment_id
                in experiment_ids
            ):

                raise ValueError(
                    f"Duplicate experiment_id: "
                    f"{experiment.experiment_id}"
                )

            experiment_ids.add(
                experiment.experiment_id
            )

    def as_dict(
        self,
    ) -> Dict[str, Any]:

        self.validate()

        return {
            "experiments": [
                experiment.as_dict()
                for experiment in self.experiments
            ]
        }

    def save(
        self,
        path: str,
    ) -> str:

        self.validate()

        output_path = Path(
            path
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with output_path.open(
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                self.as_dict(),
                f,
                indent=2
            )

        return str(
            output_path
        )

    @classmethod
    def load(
        cls,
        path: str,
    ) -> "ExperimentCatalog":

        input_path = Path(
            path
        )

        if not input_path.exists():

            raise FileNotFoundError(
                f"Experiment catalog not found: "
                f"{input_path}"
            )

        with input_path.open(
            "r",
            encoding="utf-8"
        ) as f:

            payload = json.load(
                f
            )

        experiments = []

        for item in payload.get(
            "experiments",
            []
        ):

            experiments.append(
                ExperimentDefinition(
                    experiment_id=item[
                        "experiment_id"
                    ],
                    config_name=item[
                        "config_name"
                    ],
                    hypothesis_id=item.get(
                        "hypothesis_id"
                    ),
                    seeds=list(
                        item["seeds"]
                    ),
                    train_steps=item[
                        "train_steps"
                    ],
                    reason=item.get(
                        "reason",
                        ""
                    ),
                    priority=item.get(
                        "priority",
                        0
                    ),
                    enabled=item.get(
                        "enabled",
                        True
                    ),
                )
            )

        return cls(
            experiments
        )


def build_default_experiment_catalog(
    seeds: Optional[
        List[int]
    ] = None,
    train_steps: int = 1300,
) -> ExperimentCatalog:

    if seeds is None:

        seeds = [
            42,
            123,
            456,
            789,
            2024
        ]

    experiments = [

        ExperimentDefinition(
            experiment_id=(
                "baseline_reference"
            ),
            config_name="baseline",
            hypothesis_id=None,
            seeds=list(
                seeds
            ),
            train_steps=train_steps,
            reason=(
                "Establish the reference "
                "performance of the base GGT configuration."
            ),
            priority=100,
        ),

        ExperimentDefinition(
            experiment_id=(
                "h1_yang_mills"
            ),
            config_name="no_ym",
            hypothesis_id=(
                "H1_yang_mills"
            ),
            seeds=list(
                seeds
            ),
            train_steps=train_steps,
            reason=(
                "Test whether Yang-Mills "
                "regularization contributes "
                "to validation performance."
            ),
            priority=90,
        ),

        ExperimentDefinition(
            experiment_id=(
                "h2_gate"
            ),
            config_name="no_gate",
            hypothesis_id=(
                "H2_gate"
            ),
            seeds=list(
                seeds
            ),
            train_steps=train_steps,
            reason=(
                "Test whether the learned "
                "gate contributes to performance."
            ),
            priority=80,
        ),

        ExperimentDefinition(
            experiment_id=(
                "h3_curvature"
            ),
            config_name="no_curvature",
            hypothesis_id=(
                "H3_curvature"
            ),
            seeds=list(
                seeds
            ),
            train_steps=train_steps,
            reason=(
                "Test whether curvature "
                "regularization contributes "
                "to validation performance."
            ),
            priority=70,
        ),

        ExperimentDefinition(
            experiment_id=(
                "h4_ym_curvature_interaction"
            ),
            config_name=(
                "no_ym_no_curvature"
            ),
            hypothesis_id=(
                "H4_ym_curvature_interaction"
            ),
            seeds=list(
                seeds
            ),
            train_steps=train_steps,
            reason=(
                "Test the combined removal "
                "of Yang-Mills and curvature "
                "components."
            ),
            priority=60,
        ),

        ExperimentDefinition(
            experiment_id=(
                "h5_geodesic"
            ),
            config_name="no_geodesic",
            hypothesis_id=(
                "H5_geodesic"
            ),
            seeds=list(
                seeds
            ),
            train_steps=train_steps,
            reason=(
                "Test whether geodesic "
                "attention contributes "
                "to validation performance."
            ),
            priority=50,
        ),

        ExperimentDefinition(
            experiment_id=(
                "gate_ym_ablation"
            ),
            config_name=(
                "no_gate_no_ym"
            ),
            hypothesis_id=None,
            seeds=list(
                seeds
            ),
            train_steps=train_steps,
            reason=(
                "Secondary interaction "
                "ablation between gate "
                "and Yang-Mills components."
            ),
            priority=30,
        ),

        ExperimentDefinition(
            experiment_id=(
                "gate_curvature_ablation"
            ),
            config_name=(
                "no_gate_no_curvature"
            ),
            hypothesis_id=None,
            seeds=list(
                seeds
            ),
            train_steps=train_steps,
            reason=(
                "Secondary interaction "
                "ablation between gate "
                "and curvature components."
            ),
            priority=20,
        ),

        ExperimentDefinition(
            experiment_id=(
                "gate_geodesic_ablation"
            ),
            config_name=(
                "no_gate_no_geodesic"
            ),
            hypothesis_id=None,
            seeds=list(
                seeds
            ),
            train_steps=train_steps,
            reason=(
                "Secondary interaction "
                "ablation between gate "
                "and geodesic components."
            ),
            priority=10,
        ),
    ]

    return ExperimentCatalog(
        experiments
    )


def validate_default_catalog(
    catalog: ExperimentCatalog,
) -> None:

    catalog.validate()

    required_configs = {
        "baseline",
        "no_ym",
        "no_gate",
        "no_curvature",
        "no_geodesic",
        "no_ym_no_curvature",
        "no_gate_no_ym",
        "no_gate_no_curvature",
        "no_gate_no_geodesic",
    }

    available_configs = {
        experiment.config_name
        for experiment in catalog.all()
    }

    missing = (
        required_configs
        - available_configs
    )

    if missing:

        raise ValueError(
            "Default catalog is missing "
            f"configurations: {sorted(missing)}"
        )


DEFAULT_EXPERIMENT_CATALOG = (
    build_default_experiment_catalog()
)

validate_default_catalog(
    DEFAULT_EXPERIMENT_CATALOG
)


