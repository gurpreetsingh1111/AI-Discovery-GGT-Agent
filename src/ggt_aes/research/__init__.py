"""Legacy GGT-ablation research engine (prior work, retained from the notebook).

Importing this package applies the same additive "patch" modules the notebook applied, in the same order:
  hypothesis_predictions -> Hypothesis, information_gain -> BayesianExperimentSelector,
  reproducibility -> ExperimentManager, statistical_upgrades -> StatisticalEvidenceEngine,
  training_cache -> TrainingRunner.
"""
from . import hypothesis_engine, bayesian_selector, hypothesis_predictions, information_gain  # noqa: F401
from . import experiment, experiment_manager, reproducibility  # noqa: F401
from . import statistical_evidence, statistical_upgrades, narrative_report  # noqa: F401
from . import autonomous_experiment_controller, experiment_catalog, training_runner, training_cache  # noqa: F401
from . import research_agent  # noqa: F401

from .hypothesis_engine import Hypothesis, default_hypotheses  # noqa: F401
from .research_agent import ResearchAgent  # noqa: F401
from .experiment_catalog import DEFAULT_EXPERIMENT_CATALOG  # noqa: F401
