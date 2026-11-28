# GGT checkpoint config schema + production/research mode separation
# (extracted from notebook cell 8; logic unchanged)
from dataclasses import dataclass
from typing import Dict, Any, List, Optional

GGT_CHECKPOINT_CONFIG = {
    "vocab_size": 4000,
    "d_model": 128,
    "n_layers": 3,
    "n_heads": 4,
    "d_ff": 512,
    "max_seq_len": 128,
    "yang_mills_coeff": 1e-3,
    "curvature_reg_coeff": 1e-4,
    "use_gate": True,
    "use_geodesic": True,
    "dropout": 0.0,
    "gauge_group_dim": 8,
    "mix_init_bias": 0.0,
    "flow_dt": 0.05,
    "metric_eps": 0.001,
    "d_head": 32,
}

PRODUCTION_MODE = {
    "train": False,
    "load_checkpoint": True,
    "frozen_model": True,
    "allow_parameter_updates": False,
}

RESEARCH_MODE = {
    "train": True,
    "load_checkpoint": False,
    "frozen_model": False,
    "allow_parameter_updates": True,
}

GGT_PRIOR_RESEARCH_QUESTION = (
    "Can a Gauge-Geometric Transformer enable more information-efficient "
    "autonomous scientific experimentation under a fixed compute budget?"
)  # historical GGT research question; not the new agent-project objective

ALLOWED_CONFIG_FIELDS = {
    "vocab_size": int, "d_model": int, "n_layers": int, "n_heads": int,
    "d_ff": int, "max_seq_len": int, "yang_mills_coeff": (int, float),
    "curvature_reg_coeff": (int, float), "use_gate": bool, "use_geodesic": bool,
    "dropout": (int, float), "gauge_group_dim": int, "mix_init_bias": (int, float),
    "flow_dt": (int, float), "metric_eps": (int, float), "d_head": int,
}

class InvalidConfigError(ValueError):
    pass

def validate_checkpoint_config(config: Dict[str, Any]) -> None:
    if not isinstance(config, dict):
        raise InvalidConfigError("Checkpoint configuration must be a dictionary.")
    for key, value in config.items():
        if key not in ALLOWED_CONFIG_FIELDS:
            raise InvalidConfigError(f"Unsupported configuration field: {key}")
        if not isinstance(value, ALLOWED_CONFIG_FIELDS[key]):
            raise InvalidConfigError(f"Invalid type for {key}: {type(value).__name__}")
    if config["vocab_size"] <= 0 or config["d_model"] <= 0 or config["n_layers"] <= 0:
        raise InvalidConfigError("vocab_size, d_model, and n_layers must be positive.")
    if config["n_heads"] <= 0 or config["d_model"] % config["n_heads"] != 0:
        raise InvalidConfigError("d_model must be divisible by n_heads.")
    if config["max_seq_len"] <= 0:
        raise InvalidConfigError("max_seq_len must be positive.")
    if config["yang_mills_coeff"] < 0 or config["curvature_reg_coeff"] < 0:
        raise InvalidConfigError("Regularization coefficients cannot be negative.")

def get_ggt_config() -> Dict[str, Any]:
    validate_checkpoint_config(GGT_CHECKPOINT_CONFIG)
    return dict(GGT_CHECKPOINT_CONFIG)

@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    mode: str
    seeds: List[int]
    train_steps: int = 0
    hypothesis_id: Optional[str] = None
    reason: str = ""

    def validate(self) -> None:
        if not self.experiment_id.strip():
            raise InvalidConfigError("experiment_id cannot be empty.")
        if self.mode not in {"production_inference", "research_training"}:
            raise InvalidConfigError("Unknown experiment mode.")
        if not self.seeds or any(not isinstance(s, int) or s < 0 for s in self.seeds):
            raise InvalidConfigError("seeds must be a non-empty list of non-negative integers.")
        if self.train_steps < 0:
            raise InvalidConfigError("train_steps cannot be negative.")
        if self.mode == "production_inference" and self.train_steps != 0:
            raise InvalidConfigError("Production inference experiments cannot train the model.")

