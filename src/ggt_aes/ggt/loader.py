# Frozen GGT checkpoint loader
# (extracted from notebook cell 15; logic unchanged, paths now come from settings)
from __future__ import annotations

from pathlib import Path

import torch

from .model import GaugeGeometricTransformer, GGTConfig

_ALLOWED_CONFIG_FIELDS = {
    "vocab_size", "d_model", "n_heads", "n_layers", "d_ff", "max_seq_len", "gauge_group_dim",
    "dropout", "flow_dt", "yang_mills_coeff", "curvature_reg_coeff", "metric_eps",
    "mix_init_bias", "use_geodesic", "use_gate",
}


def _safe_checkpoint_load(path, map_location="cpu"):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def load_frozen_gGT_checkpoint_flexible(checkpoint_path, device="cuda"):
    """Load one checkpoint, freeze every parameter and return (model, config, payload)."""
    device_obj = torch.device(
        device if torch.cuda.is_available() and str(device).startswith("cuda") else "cpu"
    )
    payload = _safe_checkpoint_load(checkpoint_path, map_location=device_obj)
    if not isinstance(payload, dict):
        raise ValueError("Checkpoint must be a dictionary.")
    state_dict = payload.get("model_state_dict")
    config_dict = payload.get("config")
    if not isinstance(state_dict, dict):
        raise ValueError("Checkpoint does not contain model_state_dict.")
    if not isinstance(config_dict, dict):
        raise ValueError("Checkpoint does not contain a saved GGT config.")

    model_config_dict = {k: v for k, v in config_dict.items() if k in _ALLOWED_CONFIG_FIELDS}
    config = GGTConfig(**model_config_dict)
    model = GaugeGeometricTransformer(config).to(device=device_obj, dtype=torch.float32)
    model.load_state_dict(state_dict, strict=True)
    model.float()
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, config, payload


def load_five_frozen_gGT_checkpoints(checkpoint_files: dict, device="cuda", verbose=True):
    """Load every seed in ``checkpoint_files`` ({seed: path}). All-or-nothing."""
    loaded = {}
    for seed, path in checkpoint_files.items():
        model, config, payload = load_frozen_gGT_checkpoint_flexible(path, device=device)
        loaded[seed] = {"model": model, "config": config, "payload": payload, "path": str(path)}
        if verbose:
            print(
                f"[FROZEN] seed={seed} | vocab={config.vocab_size} | layers={config.n_layers} | "
                f"device={next(model.parameters()).device}"
            )
    if set(loaded) != set(checkpoint_files):
        raise RuntimeError("Not all frozen checkpoints were loaded.")
    return loaded
