# No-repeat training cache (patches TrainingRunner)
# (extracted from notebook cell 47; logic unchanged)
import json
from typing import List
from .training_runner import TrainingRunner, TrainingResult

# ============================================================
# EXPERIMENT CACHE + NO-REPEAT TRAINING GUARANTEE
# ============================================================
# This cell monkey-patches TrainingRunner only after its class exists.
# A completed real run is identified by:
#   training_log.csv + checkpoint.pt + provenance.json
# and by a valid training log schema. Existing artifacts are reused.

from dataclasses import asdict
from pathlib import Path
import time


def _run_bundle_complete(output_dir: Path) -> bool:
    log_path = output_dir / "training_log.csv"
    ckpt_path = output_dir / "checkpoint.pt"
    provenance_path = output_dir / "provenance.json"

    if not (log_path.exists() and ckpt_path.exists() and provenance_path.exists()):
        return False

    try:
        payload = json.loads(provenance_path.read_text(encoding="utf-8"))
        if payload.get("real_training") is not True:
            return False
        if payload.get("synthetic_metrics") is True:
            return False
        return bool(self_validate_log(log_path))
    except Exception:
        return False


def self_validate_log(log_path: Path) -> bool:
    try:
        import pandas as pd
        df = pd.read_csv(log_path)
        required = {"Step", "ValCELoss", "ValPPL"}
        if not required.issubset(df.columns) or df.empty:
            return False
        return True
    except Exception:
        return False


# Save original methods exactly once so re-running this cell remains safe.
if not hasattr(TrainingRunner, "_ggt_original_run_seed"):
    TrainingRunner._ggt_original_run_seed = TrainingRunner.run_seed

if not hasattr(TrainingRunner, "_ggt_original_run_experiment"):
    TrainingRunner._ggt_original_run_experiment = TrainingRunner.run_experiment


def _cached_run_seed(
    self,
    experiment_id: str,
    config_name: str,
    seed: int,
    train_steps: int,
):
    output_dir = (
        self.root_dir
        / config_name
        / f"seed_{seed}"
    )

    if _run_bundle_complete(output_dir):
        checkpoint_path = output_dir / "checkpoint.pt"
        log_path = output_dir / "training_log.csv"
        print(
            f"[CACHE HIT] {experiment_id} | {config_name} | seed={seed} | "
            "existing real training reused; NO TRAINING"
        )
        TrainingResultClass = globals().get("TrainingResult")
        if TrainingResultClass is None:
            raise RuntimeError("TrainingResult is not loaded.")
        return TrainingResultClass(
            experiment_id=experiment_id,
            config_name=config_name,
            seed=seed,
            train_steps=train_steps,
            output_dir=str(output_dir),
            log_path=str(log_path),
            success=True,
            return_code=0,
            stdout="[CACHE HIT] existing real training reused",
            error="",
            elapsed_seconds=0.0,
            checkpoint_path=str(checkpoint_path),
        )

    return TrainingRunner._ggt_original_run_seed(
        self,
        experiment_id=experiment_id,
        config_name=config_name,
        seed=seed,
        train_steps=train_steps,
    )


def _cached_run_experiment(
    self,
    experiment_id: str,
    config_name: str,
    seeds: List[int],
    train_steps: int,
):
    if not seeds:
        raise ValueError("At least one seed is required.")

    unique_seeds = list(dict.fromkeys(seeds))
    if len(unique_seeds) != len(seeds):
        raise ValueError("Duplicate seeds are not allowed.")

    results = []
    for seed in unique_seeds:
        output_dir = (
            self.root_dir
            / config_name
            / f"seed_{seed}"
        )

        if _run_bundle_complete(output_dir):
            print(
                f"[CACHE] {experiment_id} | {config_name} | seed={seed} "
                "-> complete real bundle found"
            )
        else:
            print(
                f"[TRAIN] {experiment_id} | {config_name} | seed={seed} | steps={train_steps}"
            )

        result = self.run_seed(
            experiment_id=experiment_id,
            config_name=config_name,
            seed=seed,
            train_steps=train_steps,
        )
        results.append(result)

        if result.success:
            if "CACHE HIT" not in result.stdout:
                print(f"[SUCCESS] seed={seed} | log={result.log_path}")
        else:
            print(f"[FAILED] seed={seed} | error={result.error}")

    return results


TrainingRunner.run_seed = _cached_run_seed
TrainingRunner.run_experiment = _cached_run_experiment

