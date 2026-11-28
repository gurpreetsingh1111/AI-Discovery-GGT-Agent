"""REFERENCE ONLY - the Kaggle training cell that produced the five frozen GGT checkpoints.

Extracted verbatim from notebook cell 5 (it was commented out in the evaluation notebook because
"training is complete and disabled").  It is kept here so the work is reproducible and reviewable.

* It is NOT imported by the agent or the dashboard and is never run automatically.
* It expects the Kaggle layout (DATA_ROOT/tokenizer.json + Arrow shards, IPython display helpers).
  Adjust DATA_ROOT / PROJECT_ROOT below (or export GGT_TRAIN_DATA_ROOT / GGT_TRAIN_OUT_ROOT) before running.
* Outputs (checkpoint.pt, training_log.csv, provenance.json) go under OUT_ROOT - NOT into ./checkpoints,
  which is intentionally left empty in this repository.
* Needs: torch, datasets, tokenizers  (pip install -r requirements-ggt.txt)
"""
import os as _os
from ggt_aes.ggt.model import GGTConfig, GaugeGeometricTransformer  # noqa: F401  (used by the training code below)

# ============================================================
# GGT-AES — REAL TINYSTORIES TRAINING + FROZEN CHECKPOINT
# ============================================================
# IMPORTANT:
# - REAL TinyStories only.
# - No synthetic metrics / fallback corpus.
# - Curvature-enabled training is FP32 because the geometry path
#   uses torch.linalg.inv().
# - Complete seed bundles are cached and NEVER retrained unless
#   FORCE_RETRAIN=True.
# - Default is one checkpoint (seed 42). Add more seeds later by
#   changing SEEDS; each seed is trained only once.
# ============================================================

import os
import csv
import json
import math
import time
import random
import shutil
from pathlib import Path

import numpy as np
import torch
from datasets import load_from_disk
try:
    from IPython.display import FileLink, display
except ImportError:  # running as a plain script
    FileLink = str
    display = print

DATA_ROOT = Path(_os.environ.get("GGT_TRAIN_DATA_ROOT", "/kaggle/input/datasets/bunny11/braintotext"))
TOKENIZER_PATH = DATA_ROOT / "tokenizer.json"

PROJECT_ROOT = Path(_os.environ.get("GGT_TRAIN_OUT_ROOT", "./training_output"))
TINYSTORIES_ROOT = PROJECT_ROOT / "TinyStories"
CHECKPOINT_ROOT = TINYSTORIES_ROOT / "checkpoints"
EXPERIMENT_ROOT = TINYSTORIES_ROOT / "experiments"

CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)
EXPERIMENT_ROOT.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 476, 789, 2024]
TRAIN_STEPS = 10000
BATCH_SIZE = 32
SEQUENCE_LENGTH = 128
MAX_SEQ_LEN = 128

LEARNING_RATE = 6e-4
MIN_LR_RATIO = 0.1
WARMUP_STEPS = 300
WEIGHT_DECAY = 0.1
GRADIENT_CLIP = 1.0

CURV_EVERY = 25
TRAIN_CACHE_ROWS = 200000
VAL_CACHE_ROWS = 800
EVAL_BS = 50
SAVE_EVERY = 1000

FORCE_RETRAIN = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if device.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
else:
    print("WARNING: CUDA GPU is not available. Real training will be much slower on CPU.")

print("=" * 78)
print("GGT-AES REAL TinyStories TRAINING")
print("=" * 78)
print("DATA_ROOT       :", DATA_ROOT)
print("CHECKPOINT_ROOT :", CHECKPOINT_ROOT)
print("Seeds           :", SEEDS)
print("Train steps     :", TRAIN_STEPS)
print("Batch size      :", BATCH_SIZE)
print("Sequence length :", SEQUENCE_LENGTH)
print("Device          :", device)
print("Force retrain   :", FORCE_RETRAIN)

if not DATA_ROOT.exists():
    raise FileNotFoundError(f"Real TinyStories dataset not found:\n{DATA_ROOT}")

if not TOKENIZER_PATH.exists():
    raise FileNotFoundError(f"tokenizer.json not found:\n{TOKENIZER_PATH}")

dataset_dict = load_from_disk(str(DATA_ROOT))

if "train" not in dataset_dict:
    raise RuntimeError("TinyStories dataset has no 'train' split.")

if "test" in dataset_dict:
    val_split_name = "test"
elif "validation" in dataset_dict:
    val_split_name = "validation"
else:
    raise RuntimeError("TinyStories dataset has neither 'test' nor 'validation' split.")

train_ds = dataset_dict["train"]
val_ds = dataset_dict[val_split_name]

TOKEN_COLUMN_CANDIDATES = ["input_ids", "ids", "tokens", "token_ids"]
TOKEN_COLUMN = next((c for c in TOKEN_COLUMN_CANDIDATES if c in train_ds.column_names), None)

if TOKEN_COLUMN is None:
    raise RuntimeError(
        "No token column found. Available columns: "
        f"{train_ds.column_names}"
    )

with TOKENIZER_PATH.open("r", encoding="utf-8") as f:
    tokenizer_json = json.load(f)

VOCAB = tokenizer_json.get("model", {}).get("vocab", {})

if not VOCAB:
    raise RuntimeError("Could not read tokenizer vocabulary from tokenizer.json.")

VOCAB_SIZE = len(VOCAB)

print(
    f"[DATA] train rows={len(train_ds):,} | "
    f"{val_split_name} rows={len(val_ds):,} | "
    f"token column={TOKEN_COLUMN} | vocab={VOCAB_SIZE:,}"
)

def build_training_config(config_name: str, vocab_size: int):
    cfg = GGTConfig(
        vocab_size=vocab_size,
        d_model=128,
        n_heads=4,
        n_layers=3,
        d_ff=512,
        max_seq_len=MAX_SEQ_LEN,
        gauge_group_dim=8,
        dropout=0.0,
        flow_dt=0.05,
        yang_mills_coeff=1e-3,
        curvature_reg_coeff=1e-4,
        metric_eps=0.001,
        mix_init_bias=0.0,
        use_geodesic=True,
        use_gate=True,
    )

    if config_name in ("baseline", "full_ggt"):
        pass
    elif config_name == "no_ym":
        cfg.yang_mills_coeff = 0.0
    elif config_name == "no_gate":
        cfg.use_gate = False
    elif config_name == "no_curvature":
        cfg.curvature_reg_coeff = 0.0
    elif config_name == "no_geodesic":
        cfg.use_geodesic = False
    elif config_name == "no_ym_no_curvature":
        cfg.yang_mills_coeff = 0.0
        cfg.curvature_reg_coeff = 0.0
    elif config_name == "no_gate_no_ym":
        cfg.use_gate = False
        cfg.yang_mills_coeff = 0.0
    elif config_name == "no_gate_no_curvature":
        cfg.use_gate = False
        cfg.curvature_reg_coeff = 0.0
    else:
        raise ValueError(f"Unknown configuration: {config_name}")

    return cfg

def _seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _build_cache(dataset, n_rows: int, seed: int):
    rng = np.random.default_rng(seed)
    n = min(int(n_rows), len(dataset))

    indices = np.sort(
        rng.choice(len(dataset), size=n, replace=False)
    ).tolist()

    rows = dataset[indices][TOKEN_COLUMN]
    total_len = SEQUENCE_LENGTH + 1

    out = np.zeros(
        (len(rows), total_len),
        dtype=np.int64,
    )

    for i, row in enumerate(rows):
        row = list(row)

        if len(row) > total_len:
            start_max = len(row) - total_len
            start = int(rng.integers(0, start_max + 1))
            row = row[start:start + total_len]

        if len(row) > 0:
            out[i, :len(row)] = row

    if int(out.max()) >= VOCAB_SIZE:
        raise RuntimeError(
            "Dataset contains token id outside tokenizer vocabulary: "
            f"max_id={int(out.max())}, vocab_size={VOCAB_SIZE}"
        )

    return torch.from_numpy(out)

val_cache_cpu = _build_cache(
    val_ds,
    VAL_CACHE_ROWS,
    12345,
)

print("[DATA] validation cache:", tuple(val_cache_cpu.shape))

def _batch_from_cache(cache_cpu, batch_size):
    idx = torch.randint(
        low=0,
        high=cache_cpu.size(0),
        size=(batch_size,),
    )

    seq = cache_cpu[idx].to(
        device=device,
        dtype=torch.long,
    )

    return seq[:, :-1], seq[:, 1:]

def lr_at(step: int) -> float:
    if step <= WARMUP_STEPS:
        return LEARNING_RATE * step / max(1, WARMUP_STEPS)

    min_lr = LEARNING_RATE * MIN_LR_RATIO
    progress = (step - WARMUP_STEPS) / max(1, TRAIN_STEPS - WARMUP_STEPS)
    progress = min(1.0, max(0.0, progress))

    return (
        min_lr
        + 0.5 * (LEARNING_RATE - min_lr)
        * (1.0 + math.cos(math.pi * progress))
    )

def _safe_torch_load(path, map_location="cpu"):
    path = Path(path)

    try:
        return torch.load(
            path,
            map_location=map_location,
            weights_only=False,
        )
    except TypeError:
        return torch.load(
            path,
            map_location=map_location,
        )

def _bundle_complete(seed_dir: Path) -> bool:
    checkpoint = seed_dir / "checkpoint.pt"
    log = seed_dir / "training_log.csv"
    provenance = seed_dir / "provenance.json"

    if not (checkpoint.exists() and log.exists() and provenance.exists()):
        return False

    try:
        payload = json.loads(
            provenance.read_text(encoding="utf-8")
        )

        if payload.get("real_training") is not True:
            return False

        if payload.get("synthetic_metrics") is True:
            return False

        if payload.get("complete") is not True:
            return False

        import pandas as pd

        df = pd.read_csv(log)

        required = {"Step", "ValCELoss", "ValPPL", "Seed"}

        if not required.issubset(df.columns) or df.empty:
            return False

        if not np.isfinite(float(df["ValCELoss"].iloc[-1])):
            return False

        return True

    except Exception:
        return False

def _save_training_artifacts(
    model,
    config,
    rows,
    seed,
    config_name,
    seed_dir,
    step,
):
    last = rows[-1] if rows else {}

    checkpoint_payload = {
        "model_state_dict": model.state_dict(),
        "config": config.as_dict(),
        "seed": int(seed),
        "config_name": config_name,
        "train_steps": int(TRAIN_STEPS),
        "saved_at_step": int(step),
        "batch_size": int(BATCH_SIZE),
        "sequence_length": int(SEQUENCE_LENGTH),
        "learning_rate": float(LEARNING_RATE),
        "weight_decay": float(WEIGHT_DECAY),
        "lr_schedule": "warmup+cosine",
        "data_source": "REAL_TINYSTORIES",
        "dataset_path": str(DATA_ROOT),
        "tokenizer_path": str(TOKENIZER_PATH),
        "vocab_size": int(VOCAB_SIZE),
        "final_val_ce": last.get("val_ce"),
        "final_val_ppl": last.get("val_ppl"),
        "dtype": "float32",
        "curvature_every": int(CURV_EVERY),
        "real_training": True,
        "synthetic_metrics": False,
        "complete": bool(step >= TRAIN_STEPS),
    }

    seed_dir.mkdir(parents=True, exist_ok=True)

    tmp_checkpoint = seed_dir / "checkpoint.pt.tmp"

    torch.save(
        checkpoint_payload,
        tmp_checkpoint,
    )

    os.replace(
        tmp_checkpoint,
        seed_dir / "checkpoint.pt",
    )

    log_path = seed_dir / "training_log.csv"

    fields = [
        "Step",
        "ValCELoss",
        "ValPPL",
        "Seed",
        "ElapsedSeconds",
        "LearningRate",
        "TrainCELoss",
        "YangMillsLoss",
        "CurvatureLoss",
    ]

    with log_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)

    provenance = {
        key: value
        for key, value in checkpoint_payload.items()
        if key != "model_state_dict"
    }

    provenance.update({
        "elapsed_seconds": float(last.get("elapsed_seconds", 0.0)),
        "checkpoint": str(seed_dir / "checkpoint.pt"),
        "training_log": str(log_path),
    })

    (seed_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, default=str),
        encoding="utf-8",
    )

def train_experiment(
    experiment_id: str,
    config_name: str,
    seed: int,
    train_steps: int,
    output_dir: str,
    **kwargs,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if train_steps <= 0:
        raise ValueError("train_steps must be > 0")

    _seed_everything(seed)

    print()
    print("=" * 78)
    print(
        f"[REAL TRAIN] {experiment_id} | "
        f"{config_name} | seed={seed} | steps={train_steps}"
    )
    print("=" * 78)

    train_cache_cpu = _build_cache(
        train_ds,
        TRAIN_CACHE_ROWS,
        seed,
    )

    config = build_training_config(
        config_name,
        VOCAB_SIZE,
    )

    curvature_enabled = (
        float(config.curvature_reg_coeff) > 0.0
    )

    model = (
        GaugeGeometricTransformer(config)
        .to(device=device, dtype=torch.float32)
    )

    model.float()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    resume_path = output_dir / "resume.pt"

    rows = []
    start_step = 1
    elapsed_before = 0.0

    if resume_path.exists() and not FORCE_RETRAIN:
        try:
            resume_payload = _safe_torch_load(
                resume_path,
                map_location=device,
            )

            model.load_state_dict(
                resume_payload["model_state_dict"],
                strict=True,
            )

            optimizer.load_state_dict(
                resume_payload["optimizer_state_dict"]
            )

            rows = list(
                resume_payload.get("rows", [])
            )

            start_step = int(
                resume_payload.get("step", 0)
            ) + 1

            elapsed_before = float(
                resume_payload.get("elapsed_seconds", 0.0)
            )

            print(
                f"[RESUME] seed={seed} "
                f"continuing from step={start_step}"
            )

        except Exception as resume_error:
            print(
                "[RESUME] Existing resume state could not be loaded; "
                "starting this seed from step 1. "
                f"Reason: {resume_error}"
            )
            rows = []
            start_step = 1
            elapsed_before = 0.0

    log_every = max(1, train_steps // 20)
    start_time = time.time()

    def evaluate():
        model.eval()
        losses = []

        with torch.no_grad():
            for begin in range(
                0,
                val_cache_cpu.size(0),
                EVAL_BS,
            ):
                seq = val_cache_cpu[
                    begin:begin + EVAL_BS
                ].to(
                    device=device,
                    dtype=torch.long,
                )

                _, loss, _ = model(
                    seq[:, :-1],
                    targets=seq[:, 1:],
                    compute_curvature=False,
                )

                if not torch.isfinite(loss):
                    raise RuntimeError(
                        "Non-finite validation loss."
                    )

                losses.append(
                    float(
                        loss.detach().float().cpu()
                    )
                )

        model.train()
        return float(np.mean(losses))

    model.train()

    for step in range(start_step, train_steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = (
                LEARNING_RATE
                if train_steps != TRAIN_STEPS
                else lr_at(step)
            )

        x, y = _batch_from_cache(
            train_cache_cpu,
            BATCH_SIZE,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        # No autocast. Curvature path stays FP32.
        _, loss, breakdown = model(
            x,
            targets=y,
            compute_curvature=(
                curvature_enabled
                and step % CURV_EVERY == 0
            ),
        )

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"Non-finite training loss at step {step}."
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRADIENT_CLIP,
        )

        optimizer.step()

        if (
            step % log_every == 0
            or step == train_steps
        ):
            val_ce = evaluate()
            elapsed = elapsed_before + (time.time() - start_time)

            row = {
                "Step": int(step),
                "ValCELoss": float(val_ce),
                "ValPPL": float(
                    math.exp(min(val_ce, 20.0))
                ),
                "Seed": int(seed),
                "ElapsedSeconds": float(elapsed),
                "LearningRate": float(
                    optimizer.param_groups[0]["lr"]
                ),
                "TrainCELoss": float(
                    breakdown["ce_loss"]
                ),
                "YangMillsLoss": float(
                    breakdown["yang_mills_loss"]
                ),
                "CurvatureLoss": float(
                    breakdown["curvature_loss"]
                ),
                "val_ce": float(val_ce),
                "val_ppl": float(
                    math.exp(min(val_ce, 20.0))
                ),
                "elapsed_seconds": float(elapsed),
            }

            rows.append(row)

            print(
                f"[TRAIN] seed={seed} "
                f"step={step}/{train_steps} "
                f"train_ce={row['TrainCELoss']:.6f} "
                f"val_ce={row['ValCELoss']:.6f} "
                f"val_ppl={row['ValPPL']:.4f}"
            )

        if (
            step % SAVE_EVERY == 0
            and step < train_steps
        ):
            _save_training_artifacts(
                model,
                config,
                rows,
                seed,
                config_name,
                output_dir,
                step,
            )

            resume_payload = {
                "model_state_dict":
                    model.state_dict(),
                "optimizer_state_dict":
                    optimizer.state_dict(),
                "step":
                    int(step),
                "rows":
                    rows,
                "elapsed_seconds":
                    float(
                        elapsed_before
                        + (time.time() - start_time)
                    ),
            }

            tmp_resume = (
                output_dir / "resume.pt.tmp"
            )

            torch.save(
                resume_payload,
                tmp_resume,
            )

            os.replace(
                tmp_resume,
                resume_path,
            )

    model.eval()

    _save_training_artifacts(
        model,
        config,
        rows,
        seed,
        config_name,
        output_dir,
        train_steps,
    )

    if resume_path.exists():
        resume_path.unlink()

    final = rows[-1]

    result = {
        "seed": int(seed),
        "experiment_id": experiment_id,
        "config_name": config_name,
        "final_val_ce": float(final["ValCELoss"]),
        "final_val_ppl": float(final["ValPPL"]),
        "checkpoint": str(
            output_dir / "checkpoint.pt"
        ),
        "training_log": str(
            output_dir / "training_log.csv"
        ),
        "provenance": str(
            output_dir / "provenance.json"
        ),
        "real_training": True,
        "synthetic_metrics": False,
    }

    del model
    del optimizer
    del train_cache_cpu

    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(
        f"[TRAIN COMPLETE] seed={seed} "
        f"checkpoint={result['checkpoint']}"
    )

    return result

BASELINE_RESULTS = []

for seed in SEEDS:
    seed_dir = (
        CHECKPOINT_ROOT
        / "baseline"
        / f"seed_{seed}"
    )

    if (
        _bundle_complete(seed_dir)
        and not FORCE_RETRAIN
    ):
        payload = json.loads(
            (
                seed_dir / "provenance.json"
            ).read_text(
                encoding="utf-8"
            )
        )

        print(
            f"[CACHE HIT] seed={seed} "
            "-> complete real checkpoint reused; "
            "NO TRAINING"
        )

        BASELINE_RESULTS.append({
            "seed": int(seed),
            "final_val_ce": payload["final_val_ce"],
            "final_val_ppl": payload["final_val_ppl"],
            "checkpoint": str(
                seed_dir / "checkpoint.pt"
            ),
            "training_log": str(
                seed_dir / "training_log.csv"
            ),
            "provenance": str(
                seed_dir / "provenance.json"
            ),
        })

    else:
        BASELINE_RESULTS.append(
            train_experiment(
                experiment_id="baseline_reference",
                config_name="baseline",
                seed=seed,
                train_steps=TRAIN_STEPS,
                output_dir=str(seed_dir),
            )
        )

if not BASELINE_RESULTS:
    raise RuntimeError(
        "No baseline checkpoint result was produced."
    )

BEST_RESULT = min(
    BASELINE_RESULTS,
    key=lambda item: float(
        item["final_val_ce"]
    ),
)

BEST_CHECKPOINT = Path(
    BEST_RESULT["checkpoint"]
)

FROZEN_BRAIN = (
    CHECKPOINT_ROOT
    / "frozen_ggt.pt"
)

BEST_CHECKPOINT_COPY = (
    CHECKPOINT_ROOT
    / "best_checkpoint.pt"
)

shutil.copy2(
    BEST_CHECKPOINT,
    FROZEN_BRAIN,
)

shutil.copy2(
    BEST_CHECKPOINT,
    BEST_CHECKPOINT_COPY,
)

manifest = {
    "selected_seed": int(
        BEST_RESULT["seed"]
    ),
    "source_checkpoint": str(
        BEST_CHECKPOINT
    ),
    "frozen_checkpoint": str(
        FROZEN_BRAIN
    ),
    "best_checkpoint": str(
        BEST_CHECKPOINT_COPY
    ),
    "final_val_ce": float(
        BEST_RESULT["final_val_ce"]
    ),
    "final_val_ppl": float(
        BEST_RESULT["final_val_ppl"]
    ),
    "selection_rule": (
        "lowest final validation CE among "
        "complete real baseline seeds"
    ),
    "data_source": "REAL_TINYSTORIES",
    "real_training": True,
    "synthetic_metrics": False,
}

(
    CHECKPOINT_ROOT
    / "frozen_ggt_manifest.json"
).write_text(
    json.dumps(
        manifest,
        indent=2,
    ),
    encoding="utf-8",
)

print()
print("=" * 78)
print("FROZEN GGT CHECKPOINT READY")
print("=" * 78)
print("Selected seed :", BEST_RESULT["seed"])
print("Val CE        :", BEST_RESULT["final_val_ce"])
print("Val PPL       :", BEST_RESULT["final_val_ppl"])
print("Checkpoint    :", FROZEN_BRAIN)
print("Manifest      :", CHECKPOINT_ROOT / "frozen_ggt_manifest.json")
print()
print(
    "This checkpoint is now the default frozen inference artifact."
)
print(
    "Future notebook reruns reuse it unless FORCE_RETRAIN=True."
)

print("\nDOWNLOAD:")
display(
    FileLink(
        str(FROZEN_BRAIN)
    )
)
display(
    FileLink(
        str(
            CHECKPOINT_ROOT
            / "frozen_ggt_manifest.json"
        )
    )
)
