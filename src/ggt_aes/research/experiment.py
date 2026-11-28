# Experiment + ExperimentRunner primitives
# (extracted from notebook cell 25; logic unchanged)
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional
import csv
import json
import subprocess
import sys
import time


@dataclass
class ExperimentResult:
    experiment_id: str
    config_name: str
    seed: int
    mode: str
    success: bool
    return_code: int
    output_dir: str
    result_path: str
    log_path: str
    elapsed_seconds: float
    stdout: str = ""
    error: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ExperimentRunner:

    VALID_MODES = {
        "frozen",
        "train",
    }

    def __init__(
        self,
        root_dir: str,
        inference_script: Optional[str] = None,
        train_script: Optional[str] = None,
        ggt_checkpoint: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
    ):
        self.root_dir = Path(root_dir)
        self.inference_script = (
            Path(inference_script)
            if inference_script
            else None
        )
        self.train_script = (
            Path(train_script)
            if train_script
            else None
        )
        self.ggt_checkpoint = (
            Path(ggt_checkpoint)
            if ggt_checkpoint
            else None
        )
        self.timeout_seconds = timeout_seconds

        self.root_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self._validate_scripts()

    def _validate_scripts(self) -> None:

        if self.inference_script is not None:
            if not self.inference_script.exists():
                raise FileNotFoundError(
                    f"Inference script not found: "
                    f"{self.inference_script}"
                )

        if self.train_script is not None:
            if not self.train_script.exists():
                raise FileNotFoundError(
                    f"Training script not found: "
                    f"{self.train_script}"
                )

    def _validate_checkpoint(self) -> None:

        if self.ggt_checkpoint is None:
            raise ValueError(
                "GGT checkpoint is required for frozen mode."
            )

        if not self.ggt_checkpoint.exists():
            raise FileNotFoundError(
                f"GGT checkpoint not found: "
                f"{self.ggt_checkpoint}"
            )

        if self.ggt_checkpoint.stat().st_size == 0:
            raise ValueError(
                f"GGT checkpoint is empty: "
                f"{self.ggt_checkpoint}"
            )

    def _validate_inputs(
        self,
        experiment_id: str,
        config_name: str,
        seed: int,
        mode: str,
    ) -> None:

        if not isinstance(
            experiment_id,
            str
        ) or not experiment_id.strip():
            raise ValueError(
                "experiment_id cannot be empty."
            )

        if not isinstance(
            config_name,
            str
        ) or not config_name.strip():
            raise ValueError(
                "config_name cannot be empty."
            )

        if not isinstance(
            seed,
            int
        ) or seed < 0:
            raise ValueError(
                "seed must be a non-negative integer."
            )

        if mode not in self.VALID_MODES:
            raise ValueError(
                f"Invalid mode '{mode}'. "
                f"Valid modes: "
                f"{sorted(self.VALID_MODES)}"
            )

    def _create_output_dir(
        self,
        experiment_id: str,
        config_name: str,
        seed: int,
    ) -> Path:

        output_dir = (
            self.root_dir
            / experiment_id
            / config_name
            / f"seed_{seed}"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        return output_dir

    def _save_metadata(
        self,
        output_dir: Path,
        experiment_id: str,
        config_name: str,
        seed: int,
        mode: str,
    ) -> Path:

        metadata = {
            "experiment_id": experiment_id,
            "config_name": config_name,
            "seed": seed,
            "mode": mode,
            "ggt_checkpoint": (
                str(self.ggt_checkpoint)
                if self.ggt_checkpoint
                else None
            ),
            "timestamp": time.time(),
        }

        path = (
            output_dir
            / "experiment_metadata.json"
        )

        with path.open(
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                metadata,
                f,
                indent=2
            )

        return path

    def _build_frozen_command(
        self,
        experiment_id: str,
        config_name: str,
        seed: int,
        output_dir: Path,
        extra_args: Optional[
            Dict[str, Any]
        ] = None,
    ) -> List[str]:

        if self.inference_script is None:
            raise ValueError(
                "inference_script is required "
                "for frozen mode."
            )

        self._validate_checkpoint()

        command = [
            sys.executable,
            str(self.inference_script),
            "--checkpoint",
            str(self.ggt_checkpoint),
            "--config",
            config_name,
            "--seed",
            str(seed),
            "--output-dir",
            str(output_dir),
        ]

        if extra_args:
            for key, value in extra_args.items():

                argument = (
                    key
                    if key.startswith("--")
                    else f"--{key}"
                )

                command.append(argument)

                if value is not None:
                    command.append(
                        str(value)
                    )

        return command

    def _build_training_command(
        self,
        experiment_id: str,
        config_name: str,
        seed: int,
        train_steps: int,
        output_dir: Path,
        extra_args: Optional[
            Dict[str, Any]
        ] = None,
    ) -> List[str]:

        if self.train_script is None:
            raise ValueError(
                "train_script is required "
                "for training mode."
            )

        if train_steps <= 0:
            raise ValueError(
                "train_steps must be greater than zero."
            )

        command = [
            sys.executable,
            str(self.train_script),
            "--config",
            config_name,
            "--seed",
            str(seed),
            "--steps",
            str(train_steps),
            "--output-dir",
            str(output_dir),
        ]

        if extra_args:
            for key, value in extra_args.items():

                argument = (
                    key
                    if key.startswith("--")
                    else f"--{key}"
                )

                command.append(argument)

                if value is not None:
                    command.append(
                        str(value)
                    )

        return command

    def _run_command(
        self,
        command: List[str],
        output_dir: Path,
    ) -> Dict[str, Any]:

        log_path = (
            output_dir
            / "runner.log"
        )

        start = time.time()

        try:

            process = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )

            elapsed = (
                time.time()
                - start
            )

            stdout = (
                process.stdout
                or ""
            )

            with log_path.open(
                "w",
                encoding="utf-8"
            ) as f:
                f.write(stdout)

            return {
                "success": (
                    process.returncode == 0
                ),
                "return_code": (
                    process.returncode
                ),
                "stdout": stdout,
                "error": "",
                "elapsed_seconds": elapsed,
                "log_path": str(log_path),
            }

        except subprocess.TimeoutExpired as exc:

            elapsed = (
                time.time()
                - start
            )

            stdout = (
                exc.stdout
                if isinstance(
                    exc.stdout,
                    str
                )
                else ""
            )

            with log_path.open(
                "w",
                encoding="utf-8"
            ) as f:
                f.write(stdout)

            return {
                "success": False,
                "return_code": -1,
                "stdout": stdout,
                "error": (
                    "Experiment timed out after "
                    f"{self.timeout_seconds} seconds."
                ),
                "elapsed_seconds": elapsed,
                "log_path": str(log_path),
            }

        except Exception as exc:

            elapsed = (
                time.time()
                - start
            )

            return {
                "success": False,
                "return_code": -1,
                "stdout": "",
                "error": str(exc),
                "elapsed_seconds": elapsed,
                "log_path": str(log_path),
            }

    def _find_result_file(
        self,
        output_dir: Path,
    ) -> Optional[Path]:

        preferred = [
            "results.json",
            "result.json",
            "evaluation_results.json",
            "evaluation.json",
            "metrics.json",
            "ggt_results.json",
            "ggt_wikitext2_results.json",
            "benchmark_results.json",
            "results.csv",
            "metrics.csv",
        ]

        for name in preferred:

            path = output_dir / name

            if path.exists() and path.stat().st_size > 0:
                return path

        candidates = sorted(
            output_dir.glob(
                "*.json"
            )
        )

        candidates += sorted(
            output_dir.glob(
                "*.csv"
            )
        )

        for path in candidates:

            if path.name in {
                "experiment_metadata.json"
            }:
                continue

            if path.stat().st_size > 0:
                return path

        return None

    def _save_result_manifest(
        self,
        output_dir: Path,
        result: ExperimentResult,
    ) -> Path:

        path = (
            output_dir
            / "experiment_result.json"
        )

        with path.open(
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                result.as_dict(),
                f,
                indent=2
            )

        return path

    def run(
        self,
        experiment_id: str,
        config_name: str,
        seed: int = 42,
        mode: str = "frozen",
        train_steps: Optional[int] = None,
        extra_args: Optional[
            Dict[str, Any]
        ] = None,
    ) -> ExperimentResult:

        self._validate_inputs(
            experiment_id,
            config_name,
            seed,
            mode,
        )

        output_dir = (
            self._create_output_dir(
                experiment_id,
                config_name,
                seed,
            )
        )

        self._save_metadata(
            output_dir,
            experiment_id,
            config_name,
            seed,
            mode,
        )

        if mode == "frozen":

            command = self._build_frozen_command(
                experiment_id,
                config_name,
                seed,
                output_dir,
                extra_args,
            )

        else:

            if train_steps is None:
                raise ValueError(
                    "train_steps is required "
                    "when mode='train'."
                )

            command = self._build_training_command(
                experiment_id,
                config_name,
                seed,
                train_steps,
                output_dir,
                extra_args,
            )

        print(
            f"[RUN] {experiment_id} | "
            f"{config_name} | "
            f"seed={seed} | "
            f"mode={mode}"
        )

        execution = self._run_command(
            command,
            output_dir,
        )

        result_path = (
            self._find_result_file(
                output_dir
            )
        )

        success = (
            execution["success"]
            and result_path is not None
        )

        error = execution["error"]

        if execution["success"]:
            if result_path is None:
                error = (
                    "Experiment completed successfully "
                    "but no result JSON/CSV was found."
                )

        result = ExperimentResult(
            experiment_id=experiment_id,
            config_name=config_name,
            seed=seed,
            mode=mode,
            success=success,
            return_code=execution[
                "return_code"
            ],
            output_dir=str(output_dir),
            result_path=(
                str(result_path)
                if result_path
                else ""
            ),
            log_path=execution[
                "log_path"
            ],
            elapsed_seconds=execution[
                "elapsed_seconds"
            ],
            stdout=execution[
                "stdout"
            ],
            error=error,
        )

        self._save_result_manifest(
            output_dir,
            result,
        )

        if result.success:

            print(
                f"[SUCCESS] "
                f"{experiment_id} | "
                f"result={result.result_path}"
            )

        else:

            print(
                f"[FAILED] "
                f"{experiment_id} | "
                f"error={result.error}"
            )

        return result

    def run_experiment(
        self,
        experiment_id: str,
        config_name: str,
        seeds: List[int],
        mode: str = "frozen",
        train_steps: Optional[int] = None,
        extra_args: Optional[
            Dict[str, Any]
        ] = None,
    ) -> List[ExperimentResult]:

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

        results = []

        for seed in seeds:

            result = self.run(
                experiment_id=experiment_id,
                config_name=config_name,
                seed=seed,
                mode=mode,
                train_steps=train_steps,
                extra_args=extra_args,
            )

            results.append(result)

        return results

    def run_frozen_gGT(
        self,
        experiment_id: str,
        config_name: str = "full_ggt",
        seed: int = 42,
        extra_args: Optional[
            Dict[str, Any]
        ] = None,
    ) -> ExperimentResult:

        return self.run(
            experiment_id=experiment_id,
            config_name=config_name,
            seed=seed,
            mode="frozen",
            extra_args=extra_args,
        )

    def run_training(
        self,
        experiment_id: str,
        config_name: str,
        seeds: List[int],
        train_steps: int,
        extra_args: Optional[
            Dict[str, Any]
        ] = None,
    ) -> List[ExperimentResult]:

        return self.run_experiment(
            experiment_id=experiment_id,
            config_name=config_name,
            seeds=seeds,
            mode="train",
            train_steps=train_steps,
            extra_args=extra_args,
        )

    def experiment_succeeded(
        self,
        results: List[ExperimentResult],
    ) -> bool:

        return bool(results) and all(
            result.success
            for result in results
        )

    def failed_results(
        self,
        results: List[ExperimentResult],
    ) -> List[ExperimentResult]:

        return [
            result
            for result in results
            if not result.success
        ]

    def save_results(
        self,
        experiment_id: str,
        results: List[ExperimentResult],
    ) -> str:

        output_dir = (
            self.root_dir
            / experiment_id
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        json_path = (
            output_dir
            / "experiment_results.json"
        )

        csv_path = (
            output_dir
            / "experiment_results.csv"
        )

        payload = [
            result.as_dict()
            for result in results
        ]

        with json_path.open(
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                payload,
                f,
                indent=2
            )

        if payload:

            fieldnames = list(
                payload[0].keys()
            )

            with csv_path.open(
                "w",
                newline="",
                encoding="utf-8"
            ) as f:

                writer = csv.DictWriter(
                    f,
                    fieldnames=fieldnames
                )

                writer.writeheader()
                writer.writerows(
                    payload
                )

        return str(json_path)

    def load_result(
        self,
        result_path: str,
    ) -> Dict[str, Any]:

        path = Path(result_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Result file not found: {path}"
            )

        if path.suffix.lower() == ".json":

            with path.open(
                "r",
                encoding="utf-8"
            ) as f:
                return json.load(f)

        if path.suffix.lower() == ".csv":

            with path.open(
                "r",
                encoding="utf-8"
            ) as f:

                rows = list(
                    csv.DictReader(f)
                )

            return {
                "rows": rows
            }

        raise ValueError(
            "Unsupported result file format. "
            "Use JSON or CSV."
        )
