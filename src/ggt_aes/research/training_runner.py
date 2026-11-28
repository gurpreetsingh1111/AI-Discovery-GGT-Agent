# TrainingRunner (notebook-callable or CLI-script training)
# (extracted from notebook cell 46; logic unchanged)
from dataclasses import dataclass, asdict
import time
from pathlib import Path
from typing import Callable, List, Optional
import inspect
import json
import subprocess
import sys


@dataclass
class TrainingResult:

    experiment_id: str
    config_name: str
    seed: int
    train_steps: int
    output_dir: str
    log_path: str
    success: bool
    return_code: int
    stdout: str = ""
    error: str = ""
    elapsed_seconds: float = 0.0
    checkpoint_path: str = ""


class TrainingRunner:

    def __init__(
        self,
        root_dir: str,
        train_script: Optional[str] = None,
        timeout_seconds: Optional[int] = None,
        training_callable: Optional[Callable] = None,
        notebook_namespace: Optional[dict] = None,
        prefer_notebook: bool = True,
    ):

        self.root_dir = Path(root_dir)

        self.train_script = (
            Path(train_script)
            if train_script
            else None
        )

        self.timeout_seconds = (
            timeout_seconds
        )

        self.training_callable = (
            training_callable
        )

        self.notebook_namespace = (
            notebook_namespace
        )

        self.prefer_notebook = (
            prefer_notebook
        )

        self.root_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    def _validate_inputs(
        self,
        experiment_id: str,
        config_name: str,
        seed: int,
        train_steps: int,
    ):

        if not isinstance(
            experiment_id,
            str,
        ) or not experiment_id.strip():

            raise ValueError(
                "experiment_id cannot be empty."
            )

        if not isinstance(
            config_name,
            str,
        ) or not config_name.strip():

            raise ValueError(
                "config_name cannot be empty."
            )

        if not isinstance(
            seed,
            int,
        ):

            raise ValueError(
                "seed must be an integer."
            )

        if seed < 0:

            raise ValueError(
                "seed must be non-negative."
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

    def _get_notebook_namespace(self):

        if self.notebook_namespace is not None:

            return self.notebook_namespace

        try:

            from IPython import get_ipython

            ipython = get_ipython()

            if ipython is not None:

                namespace = (
                    ipython.user_ns
                )

                if isinstance(
                    namespace,
                    dict,
                ):

                    return namespace

        except Exception:

            pass

        try:

            return globals()

        except Exception:

            return {}

    def _find_training_callable(self):

        if callable(
            self.training_callable
        ):

            return self.training_callable

        namespace = (
            self._get_notebook_namespace()
        )

        candidates = [
            "train_experiment",
            "run_training",
            "train_model",
            "run_training_experiment",
            "train",
        ]

        for name in candidates:

            candidate = namespace.get(
                name
            )

            if callable(candidate):

                return candidate

        return None

    def _find_log_path(
        self,
        output_dir: Path,
        result=None,
    ):

        expected = (
            output_dir
            / "training_log.csv"
        )

        if expected.exists():

            return expected

        if isinstance(
            result,
            dict,
        ):

            candidates = [
                result.get(
                    "log_path"
                ),
                result.get(
                    "training_log"
                ),
                result.get(
                    "training_log_path"
                ),
            ]

            for candidate in candidates:

                if candidate:

                    path = Path(
                        str(candidate)
                    )

                    if not path.is_absolute():

                        path = (
                            output_dir
                            / path
                        )

                    if path.exists():

                        return path

        if isinstance(
            result,
            str,
        ):

            path = Path(
                result
            )

            if path.exists():

                if path.is_dir():

                    candidate = (
                        path
                        / "training_log.csv"
                    )

                    if candidate.exists():

                        return candidate

                return path

        candidates = [
            output_dir,
            output_dir.parent,
            self.root_dir,
        ]

        for directory in candidates:

            candidate = (
                directory
                / "training_log.csv"
            )

            if candidate.exists():

                return candidate

        return expected

    def _validate_log(
        self,
        log_path: Path,
    ):

        if not log_path.exists():

            return False

        if log_path.stat().st_size == 0:

            return False

        required_columns = {
            "Step",
            "ValCELoss",
            "ValPPL",
        }

        try:

            with log_path.open(
                "r",
                encoding="utf-8",
            ) as f:

                header = (
                    f.readline()
                    .strip()
                )

            if not header:

                return False

            columns = {
                column.strip()
                for column in header.split(",")
            }

            return required_columns.issubset(
                columns
            )

        except Exception:

            return False

    def _save_metadata(
        self,
        output_dir: Path,
        experiment_id: str,
        config_name: str,
        seed: int,
        train_steps: int,
    ):

        metadata = {
            "experiment_id": experiment_id,
            "config_name": config_name,
            "seed": seed,
            "train_steps": train_steps,
        }

        metadata_path = (
            output_dir
            / "experiment_metadata.json"
        )

        with metadata_path.open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                metadata,
                f,
                indent=2,
            )

    def _build_supported_kwargs(
        self,
        function,
        experiment_id,
        config_name,
        seed,
        train_steps,
        output_dir,
    ):

        values = {
            "experiment_id": experiment_id,
            "config_name": config_name,
            "seed": seed,
            "train_steps": train_steps,
            "steps": train_steps,
            "output_dir": str(
                output_dir
            ),
            "root_dir": str(
                self.root_dir
            ),
        }

        try:

            signature = inspect.signature(
                function
            )

        except Exception:

            return values

        parameters = (
            signature.parameters
        )

        accepts_kwargs = any(
            parameter.kind
            == inspect.Parameter.VAR_KEYWORD
            for parameter
            in parameters.values()
        )

        if accepts_kwargs:

            return values

        supported = {}

        for name, parameter in (
            parameters.items()
        ):

            if name in values:

                if parameter.kind in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                ):

                    supported[name] = (
                        values[name]
                    )

        return supported

    def _run_notebook_training(
        self,
        experiment_id,
        config_name,
        seed,
        train_steps,
        output_dir,
    ):

        training_function = (
            self._find_training_callable()
        )

        if training_function is None:

            raise RuntimeError(
                "No Kaggle notebook training callable was found. "
                "Define train_experiment(), run_training(), "
                "train_model(), run_training_experiment(), "
                "or train()."
            )

        kwargs = (
            self._build_supported_kwargs(
                function=training_function,
                experiment_id=experiment_id,
                config_name=config_name,
                seed=seed,
                train_steps=train_steps,
                output_dir=output_dir,
            )
        )

        result = training_function(
            **kwargs
        )

        return result

    def _run_filesystem_training(
        self,
        experiment_id,
        config_name,
        seed,
        train_steps,
        output_dir,
    ):

        if self.train_script is None:

            raise FileNotFoundError(
                "No train_script was provided."
            )

        if not self.train_script.exists():

            raise FileNotFoundError(
                f"Training script not found: "
                f"{self.train_script}"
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

        process = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=self.timeout_seconds,
            check=False,
        )

        return (
            process.returncode,
            process.stdout or "",
            None,
        )

    def run_seed(
        self,
        experiment_id: str,
        config_name: str,
        seed: int,
        train_steps: int,
    ) -> TrainingResult:

        self._validate_inputs(
            experiment_id=experiment_id,
            config_name=config_name,
            seed=seed,
            train_steps=train_steps,
        )

        output_dir = (
            self.root_dir
            / config_name
            / f"seed_{seed}"
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        log_path = (
            output_dir
            / "training_log.csv"
        )

        self._save_metadata(
            output_dir=output_dir,
            experiment_id=experiment_id,
            config_name=config_name,
            seed=seed,
            train_steps=train_steps,
        )

        stdout = ""
        training_result = None
        started = time.time()

        try:

            notebook_callable = (
                self._find_training_callable()
            )

            if (
                self.prefer_notebook
                and notebook_callable is not None
            ):

                training_result = (
                    self._run_notebook_training(
                        experiment_id=experiment_id,
                        config_name=config_name,
                        seed=seed,
                        train_steps=train_steps,
                        output_dir=output_dir,
                    )
                )

                return_code = 0

                if training_result is not None:

                    if isinstance(
                        training_result,
                        str,
                    ):

                        stdout = (
                            training_result
                        )

                    else:

                        stdout = repr(
                            training_result
                        )

            elif self.train_script is not None:

                (
                    return_code,
                    stdout,
                    training_result,
                ) = (
                    self._run_filesystem_training(
                        experiment_id=experiment_id,
                        config_name=config_name,
                        seed=seed,
                        train_steps=train_steps,
                        output_dir=output_dir,
                    )
                )

            else:

                raise RuntimeError(
                    "No notebook training callable was found "
                    "and no train.py filesystem script exists."
                )

            log_path = (
                self._find_log_path(
                    output_dir=output_dir,
                    result=training_result,
                )
            )

            log_valid = (
                self._validate_log(
                    log_path
                )
            )

            success = (
                return_code == 0
                and log_valid
            )

            error = ""

            if return_code != 0:

                error = (
                    "Training process failed "
                    f"with return code "
                    f"{return_code}."
                )

            elif not log_path.exists():

                error = (
                    "Training finished but "
                    "training_log.csv was not created."
                )

            elif not log_valid:

                error = (
                    "training_log.csv exists "
                    "but required columns are missing. "
                    "Required columns: Step, ValCELoss, ValPPL."
                )

            return TrainingResult(
                experiment_id=experiment_id,
                config_name=config_name,
                seed=seed,
                train_steps=train_steps,
                output_dir=str(
                    output_dir
                ),
                log_path=str(
                    log_path
                ),
                success=success,
                return_code=return_code,
                stdout=stdout,
                error=error,
                elapsed_seconds=time.time() - started,
                checkpoint_path=str(output_dir / "checkpoint.pt"),
            )

        except subprocess.TimeoutExpired as exc:

            output = (
                exc.stdout
                if isinstance(
                    exc.stdout,
                    str,
                )
                else ""
            )

            return TrainingResult(
                experiment_id=experiment_id,
                config_name=config_name,
                seed=seed,
                train_steps=train_steps,
                output_dir=str(
                    output_dir
                ),
                log_path=str(
                    log_path
                ),
                success=False,
                return_code=-1,
                stdout=output,
                error=(
                    "Training timed out after "
                    f"{self.timeout_seconds} seconds."
                ),
                elapsed_seconds=time.time() - started,
                checkpoint_path=str(output_dir / "checkpoint.pt"),
            )

        except Exception as exc:

            return TrainingResult(
                experiment_id=experiment_id,
                config_name=config_name,
                seed=seed,
                train_steps=train_steps,
                output_dir=str(
                    output_dir
                ),
                log_path=str(
                    log_path
                ),
                success=False,
                return_code=-1,
                stdout=stdout,
                error=(
                    f"{type(exc).__name__}: "
                    f"{exc}"
                ),
                elapsed_seconds=time.time() - started,
                checkpoint_path=str(output_dir / "checkpoint.pt"),
            )

    def run_experiment(
        self,
        experiment_id: str,
        config_name: str,
        seeds: List[int],
        train_steps: int,
    ) -> List[TrainingResult]:

        if not seeds:

            raise ValueError(
                "At least one seed is required."
            )

        unique_seeds = list(
            dict.fromkeys(
                seeds
            )
        )

        if len(
            unique_seeds
        ) != len(seeds):

            raise ValueError(
                "Duplicate seeds are not allowed."
            )

        results = []

        for seed in unique_seeds:

            print(
                f"[TRAIN] "
                f"{experiment_id} | "
                f"{config_name} | "
                f"seed={seed} | "
                f"steps={train_steps}"
            )

            result = (
                self.run_seed(
                    experiment_id=experiment_id,
                    config_name=config_name,
                    seed=seed,
                    train_steps=train_steps,
                )
            )

            results.append(
                result
            )

            if result.success:

                print(
                    f"[SUCCESS] "
                    f"seed={seed} | "
                    f"log={result.log_path}"
                )

            else:

                print(
                    f"[FAILED] "
                    f"seed={seed} | "
                    f"error={result.error}"
                )

        return results

    def experiment_succeeded(
        self,
        results: List[TrainingResult],
    ) -> bool:

        return bool(
            results
        ) and all(
            result.success
            for result in results
        )

    def failed_results(
        self,
        results: List[TrainingResult],
    ) -> List[TrainingResult]:

        return [
            result
            for result in results
            if not result.success
        ]

    def save_results(
        self,
        experiment_id: str,
        results: List[TrainingResult],
    ) -> str:

        path = (
            self.root_dir
            / experiment_id
            / "training_results.json"
        )

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        payload = [
            asdict(result)
            for result in results
        ]

        with path.open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                payload,
                f,
                indent=2,
            )

        return str(path)


