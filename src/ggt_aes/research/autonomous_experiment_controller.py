# Autonomous experiment controller
# (extracted from notebook cell 37; logic unchanged)
from pathlib import Path
from typing import Any, Dict, List, Optional


class AutonomousExperimentController:

    def __init__(
        self,
        selector,
        runner,
        evidence_engine,
        hypotheses,
        experiment_catalog,
        baseline_root,
    ):
        self.selector = selector
        self.runner = runner
        self.evidence_engine = evidence_engine
        self.hypotheses = hypotheses
        self.experiment_catalog = experiment_catalog
        self.baseline_root = Path(baseline_root)

    def _get_hypothesis(
        self,
        hypothesis_id: Optional[str],
    ):
        if hypothesis_id is None:
            raise ValueError(
                "Selected experiment has no hypothesis_id."
            )

        if isinstance(self.hypotheses, dict):
            hypothesis = self.hypotheses.get(
                hypothesis_id
            )
        else:
            hypothesis = None

            for item in self.hypotheses:
                if getattr(
                    item,
                    "hypothesis_id",
                    None,
                ) == hypothesis_id:
                    hypothesis = item
                    break

        if hypothesis is None:
            raise KeyError(
                f"Unknown hypothesis: {hypothesis_id}"
            )

        return hypothesis

    def _get_experiment_value(
        self,
        experiment,
        name: str,
        default=None,
    ):
        if isinstance(experiment, dict):
            return experiment.get(
                name,
                default,
            )

        return getattr(
            experiment,
            name,
            default,
        )

    def _build_baseline_paths(
        self,
        seeds: List[int],
    ) -> List[str]:

        if not seeds:
            raise ValueError(
                "At least one seed is required."
            )

        paths = []

        for seed in seeds:

            path = (
                self.baseline_root
                / "baseline"
                / f"seed_{seed}"
                / "training_log.csv"
            )

            if not path.exists():
                raise FileNotFoundError(
                    f"Missing baseline log for seed "
                    f"{seed}: {path}"
                )

            if path.stat().st_size == 0:
                raise ValueError(
                    f"Baseline log is empty: {path}"
                )

            paths.append(
                str(path)
            )

        return paths

    def _validate_results(
        self,
        results,
    ) -> None:

        if not results:
            raise RuntimeError(
                "Training runner returned no results."
            )

        failed = [
            result
            for result in results
            if not getattr(
                result,
                "success",
                False,
            )
        ]

        if failed:

            details = []

            for result in failed:

                details.append(
                    "seed="
                    + str(
                        getattr(
                            result,
                            "seed",
                            "unknown",
                        )
                    )
                    + ", return_code="
                    + str(
                        getattr(
                            result,
                            "return_code",
                            "unknown",
                        )
                    )
                    + ", error="
                    + str(
                        getattr(
                            result,
                            "error",
                            "",
                        )
                    )
                )

            raise RuntimeError(
                "One or more training runs failed:\n"
                + "\n".join(details)
            )

        successful_seeds = [
            getattr(
                result,
                "seed",
                None,
            )
            for result in results
        ]

        if any(
            seed is None
            for seed in successful_seeds
        ):
            raise RuntimeError(
                "Training result is missing seed information."
            )

    def _validate_log_paths(
        self,
        paths: List[str],
        label: str,
    ) -> None:

        if not paths:
            raise ValueError(
                f"No {label} log paths were provided."
            )

        for path_string in paths:

            path = Path(
                path_string
            )

            if not path.exists():
                raise FileNotFoundError(
                    f"Missing {label} log: {path}"
                )

            if path.stat().st_size == 0:
                raise ValueError(
                    f"Empty {label} log: {path}"
                )

    def _validate_seed_alignment(
        self,
        experiment,
        results,
    ) -> None:

        expected_seeds = list(
            self._get_experiment_value(
                experiment,
                "seeds",
                [],
            )
        )

        actual_seeds = [
            getattr(
                result,
                "seed",
                None,
            )
            for result in results
        ]

        if sorted(expected_seeds) != sorted(
            actual_seeds
        ):
            raise RuntimeError(
                "Seed mismatch between experiment "
                f"and training results. "
                f"Expected={expected_seeds}, "
                f"Actual={actual_seeds}"
            )

    def _print_experiment(
        self,
        experiment,
    ) -> None:

        print()
        print("=" * 90)
        print("NEXT EXPERIMENT")
        print("=" * 90)

        experiment_id = (
            self._get_experiment_value(
                experiment,
                "experiment_id",
            )
        )

        hypothesis_id = (
            self._get_experiment_value(
                experiment,
                "hypothesis_id",
            )
        )

        config_name = (
            self._get_experiment_value(
                experiment,
                "config_name",
            )
        )

        seeds = (
            self._get_experiment_value(
                experiment,
                "seeds",
                [],
            )
        )

        train_steps = (
            self._get_experiment_value(
                experiment,
                "train_steps",
            )
        )

        reason = (
            self._get_experiment_value(
                experiment,
                "reason",
                "",
            )
        )

        print(
            f"Experiment ID : {experiment_id}"
        )

        print(
            f"Hypothesis    : {hypothesis_id}"
        )

        print(
            f"Configuration : {config_name}"
        )

        print(
            f"Seeds         : {seeds}"
        )

        print(
            f"Train Steps   : {train_steps}"
        )

        cost = self._get_experiment_value(
            experiment,
            "cost",
            None,
        )

        if cost is not None:
            print(
                f"Cost          : {cost}"
            )

        print(
            f"Reason        : {reason}"
        )

    def _print_evidence(
        self,
        evidence,
    ) -> None:

        print()
        print("=" * 90)
        print("STATISTICAL EVIDENCE")
        print("=" * 90)

        fields = [
            (
                "Experiment",
                "experiment_id",
                None,
            ),
            (
                "Seeds",
                "n_seeds",
                None,
            ),
            (
                "Mean ΔCE",
                "mean_delta_ce",
                ".6f",
            ),
            (
                "Std ΔCE",
                "std_delta_ce",
                ".6f",
            ),
            (
                "Paired t-statistic CE",
                "paired_t_ce",
                ".6f",
            ),
            (
                "Paired t-test p CE",
                "paired_t_p_ce",
                ".6f",
            ),
            (
                "Wilcoxon statistic CE",
                "wilcoxon_ce",
                ".6f",
            ),
            (
                "Wilcoxon p CE",
                "wilcoxon_p_ce",
                ".6f",
            ),
            (
                "Cohen's d CE",
                "cohens_d_ce",
                ".4f",
            ),
            (
                "95% CI ΔCE low",
                "ci_low_ce",
                ".6f",
            ),
            (
                "95% CI ΔCE high",
                "ci_high_ce",
                ".6f",
            ),
            (
                "Mean ΔPPL",
                "mean_delta_ppl",
                ".6f",
            ),
            (
                "Std ΔPPL",
                "std_delta_ppl",
                ".6f",
            ),
            (
                "Paired t-statistic PPL",
                "paired_t_ppl",
                ".6f",
            ),
            (
                "Paired t-test p PPL",
                "paired_t_p_ppl",
                ".6f",
            ),
            (
                "Wilcoxon statistic PPL",
                "wilcoxon_ppl",
                ".6f",
            ),
            (
                "Wilcoxon p PPL",
                "wilcoxon_p_ppl",
                ".6f",
            ),
            (
                "Cohen's d PPL",
                "cohens_d_ppl",
                ".4f",
            ),
            (
                "95% CI ΔPPL low",
                "ci_low_ppl",
                ".6f",
            ),
            (
                "95% CI ΔPPL high",
                "ci_high_ppl",
                ".6f",
            ),
            (
                "Supports hypothesis",
                "supports_hypothesis",
                None,
            ),
            (
                "Note",
                "note",
                None,
            ),
        ]

        for label, field_name, fmt in fields:

            value = getattr(
                evidence,
                field_name,
                None,
            )

            if value is None:
                continue

            if fmt is not None:

                try:
                    value = format(
                        value,
                        fmt,
                    )
                except (TypeError, ValueError):
                    pass

            print(
                f"{label:<26}: {value}"
            )

    def _print_hypothesis(
        self,
        hypothesis,
    ) -> None:

        print()
        print("=" * 90)
        print("UPDATED HYPOTHESIS")
        print("=" * 90)

        if hasattr(
            hypothesis,
            "summary",
        ):
            print(
                hypothesis.summary()
            )
            return

        print(
            hypothesis
        )

    def _print_selector_state(
        self,
    ) -> None:

        print()
        print("=" * 90)
        print("SELECTOR STATE")
        print("=" * 90)

        if hasattr(
            self.selector,
            "state",
        ):
            print(
                self.selector.state()
            )

        elif hasattr(
            self.selector,
            "summary",
        ):
            print(
                self.selector.summary()
            )

        else:
            print(
                "Selector state unavailable."
            )

    def _register_completion(
        self,
        experiment,
        evidence,
    ) -> None:

        method = getattr(
            self.selector,
            "register_completed_experiment",
            None,
        )

        if method is None:
            raise AttributeError(
                "Baseline selector does not implement "
                "register_completed_experiment()."
            )

        method(
            experiment=experiment,
            evidence=evidence,
        )

    def _update_hypothesis(
        self,
        hypothesis,
        evidence,
    ) -> None:

        update_method = getattr(
            hypothesis,
            "update",
            None,
        )

        if update_method is None:
            raise AttributeError(
                "Hypothesis object does not implement update()."
            )

        update_method(
            evidence
        )

    def run_one_cycle(self):

        experiment = (
            self.selector
            .select_next_experiment(
                self.experiment_catalog
            )
        )

        if experiment is None:
            raise RuntimeError(
                "Experiment selector returned no experiment."
            )

        self._print_experiment(
            experiment
        )

        hypothesis_id = (
            self._get_experiment_value(
                experiment,
                "hypothesis_id",
            )
        )

        hypothesis = self._get_hypothesis(
            hypothesis_id
        )

        seeds = list(
            self._get_experiment_value(
                experiment,
                "seeds",
                [],
            )
        )

        config_name = (
            self._get_experiment_value(
                experiment,
                "config_name",
            )
        )

        experiment_id = (
            self._get_experiment_value(
                experiment,
                "experiment_id",
            )
        )

        train_steps = (
            self._get_experiment_value(
                experiment,
                "train_steps",
            )
        )

        if config_name == "baseline":
            raise RuntimeError(
                "Autonomous controller selected "
                "'baseline' as an ablation run. "
                "Baseline must already exist before "
                "statistical comparison."
            )

        if not seeds:
            raise ValueError(
                "Selected experiment contains no seeds."
            )

        results = (
            self.runner.run_experiment(
                experiment_id=experiment_id,
                config_name=config_name,
                seeds=seeds,
                train_steps=train_steps,
            )
        )

        self._validate_results(
            results
        )

        self._validate_seed_alignment(
            experiment,
            results,
        )

        ablation_paths = [
            str(
                result.log_path
            )
            for result in results
        ]

        self._validate_log_paths(
            ablation_paths,
            "ablation",
        )

        baseline_paths = (
            self._build_baseline_paths(
                seeds
            )
        )

        self._validate_log_paths(
            baseline_paths,
            "baseline",
        )

        evidence = (
            self.evidence_engine.compare(
                experiment_id=experiment_id,
                baseline_paths=baseline_paths,
                ablation_paths=ablation_paths,
            )
        )

        if evidence is None:
            raise RuntimeError(
                "Statistical evidence engine returned None."
            )

        self._update_hypothesis(
            hypothesis,
            evidence,
        )

        self._register_completion(
            experiment,
            evidence,
        )

        self._print_evidence(
            evidence
        )

        self._print_hypothesis(
            hypothesis
        )

        self._print_selector_state()

        return (
            experiment,
            evidence,
        )

    def run_cycles(
        self,
        max_cycles: int,
    ) -> List[Dict[str, Any]]:

        if not isinstance(
            max_cycles,
            int,
        ):
            raise TypeError(
                "max_cycles must be an integer."
            )

        if max_cycles <= 0:
            raise ValueError(
                "max_cycles must be greater than zero."
            )

        completed = []

        for cycle in range(
            max_cycles
        ):

            print()
            print(
                "#" * 90
            )

            print(
                f"AUTONOMOUS EXPERIMENT CYCLE "
                f"{cycle + 1}/{max_cycles}"
            )

            print(
                "#" * 90
            )

            try:

                experiment, evidence = (
                    self.run_one_cycle()
                )

                completed.append(
                    {
                        "cycle": cycle + 1,
                        "experiment_id": (
                            self._get_experiment_value(
                                experiment,
                                "experiment_id",
                            )
                        ),
                        "config_name": (
                            self._get_experiment_value(
                                experiment,
                                "config_name",
                            )
                        ),
                        "hypothesis_id": (
                            self._get_experiment_value(
                                experiment,
                                "hypothesis_id",
                            )
                        ),
                        "success": True,
                        "evidence": evidence,
                    }
                )

            except Exception as exc:

                print()
                print(
                    "=" * 90
                )
                print(
                    "EXPERIMENT CYCLE FAILED"
                )
                print(
                    "=" * 90
                )
                print(
                    f"Cycle : {cycle + 1}"
                )
                print(
                    f"Error : {exc}"
                )

                completed.append(
                    {
                        "cycle": cycle + 1,
                        "success": False,
                        "error": str(exc),
                    }
                )

                break

        return completed

    def status(
        self,
    ) -> Dict[str, Any]:

        hypothesis_state = {}

        if isinstance(
            self.hypotheses,
            dict,
        ):

            for key, hypothesis in (
                self.hypotheses.items()
            ):

                hypothesis_state[key] = {
                    "status": getattr(
                        hypothesis,
                        "status",
                        None,
                    ),
                    "posterior_probability": getattr(
                        hypothesis,
                        "posterior_probability",
                        None,
                    ),
                    "observations": (
                        hypothesis.n_observations()
                        if hasattr(
                            hypothesis,
                            "n_observations",
                        )
                        else None
                    ),
                }

        return {
            "baseline_root": str(
                self.baseline_root
            ),
            "hypotheses": hypothesis_state,
        }
