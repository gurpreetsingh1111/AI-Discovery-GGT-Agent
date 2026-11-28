# Statistical evidence engine (paired t, Wilcoxon, permutation, Cohen d)
# (extracted from notebook cell 31; logic unchanged)
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Dict, Any, Optional
import json

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class Evidence:
    experiment_id: str
    delta_metric: float
    p_value: float
    effect_size: float
    n_seeds: int
    supports_hypothesis: bool
    note: str = ""

    mean_delta_ce: float = 0.0
    std_delta_ce: float = 0.0
    paired_t_ce: float = 0.0
    paired_t_p_ce: float = 1.0
    wilcoxon_ce: float = 0.0
    wilcoxon_p_ce: float = 1.0
    permutation_p_ce: float = 1.0

    mean_delta_ppl: float = 0.0
    std_delta_ppl: float = 0.0
    paired_t_ppl: float = 0.0
    paired_t_p_ppl: float = 1.0
    wilcoxon_ppl: float = 0.0
    wilcoxon_p_ppl: float = 1.0
    permutation_p_ppl: float = 1.0

    cohens_d_ce: float = 0.0
    cohens_d_ppl: float = 0.0

    ci_low_ce: float = 0.0
    ci_high_ce: float = 0.0

    ci_low_ppl: float = 0.0
    ci_high_ppl: float = 0.0

    baseline_mean_ce: float = 0.0
    baseline_std_ce: float = 0.0
    ablation_mean_ce: float = 0.0
    ablation_std_ce: float = 0.0

    baseline_mean_ppl: float = 0.0
    baseline_std_ppl: float = 0.0
    ablation_mean_ppl: float = 0.0
    ablation_std_ppl: float = 0.0

    relative_change_ce_percent: float = 0.0
    relative_change_ppl_percent: float = 0.0

    seed_results: Optional[List[Dict[str, Any]]] = None

    def validate(self) -> None:
        if not isinstance(self.experiment_id, str):
            raise ValueError(
                "experiment_id must be a string."
            )

        if not self.experiment_id.strip():
            raise ValueError(
                "experiment_id cannot be empty."
            )

        numeric_fields = [
            self.delta_metric,
            self.p_value,
            self.effect_size,
            self.mean_delta_ce,
            self.std_delta_ce,
            self.paired_t_ce,
            self.paired_t_p_ce,
            self.wilcoxon_ce,
            self.wilcoxon_p_ce,
            self.permutation_p_ce,
            self.mean_delta_ppl,
            self.std_delta_ppl,
            self.paired_t_ppl,
            self.paired_t_p_ppl,
            self.wilcoxon_ppl,
            self.wilcoxon_p_ppl,
            self.permutation_p_ppl,
            self.cohens_d_ce,
            self.cohens_d_ppl,
            self.ci_low_ce,
            self.ci_high_ce,
            self.ci_low_ppl,
            self.ci_high_ppl,
            self.baseline_mean_ce,
            self.baseline_std_ce,
            self.ablation_mean_ce,
            self.ablation_std_ce,
            self.baseline_mean_ppl,
            self.baseline_std_ppl,
            self.ablation_mean_ppl,
            self.ablation_std_ppl,
            self.relative_change_ce_percent,
            self.relative_change_ppl_percent,
        ]

        if not all(
            np.isfinite(value)
            for value in numeric_fields
        ):
            raise ValueError(
                "Evidence contains non-finite numeric values."
            )

        if not isinstance(
            self.n_seeds,
            int
        ):
            raise ValueError(
                "n_seeds must be an integer."
            )

        if self.n_seeds < 2:
            raise ValueError(
                "At least two seeds are required."
            )

        probability_fields = [
            self.p_value,
            self.paired_t_p_ce,
            self.wilcoxon_p_ce,
            self.permutation_p_ce,
            self.paired_t_p_ppl,
            self.wilcoxon_p_ppl,
            self.permutation_p_ppl,
        ]

        if any(
            not 0.0 <= value <= 1.0
            for value in probability_fields
        ):
            raise ValueError(
                "All p-values must be between 0 and 1."
            )

    def to_dict(self) -> Dict[str, Any]:
        self.validate()
        return asdict(self)


class StatisticalEvidenceEngine:

    def __init__(
        self,
        alpha: float = 0.05,
        min_seeds: int = 3,
        permutation_samples: int = 20000,
    ):
        if not 0.0 < alpha < 1.0:
            raise ValueError(
                "alpha must be between 0 and 1."
            )

        if min_seeds < 2:
            raise ValueError(
                "min_seeds must be at least 2."
            )

        if permutation_samples < 1000:
            raise ValueError(
                "permutation_samples must be at least 1000."
            )

        self.alpha = alpha
        self.min_seeds = min_seeds
        self.permutation_samples = permutation_samples

    def load_final_metrics(
        self,
        log_paths: List[str],
    ) -> pd.DataFrame:

        if not log_paths:
            raise ValueError(
                "log_paths cannot be empty."
            )

        rows = []

        for path_string in log_paths:

            path = Path(path_string)

            if not path.exists():
                raise FileNotFoundError(
                    f"Training log not found: {path}"
                )

            df = pd.read_csv(path)

            required_columns = {
                "Step",
                "ValCELoss",
                "ValPPL",
                "Seed",
            }

            missing = (
                required_columns
                - set(df.columns)
            )

            if missing:
                raise ValueError(
                    f"Missing columns in {path}: "
                    f"{sorted(missing)}"
                )

            if df.empty:
                raise ValueError(
                    f"Empty training log: {path}"
                )

            df = (
                df
                .sort_values("Step")
                .reset_index(drop=True)
            )

            if df["Seed"].nunique() != 1:
                raise ValueError(
                    f"Expected exactly one seed "
                    f"in {path}."
                )

            final = df.iloc[-1]

            final_ce = float(
                final["ValCELoss"]
            )

            final_ppl = float(
                final["ValPPL"]
            )

            if not np.isfinite(final_ce):
                raise ValueError(
                    f"Non-finite CE in {path}"
                )

            if not np.isfinite(final_ppl):
                raise ValueError(
                    f"Non-finite PPL in {path}"
                )

            rows.append(
                {
                    "Seed": int(final["Seed"]),
                    "FinalCE": final_ce,
                    "FinalPPL": final_ppl,
                    "BestCE": float(
                        df["ValCELoss"].min()
                    ),
                    "BestPPL": float(
                        df["ValPPL"].min()
                    ),
                    "FinalStep": int(
                        final["Step"]
                    ),
                    "LogPath": str(path),
                }
            )

        result = (
            pd.DataFrame(rows)
            .sort_values("Seed")
            .reset_index(drop=True)
        )

        if result["Seed"].duplicated().any():
            raise ValueError(
                "Duplicate seed detected."
            )

        return result

    def _confidence_interval(
        self,
        differences: np.ndarray,
    ):

        n = len(differences)

        mean = float(
            np.mean(differences)
        )

        if n < 2:
            return mean, mean

        std = float(
            np.std(
                differences,
                ddof=1,
            )
        )

        if std == 0.0:
            return mean, mean

        standard_error = (
            std / np.sqrt(n)
        )

        critical = stats.t.ppf(
            1.0 - self.alpha / 2.0,
            df=n - 1,
        )

        margin = (
            critical
            * standard_error
        )

        return (
            mean - margin,
            mean + margin,
        )

    def _cohens_d(
        self,
        differences: np.ndarray,
    ) -> float:

        if len(differences) < 2:
            return 0.0

        std = float(
            np.std(
                differences,
                ddof=1,
            )
        )

        if std == 0.0:
            return 0.0

        return float(
            np.mean(differences)
            / std
        )

    def _wilcoxon(
        self,
        differences: np.ndarray,
    ):

        if np.allclose(
            differences,
            0.0,
        ):
            return 0.0, 1.0

        try:
            result = stats.wilcoxon(
                differences,
                alternative="two-sided",
                zero_method="wilcox",
            )

            return (
                float(result.statistic),
                float(result.pvalue),
            )

        except ValueError:
            return 0.0, 1.0

    def _paired_permutation_test(
        self,
        differences: np.ndarray,
    ) -> float:

        differences = np.asarray(
            differences,
            dtype=float,
        )

        differences = differences[
            np.isfinite(differences)
        ]

        n = len(differences)

        if n < 2:
            return 1.0

        observed = abs(
            float(np.mean(differences))
        )

        if np.allclose(
            differences,
            0.0,
        ):
            return 1.0

        rng = np.random.default_rng(
            12345
        )

        signs = rng.choice(
            [-1.0, 1.0],
            size=(
                self.permutation_samples,
                n,
            ),
        )

        permuted = np.abs(
            np.mean(
                signs
                * differences,
                axis=1,
            )
        )

        extreme = np.sum(
            permuted >= observed
        )

        p_value = (
            extreme + 1.0
        ) / (
            self.permutation_samples + 1.0
        )

        return float(p_value)

    def _validate_seed_alignment(
        self,
        baseline_df: pd.DataFrame,
        ablation_df: pd.DataFrame,
    ) -> List[int]:

        baseline_seeds = set(
            baseline_df["Seed"]
        )

        ablation_seeds = set(
            ablation_df["Seed"]
        )

        if baseline_seeds != ablation_seeds:
            raise ValueError(
                "Baseline and ablation must use "
                "the same seed set. "
                f"baseline={sorted(baseline_seeds)}, "
                f"ablation={sorted(ablation_seeds)}"
            )

        seeds = sorted(
            baseline_seeds
        )

        if len(seeds) < self.min_seeds:
            raise ValueError(
                f"Only {len(seeds)} common seeds found. "
                f"At least {self.min_seeds} are required."
            )

        return seeds

    def _effect_interpretation(
        self,
        effect_size: float,
    ) -> str:

        magnitude = abs(
            effect_size
        )

        if magnitude < 0.2:
            return "negligible"

        if magnitude < 0.5:
            return "small"

        if magnitude < 0.8:
            return "medium"

        return "large"

    def compare(
        self,
        experiment_id: str,
        baseline_paths: List[str],
        ablation_paths: List[str],
    ) -> Evidence:

        baseline_df = (
            self.load_final_metrics(
                baseline_paths
            )
        )

        ablation_df = (
            self.load_final_metrics(
                ablation_paths
            )
        )

        seeds = self._validate_seed_alignment(
            baseline_df,
            ablation_df,
        )

        baseline = (
            baseline_df
            .set_index("Seed")
            .loc[seeds]
        )

        ablation = (
            ablation_df
            .set_index("Seed")
            .loc[seeds]
        )

        baseline_ce = (
            baseline["FinalCE"]
            .to_numpy(dtype=float)
        )

        ablation_ce = (
            ablation["FinalCE"]
            .to_numpy(dtype=float)
        )

        baseline_ppl = (
            baseline["FinalPPL"]
            .to_numpy(dtype=float)
        )

        ablation_ppl = (
            ablation["FinalPPL"]
            .to_numpy(dtype=float)
        )

        delta_ce = (
            ablation_ce
            - baseline_ce
        )

        delta_ppl = (
            ablation_ppl
            - baseline_ppl
        )

        mean_delta_ce = float(
            np.mean(delta_ce)
        )

        std_delta_ce = float(
            np.std(
                delta_ce,
                ddof=1,
            )
        )

        mean_delta_ppl = float(
            np.mean(delta_ppl)
        )

        std_delta_ppl = float(
            np.std(
                delta_ppl,
                ddof=1,
            )
        )

        paired_t_ce = stats.ttest_rel(
            ablation_ce,
            baseline_ce,
        )

        paired_t_ppl = stats.ttest_rel(
            ablation_ppl,
            baseline_ppl,
        )

        wilcoxon_ce, wilcoxon_p_ce = (
            self._wilcoxon(
                delta_ce
            )
        )

        wilcoxon_ppl, wilcoxon_p_ppl = (
            self._wilcoxon(
                delta_ppl
            )
        )

        permutation_p_ce = (
            self._paired_permutation_test(
                delta_ce
            )
        )

        permutation_p_ppl = (
            self._paired_permutation_test(
                delta_ppl
            )
        )

        cohens_d_ce = self._cohens_d(
            delta_ce
        )

        cohens_d_ppl = self._cohens_d(
            delta_ppl
        )

        ci_low_ce, ci_high_ce = (
            self._confidence_interval(
                delta_ce
            )
        )

        ci_low_ppl, ci_high_ppl = (
            self._confidence_interval(
                delta_ppl
            )
        )

        baseline_mean_ce = float(
            np.mean(baseline_ce)
        )

        baseline_std_ce = float(
            np.std(
                baseline_ce,
                ddof=1,
            )
        )

        ablation_mean_ce = float(
            np.mean(ablation_ce)
        )

        ablation_std_ce = float(
            np.std(
                ablation_ce,
                ddof=1,
            )
        )

        baseline_mean_ppl = float(
            np.mean(baseline_ppl)
        )

        baseline_std_ppl = float(
            np.std(
                baseline_ppl,
                ddof=1,
            )
        )

        ablation_mean_ppl = float(
            np.mean(ablation_ppl)
        )

        ablation_std_ppl = float(
            np.std(
                ablation_ppl,
                ddof=1,
            )
        )

        relative_change_ce_percent = (
            100.0
            * mean_delta_ce
            / baseline_mean_ce
        )

        relative_change_ppl_percent = (
            100.0
            * mean_delta_ppl
            / baseline_mean_ppl
        )

        significant_ce = (
            paired_t_ce.pvalue
            < self.alpha
        )

        significant_ppl = (
            paired_t_ppl.pvalue
            < self.alpha
        )

        direction_ce = (
            mean_delta_ce > 0.0
        )

        direction_ppl = (
            mean_delta_ppl > 0.0
        )

        robust_ce = (
            wilcoxon_p_ce < self.alpha
            or permutation_p_ce < self.alpha
        )

        robust_ppl = (
            wilcoxon_p_ppl < self.alpha
            or permutation_p_ppl < self.alpha
        )

        supports_hypothesis = (
            direction_ce
            and direction_ppl
            and significant_ce
            and significant_ppl
            and robust_ce
            and robust_ppl
        )

        if supports_hypothesis:

            ce_effect = (
                self._effect_interpretation(
                    cohens_d_ce
                )
            )

            ppl_effect = (
                self._effect_interpretation(
                    cohens_d_ppl
                )
            )

            note = (
                "Ablation worsened both validation "
                "CE and PPL. Paired t-tests and at "
                "least one non-parametric/randomization "
                "test support the observed direction. "
                f"CE effect={ce_effect}; "
                f"PPL effect={ppl_effect}."
            )

        elif (
            direction_ce
            and direction_ppl
            and (
                significant_ce
                or significant_ppl
            )
        ):

            note = (
                "Ablation directionally worsened "
                "validation performance, but the "
                "evidence is not uniformly significant "
                "across all configured tests."
            )

        elif (
            mean_delta_ce < 0.0
            and mean_delta_ppl < 0.0
        ):

            note = (
                "Ablation directionally improved "
                "validation performance. This argues "
                "against the hypothesis that the removed "
                "component is beneficial."
            )

        else:

            note = (
                "Evidence is mixed or inconclusive."
            )

        seed_results = []

        for seed in seeds:

            seed_results.append(
                {
                    "Seed": int(seed),
                    "BaselineCE": float(
                        baseline.loc[
                            seed,
                            "FinalCE",
                        ]
                    ),
                    "AblationCE": float(
                        ablation.loc[
                            seed,
                            "FinalCE",
                        ]
                    ),
                    "DeltaCE": float(
                        ablation.loc[
                            seed,
                            "FinalCE",
                        ]
                        - baseline.loc[
                            seed,
                            "FinalCE",
                        ]
                    ),
                    "BaselinePPL": float(
                        baseline.loc[
                            seed,
                            "FinalPPL",
                        ]
                    ),
                    "AblationPPL": float(
                        ablation.loc[
                            seed,
                            "FinalPPL",
                        ]
                    ),
                    "DeltaPPL": float(
                        ablation.loc[
                            seed,
                            "FinalPPL",
                        ]
                        - baseline.loc[
                            seed,
                            "FinalPPL",
                        ]
                    ),
                }
            )

        evidence = Evidence(
            experiment_id=experiment_id,
            delta_metric=mean_delta_ce,
            p_value=float(
                paired_t_ce.pvalue
            ),
            effect_size=cohens_d_ce,
            n_seeds=len(seeds),
            supports_hypothesis=(
                supports_hypothesis
            ),
            note=note,

            mean_delta_ce=mean_delta_ce,
            std_delta_ce=std_delta_ce,
            paired_t_ce=float(
                paired_t_ce.statistic
            ),
            paired_t_p_ce=float(
                paired_t_ce.pvalue
            ),
            wilcoxon_ce=wilcoxon_ce,
            wilcoxon_p_ce=wilcoxon_p_ce,
            permutation_p_ce=permutation_p_ce,

            mean_delta_ppl=mean_delta_ppl,
            std_delta_ppl=std_delta_ppl,
            paired_t_ppl=float(
                paired_t_ppl.statistic
            ),
            paired_t_p_ppl=float(
                paired_t_ppl.pvalue
            ),
            wilcoxon_ppl=wilcoxon_ppl,
            wilcoxon_p_ppl=wilcoxon_p_ppl,
            permutation_p_ppl=permutation_p_ppl,

            cohens_d_ce=cohens_d_ce,
            cohens_d_ppl=cohens_d_ppl,

            ci_low_ce=ci_low_ce,
            ci_high_ce=ci_high_ce,

            ci_low_ppl=ci_low_ppl,
            ci_high_ppl=ci_high_ppl,

            baseline_mean_ce=baseline_mean_ce,
            baseline_std_ce=baseline_std_ce,
            ablation_mean_ce=ablation_mean_ce,
            ablation_std_ce=ablation_std_ce,

            baseline_mean_ppl=baseline_mean_ppl,
            baseline_std_ppl=baseline_std_ppl,
            ablation_mean_ppl=ablation_mean_ppl,
            ablation_std_ppl=ablation_std_ppl,

            relative_change_ce_percent=(
                relative_change_ce_percent
            ),
            relative_change_ppl_percent=(
                relative_change_ppl_percent
            ),

            seed_results=seed_results,
        )

        evidence.validate()

        return evidence

    def compare_and_save(
        self,
        experiment_id: str,
        baseline_paths: List[str],
        ablation_paths: List[str],
        output_path: str,
    ) -> Evidence:

        evidence = self.compare(
            experiment_id=experiment_id,
            baseline_paths=baseline_paths,
            ablation_paths=ablation_paths,
        )

        path = Path(
            output_path
        )

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with path.open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                evidence.to_dict(),
                f,
                indent=2,
            )

        return evidence

    def build_comparison_table(
        self,
        evidence_list: List[Evidence],
    ) -> pd.DataFrame:

        rows = []

        for evidence in evidence_list:

            evidence.validate()

            rows.append(
                {
                    "Experiment": (
                        evidence.experiment_id
                    ),
                    "Seeds": evidence.n_seeds,

                    "Baseline CE": (
                        evidence.baseline_mean_ce
                    ),

                    "Ablation CE": (
                        evidence.ablation_mean_ce
                    ),

                    "Delta CE": (
                        evidence.mean_delta_ce
                    ),

                    "CE Change %": (
                        evidence.relative_change_ce_percent
                    ),

                    "CE p-value": (
                        evidence.paired_t_p_ce
                    ),

                    "CE Wilcoxon p": (
                        evidence.wilcoxon_p_ce
                    ),

                    "CE Permutation p": (
                        evidence.permutation_p_ce
                    ),

                    "CE Cohen d": (
                        evidence.cohens_d_ce
                    ),

                    "CE 95% CI Low": (
                        evidence.ci_low_ce
                    ),

                    "CE 95% CI High": (
                        evidence.ci_high_ce
                    ),

                    "Baseline PPL": (
                        evidence.baseline_mean_ppl
                    ),

                    "Ablation PPL": (
                        evidence.ablation_mean_ppl
                    ),

                    "Delta PPL": (
                        evidence.mean_delta_ppl
                    ),

                    "PPL Change %": (
                        evidence.relative_change_ppl_percent
                    ),

                    "PPL p-value": (
                        evidence.paired_t_p_ppl
                    ),

                    "PPL Wilcoxon p": (
                        evidence.wilcoxon_p_ppl
                    ),

                    "PPL Permutation p": (
                        evidence.permutation_p_ppl
                    ),

                    "PPL Cohen d": (
                        evidence.cohens_d_ppl
                    ),

                    "PPL 95% CI Low": (
                        evidence.ci_low_ppl
                    ),

                    "PPL 95% CI High": (
                        evidence.ci_high_ppl
                    ),

                    "Supports": (
                        evidence.supports_hypothesis
                    ),

                    "Note": evidence.note,
                }
            )

        return pd.DataFrame(rows)

    def save_comparison_table(
        self,
        evidence_list: List[Evidence],
        output_csv: str,
    ) -> pd.DataFrame:

        table = self.build_comparison_table(
            evidence_list
        )

        path = Path(
            output_csv
        )

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        table.to_csv(
            path,
            index=False,
        )

        return table
