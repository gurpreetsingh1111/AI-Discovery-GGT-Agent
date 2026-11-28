# Bootstrap CI + Benjamini-Hochberg (patches StatisticalEvidenceEngine)
# (extracted from notebook cell 33; logic unchanged)
"""
statistical_upgrades.py -- ADD AS A NEW CELL, after your
experiments/statistical_evidence.py cell (needs StatisticalEvidenceEngine
and Evidence to already exist).

Your StatisticalEvidenceEngine already has paired t-test, Wilcoxon,
permutation test, Cohen's d, and normal-approximation 95% CI -- genuinely
more thorough than the document's checklist asks for on most items. The two
real gaps against doc point 5 are:
  - Bootstrap CI (doesn't assume the delta is normally distributed --
    useful with n_seeds as small as yours, where the CLT assumption behind
    the existing CI is shakiest).
  - Multiple-testing correction (once you're testing H1-H5 in the same
    research cycle, a 0.05 significance threshold on each individually
    means a much higher chance that AT LEAST ONE looks "significant" by
    chance alone -- this is exactly why a rejected/supported call on a
    single hypothesis, taken in isolation, can be misleading).

Both are added as new methods on StatisticalEvidenceEngine; nothing in the
existing compare()/build_comparison_table() pipeline is modified.
"""

from .statistical_evidence import Evidence, StatisticalEvidenceEngine


import numpy as np
from typing import List, Dict, Any


def _bootstrap_ci(self: "StatisticalEvidenceEngine", deltas: List[float],
                   n_resamples: int = 10000, ci: float = 0.95, seed: int = 0) -> Dict[str, float]:
    """Percentile bootstrap CI on the mean delta. With n_seeds typically
    3-5, this doesn't magically add information the normal-approximation CI
    didn't have -- but it doesn't assume normality either, so comparing the
    two CIs is a useful sanity check: if they disagree a lot, the normal
    approximation was probably a poor fit for this small a sample."""
    deltas = np.asarray(deltas, dtype=float)
    if len(deltas) < 2:
        raise ValueError("Need at least 2 seeds to bootstrap a CI.")
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    n = len(deltas)
    for i in range(n_resamples):
        sample = deltas[rng.integers(0, n, size=n)]
        means[i] = sample.mean()
    alpha = (1 - ci) / 2
    lo, hi = np.quantile(means, [alpha, 1 - alpha])
    return {"bootstrap_ci_low": float(lo), "bootstrap_ci_high": float(hi),
            "bootstrap_mean": float(means.mean()), "n_resamples": n_resamples}


def _benjamini_hochberg(self: "StatisticalEvidenceEngine", p_values: Dict[str, float],
                         fdr: float = 0.05) -> Dict[str, Dict[str, Any]]:
    """Benjamini-Hochberg FDR correction across a batch of hypothesis tests
    run in the same research cycle (e.g. all of H1..H5 tested this round).

    p_values: {hypothesis_id: p_value}. Returns, per hypothesis_id, the
    original p-value, the BH-adjusted threshold it was compared against, and
    whether it survives correction -- i.e. whether it's still worth calling
    'significant' once you account for testing multiple hypotheses at once,
    not just each one alone.
    """
    if not p_values:
        return {}
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    results: Dict[str, Dict[str, Any]] = {}

    # standard BH procedure: find the largest k such that p_(k) <= (k/m)*fdr,
    # reject all hypotheses with rank <= k.
    largest_k = 0
    for rank, (hid, p) in enumerate(items, start=1):
        threshold = (rank / m) * fdr
        if p <= threshold:
            largest_k = rank

    for rank, (hid, p) in enumerate(items, start=1):
        threshold = (rank / m) * fdr
        results[hid] = {
            "p_value": p, "rank": rank, "bh_threshold": threshold,
            "significant_after_correction": rank <= largest_k,
        }
    return results


def _compare_with_upgrades(self: "StatisticalEvidenceEngine", experiment_id: str,
                            baseline_paths: List[str], ablation_paths: List[str]) -> "Evidence":
    """Same as compare(), plus bootstrap CI attached as extra attributes on
    the returned Evidence object (set dynamically -- Evidence's declared
    fields are untouched, so anything reading the original fields still
    works exactly as before)."""
    evidence = self.compare(experiment_id, baseline_paths, ablation_paths)
    if evidence.seed_results:
        deltas_ce = [r.get("DeltaCE") for r in evidence.seed_results if r.get("DeltaCE") is not None]
        if len(deltas_ce) >= 2:
            boot = self.bootstrap_ci(deltas_ce)
            evidence.bootstrap_ci_low_ce = boot["bootstrap_ci_low"]
            evidence.bootstrap_ci_high_ce = boot["bootstrap_ci_high"]
    return evidence


StatisticalEvidenceEngine.bootstrap_ci = _bootstrap_ci
StatisticalEvidenceEngine.benjamini_hochberg = _benjamini_hochberg
StatisticalEvidenceEngine.compare_with_upgrades = _compare_with_upgrades

