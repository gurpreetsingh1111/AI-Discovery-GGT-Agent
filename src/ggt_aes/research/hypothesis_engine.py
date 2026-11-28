# Auditable, pre-registered Bayesian hypothesis engine (v2)
# (extracted from notebook cell 40; logic unchanged)
"""
Auditable, pre-registered Bayesian hypothesis engine (v2).

Statistical model (per hypothesis):
  * Each experiment = one study: paired per-seed effects (positive = supports the hypothesis).
  * Studies are pooled with DerSimonian-Laird random effects (heterogeneity tau^2, I^2 reported).
    Same experiment_id is REPLACED, never double counted (no pseudo-replication).
  * Small-n correction: standard error inflated by t_{.975,df}/z_{.975}.
  * Skeptical Normal prior on the true effect mu ~ N(0, prior_sd^2); conjugate Normal posterior.
  * Decisions use a pre-registered minimum meaningful effect (delta):
        supported     : P(mu > delta | data) >= support threshold  AND  one-sided paired p < alpha
        not_supported : P(mu > delta | data) <= rejection threshold   (a meaningful benefit is ruled out)
        inconclusive  : everything else  (a non-significant result is NOT evidence against)
  * Family-wise error control across ALL registered hypotheses: Holm (see adjudicate()).
  * Pre-registration hash detects any later edit of thresholds / delta / direction.
Backward compatible: alpha, beta, posterior_probability, uncertainty, status, evidence,
n_observations(), summary(), update(), default_hypotheses() keep working.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from statistics import NormalDist
from typing import Any, Dict, Iterable, List, Optional, Sequence
import hashlib
import json
import math

try:
    from scipy import stats as _sps
except Exception:  # scipy optional; falls back to normal approximations
    _sps = None

VALID_STATUSES = {"untested", "testing", "supported", "not_supported", "inconclusive"}
MIN_SEEDS_FOR_DECISION = 3
_N = NormalDist()


def _t_cdf(x, df):
    return float(_sps.t.cdf(x, df)) if _sps else _N.cdf(x)


def _t_ppf(q, df):
    return float(_sps.t.ppf(q, df)) if _sps else _N.inv_cdf(q)


def _binary_entropy(p: float) -> float:
    p = min(max(p, 1e-12), 1 - 1e-12)
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


@dataclass(frozen=True)
class Evidence:
    experiment_id: str
    metric_name: str
    baseline_value: float
    observed_value: float
    delta: float
    p_value: Optional[float]
    effect_size: Optional[float]
    n_seeds: int
    supports_hypothesis: bool
    confidence: float
    note: str = ""
    std_delta: Optional[float] = None

    def validate(self) -> None:
        if not isinstance(self.experiment_id, str) or not self.experiment_id.strip():
            raise ValueError("experiment_id must be a non-empty string.")
        if not isinstance(self.metric_name, str):
            raise ValueError("metric_name must be a string.")
        for name, v in {"baseline_value": self.baseline_value, "observed_value": self.observed_value,
                        "delta": self.delta, "confidence": self.confidence}.items():
            if not math.isfinite(v):
                raise ValueError(f"{name} must be finite.")
        if self.p_value is not None and not (math.isfinite(self.p_value) and 0.0 <= self.p_value <= 1.0):
            raise ValueError("p_value must be finite and in [0, 1].")
        if self.effect_size is not None and not math.isfinite(self.effect_size):
            raise ValueError("effect_size must be finite.")
        if not isinstance(self.n_seeds, int) or self.n_seeds < 1:
            raise ValueError("n_seeds must be an integer >= 1.")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be in [0, 1].")


@dataclass
class PairedEvidence:
    """Generic paired evidence. effect = mean(worse - better): positive supports 'better is better'."""
    experiment_id: str
    effect_mean: float
    effect_sd: float
    n_seeds: int                      # number of independent replicates (seeds OR datasets)
    p_value: float
    supports_hypothesis: bool
    note: str = ""


def paired_effect_evidence(experiment_id: str, worse: Sequence[float], better: Sequence[float], note: str = "") -> PairedEvidence:
    d = [float(w) - float(b) for w, b in zip(worse, better)]
    n = len(d)
    if n < 2:
        raise ValueError("Need at least 2 paired replicates.")
    mean = sum(d) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1))
    p = 1.0 - _t_cdf(mean / (sd / math.sqrt(n)), n - 1) if sd > 0 else (0.0 if mean > 0 else 1.0)
    return PairedEvidence(experiment_id, mean, sd, n, p, bool(mean > 0 and p < 0.05), note)


def contrast_evidence(experiment_id: str, cells: Dict[str, Sequence[float]], weights: Dict[str, float], note: str = "") -> PairedEvidence:
    """Interaction (difference-in-differences) evidence, e.g. synergy of two regularisers:
       cells={'no_both':ce,'no_a':ce,'no_b':ce,'full':ce}, weights={'no_both':1,'no_a':-1,'no_b':-1,'full':1}"""
    n = len(next(iter(cells.values())))
    per_seed = [sum(weights[c] * float(cells[c][i]) for c in weights) for i in range(n)]
    return paired_effect_evidence(experiment_id, per_seed, [0.0] * n, note)


def required_seeds(effect: float, sd_diff: float, alpha: float = 0.05, power: float = 0.8, max_n: int = 500) -> int:
    """Smallest n for a one-sided paired t-test to detect `effect` with given power."""
    for n in range(3, max_n + 1):
        t_a = _t_ppf(1 - alpha, n - 1)
        ncp = effect * math.sqrt(n) / sd_diff
        pw = float(_sps.nct.sf(t_a, n - 1, ncp)) if _sps else 1 - _N.cdf(t_a - ncp)
        if pw >= power:
            return n
    return max_n


def _num(x) -> Optional[float]:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def extract_study(e) -> Optional[Dict[str, Any]]:
    """Evidence object (any of the notebook's formats) -> {y, sd, n, route}. Positive y supports."""
    n = int(_num(getattr(e, "n_seeds", 0)) or 0)
    if n < 2:
        return None
    m, s = _num(getattr(e, "effect_mean", None)), _num(getattr(e, "effect_sd", None))
    if m is not None and s is not None and s > 0:
        return dict(y=m, sd=s, n=n, route="generic_effect")
    s = _num(getattr(e, "std_delta_ce", None))
    m = _num(getattr(e, "mean_delta_ce", None))
    if m is not None and s is not None and s > 0:
        return dict(y=m, sd=s, n=n, route="delta_CE(log-PPL)")
    s = _num(getattr(e, "std_delta_ppl", None))
    m = _num(getattr(e, "mean_delta_ppl", None))
    b = _num(getattr(e, "baseline_mean_ppl", None))
    if m is not None and s is not None and s > 0 and b and b > 0:
        return dict(y=m / b, sd=s / b, n=n, route="relative_PPL")
    p = _num(getattr(e, "p_value", None))
    if p is None:
        p = _num(getattr(e, "paired_t_p_ce", None))
    y = next((v for v in (_num(getattr(e, k, None)) for k in ("mean_delta_ce", "delta_metric", "delta")) if v), None)
    if y is not None and p is not None and 0.0 < p < 1.0:       # recover SE from a two-sided p-value
        se = abs(y) / max(_t_ppf(1 - p / 2, n - 1), 1e-9)
        return dict(y=y, sd=se * math.sqrt(n), n=n, route="from_p_value")
    return None


def pool_studies(studies: List[Dict[str, Any]]) -> Dict[str, float]:
    k = len(studies)
    v = [max(s["sd"] ** 2 / s["n"], 1e-12) for s in studies]
    y = [s["y"] for s in studies]
    w = [1.0 / x for x in v]
    sw = sum(w)
    mu_f = sum(a * b for a, b in zip(w, y)) / sw
    q = sum(a * (b - mu_f) ** 2 for a, b in zip(w, y))
    c = sw - sum(a * a for a in w) / sw
    tau2 = max(0.0, (q - (k - 1)) / c) if k > 1 and c > 0 else 0.0
    ws = [1.0 / (a + tau2) for a in v]
    sws = sum(ws)
    mu = sum(a * b for a, b in zip(ws, y)) / sws
    se_raw = math.sqrt(1.0 / sws)
    df = sum(s["n"] - 1 for s in studies) if tau2 == 0 else max(1, k - 1)
    infl = _t_ppf(0.975, df) / _N.inv_cdf(0.975)
    return dict(mu=mu, se_raw=se_raw, se=se_raw * infl, tau2=tau2, I2=(max(0.0, (q - (k - 1)) / q) if q > 0 and k > 1 else 0.0),
                k=k, n_total=sum(s["n"] for s in studies), df=df)


def bayes_posterior(pool: Dict[str, float], delta: float, prior_sd: float) -> Dict[str, float]:
    prec = 1.0 / prior_sd ** 2 + 1.0 / pool["se"] ** 2
    m = (pool["mu"] / pool["se"] ** 2) / prec
    s = 1.0 / math.sqrt(prec)
    p_benefit = 1.0 - _N.cdf((delta - m) / s)
    p_harm = _N.cdf((-delta - m) / s)
    t = pool["mu"] / pool["se_raw"]
    return dict(post_mean=m, post_sd=s, ci95=(m - 1.96 * s, m + 1.96 * s), p_benefit=p_benefit, p_harm=p_harm,
                p_rope=max(0.0, 1.0 - p_benefit - p_harm), pooled_effect=pool["mu"], pooled_se=pool["se"],
                p_one_sided=1.0 - _t_cdf(t, pool["df"]), tau2=pool["tau2"], I2=pool["I2"], k=pool["k"], n_total=pool["n_total"])


@dataclass
class Hypothesis:
    hypothesis_id: str
    description: str
    metric: str
    expected_direction: str
    status: str = "untested"
    alpha: float = 1.0                       # Beta pseudo-counts kept for compatibility (EIG / persistence);
    beta: float = 1.0                        # posterior_probability == P(mu > delta | data) after evidence
    evidence: List[Any] = field(default_factory=list)
    support_probability_threshold: float = 0.95
    rejection_probability_threshold: float = 0.05
    significance_threshold: float = 0.05
    min_effect: float = 0.01                 # pre-registered minimum meaningful effect (same units as the evidence effect)
    prior_sd: Optional[float] = None         # skeptical prior scale; default 2 x min_effect
    n_seeds_planned: int = 5
    kind: str = "main_effect"                # main_effect | interaction | selection
    registered_hash: str = field(default="", init=False)
    registered_at: str = field(default="", init=False)
    posterior: Dict[str, Any] = field(default_factory=dict)
    holm_p: Optional[float] = None
    final_status: str = "untested"

    def __post_init__(self):
        if self.prior_sd is None:
            self.prior_sd = 2.0 * self.min_effect
        self.validate()
        self.registered_hash = self._spec_hash()
        self.registered_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    def validate(self) -> None:
        if not self.hypothesis_id.strip():
            raise ValueError("hypothesis_id cannot be empty.")
        if not self.description.strip():
            raise ValueError("description cannot be empty.")
        if not self.metric.strip():
            raise ValueError("metric cannot be empty.")
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {self.status}")
        if self.alpha <= 0 or self.beta <= 0:
            raise ValueError("alpha and beta must be > 0.")
        if not 0.5 < self.support_probability_threshold < 1.0:
            raise ValueError("Invalid support probability threshold.")
        if not 0.0 < self.rejection_probability_threshold < 0.5:
            raise ValueError("Invalid rejection probability threshold.")
        if not 0.0 < self.significance_threshold < 1.0:
            raise ValueError("Invalid significance threshold.")
        if self.min_effect <= 0 or self.prior_sd <= 0:
            raise ValueError("min_effect and prior_sd must be > 0.")

    # ---- pre-registration -------------------------------------------------
    def _spec(self) -> Dict[str, Any]:
        return dict(id=self.hypothesis_id, description=self.description, metric=self.metric, direction=self.expected_direction,
                    min_effect=self.min_effect, prior_sd=self.prior_sd, support=self.support_probability_threshold,
                    reject=self.rejection_probability_threshold, alpha=self.significance_threshold, n_planned=self.n_seeds_planned)

    def _spec_hash(self) -> str:
        return hashlib.sha256(json.dumps(self._spec(), sort_keys=True).encode()).hexdigest()[:16]

    def prereg_intact(self) -> bool:
        return self._spec_hash() == self.registered_hash

    # ---- compatibility properties ----------------------------------------
    @property
    def posterior_probability(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def uncertainty(self) -> float:
        return _binary_entropy(self.posterior_probability)     # 1.0 when untested (p = 0.5), -> 0 when decided

    def n_observations(self) -> int:
        return len(self.evidence)

    # ---- inference ---------------------------------------------------------
    def update(self, evidence) -> None:
        if callable(getattr(evidence, "validate", None)):   # (cell 27 redefines the name `Evidence`; duck-type, don't isinstance)
            evidence.validate()
        eid = getattr(evidence, "experiment_id", None)
        if eid is not None:     # same experiment is replaced, never double counted
            self.evidence = [x for x in self.evidence if getattr(x, "experiment_id", None) != eid]
        self.evidence.append(evidence)
        self.recompute()

    def recompute(self) -> None:
        if not self.evidence:
            self.status, self.final_status, self.posterior = "untested", "untested", {}
            return
        studies = [s for s in (extract_study(e) for e in self.evidence) if s]
        if not studies:
            self.status, self.final_status = "inconclusive", "inconclusive"
            self.posterior = {"note": "evidence unusable (needs n_seeds>=2 and effect/SD or p-value)"}
            return
        post = bayes_posterior(pool_studies(studies), self.min_effect, self.prior_sd)
        post["unusable_evidence"] = len(self.evidence) - len(studies)
        self.posterior = post
        p = min(max(post["p_benefit"], 0.01), 0.99)
        total = 2.0 + post["n_total"]
        self.alpha, self.beta = total * p, total * (1.0 - p)
        if post["n_total"] < MIN_SEEDS_FOR_DECISION:
            self.status = "inconclusive"
        elif post["p_benefit"] >= self.support_probability_threshold and post["p_one_sided"] < self.significance_threshold:
            self.status = "supported"
        elif post["p_benefit"] <= self.rejection_probability_threshold:
            self.status = "not_supported"
        else:
            self.status = "inconclusive"
        self.final_status = "pending_family_correction" if self.status == "supported" else self.status

    def summary(self) -> str:
        post = self.posterior or {}
        lines = [f"{self.hypothesis_id}: {self.description}",
                 f"  metric={self.metric} | min_effect={self.min_effect} | kind={self.kind}",
                 f"  P(effect > min_effect | data)={self.posterior_probability:.4f} | uncertainty={self.uncertainty:.4f}",
                 f"  status={self.status} | final(family-corrected)={self.final_status} | experiments={self.n_observations()}"]
        if "pooled_effect" in post:
            lo, hi = post["ci95"]
            lines.append(f"  pooled effect={post['pooled_effect']:.5f} (se {post['pooled_se']:.5f}) | 95% CrI [{lo:.5f}, {hi:.5f}] | "
                         f"P(ROPE)={post['p_rope']:.3f} P(harm)={post['p_harm']:.3f}")
            lines.append(f"  one-sided p={post['p_one_sided']:.4g}" + (f" | Holm p={self.holm_p:.4g}" if self.holm_p is not None else "") +
                         f" | I2={post['I2']:.2f} | n={post['n_total']}")
        lines.append(f"  pre-registration: {'intact' if self.prereg_intact() else 'MODIFIED AFTER REGISTRATION'} [{self.registered_hash}]")
        return "\n".join(lines)


def adjudicate(hypotheses, alpha: float = 0.05) -> Dict[str, Dict[str, Any]]:
    """Holm step-down over the WHOLE registered family (untested hypotheses count with p=1)."""
    hs = list(hypotheses.values()) if isinstance(hypotheses, dict) else list(hypotheses)
    ps = [float(h.posterior.get("p_one_sided", 1.0)) if h.posterior else 1.0 for h in hs]
    m, adj, running = len(hs), [1.0] * len(hs), 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda j: ps[j])):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    out = {}
    for h, a, p in zip(hs, adj, ps):
        h.holm_p = a
        h.final_status = (("supported" if a < alpha else "supported_uncorrected") if h.status == "supported" else h.status)
        out[h.hypothesis_id] = dict(status=h.status, final_status=h.final_status, p_one_sided=p, holm_p=a,
                                    p_benefit=h.posterior.get("p_benefit") if h.posterior else None)
    return out


def default_hypotheses() -> List[Hypothesis]:
    """Ablation hypotheses. Evidence effect = (ablated - full) in val CE (nats, ~log-PPL); positive supports."""
    mk = lambda i, d, **kw: Hypothesis(hypothesis_id=i, description=d, metric="ValPPL", expected_direction="lower_is_better", **kw)
    return [
        mk("H1_yang_mills", "Yang-Mills regularization improves held-out validation cross-entropy: removing it raises CE by at least the minimum meaningful effect."),
        mk("H2_gate", "The gauge-transport gate in attention improves held-out validation cross-entropy: removing it raises CE by at least the minimum meaningful effect."),
        mk("H3_curvature", "Ricci-curvature regularization improves held-out validation cross-entropy: removing it raises CE by at least the minimum meaningful effect."),
        mk("H4_ym_curvature_interaction", "Yang-Mills and curvature regularization are synergistic: the harm of removing both exceeds the sum of removing each alone (difference-in-differences contrast, needs all four cells).", kind="interaction"),
        mk("H5_geodesic", "The geodesic-distance term in attention improves held-out validation cross-entropy. Parameter count is unchanged by the ablation (only the score computation changes), so a gain is not a capacity effect."),
    ]


def selection_hypotheses() -> List[Hypothesis]:
    """The project's central claim: does GGT guidance improve experiment selection? Effect = regret(control) - regret(treatment),
    paired over held-out datasets (n = number of datasets); positive = treatment better."""
    mk = lambda i, d: Hypothesis(hypothesis_id=i, description=d, metric="SelectionRegret", expected_direction="lower_is_better",
                                 min_effect=0.01, n_seeds_planned=200, kind="selection")
    return [
        mk("S1_ggt_beats_eig", "EIG + frozen-GGT guidance has lower selection regret than EIG alone on held-out datasets."),
        mk("S2_ggt_beats_random_init", "Frozen TRAINED GGT guidance has lower regret than a random-initialised GGT of identical architecture."),
        mk("S3_ggt_beats_simple_embedding", "Frozen TRAINED GGT guidance has lower regret than a hashed bag-of-words embedding with the same learned head."),
    ]


def all_hypotheses() -> List[Hypothesis]:
    return default_hypotheses() + selection_hypotheses()


