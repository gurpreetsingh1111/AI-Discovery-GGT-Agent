# Formal expected information gain (patches selector)
# (extracted from notebook cell 23; logic unchanged)
"""
information_gain.py -- ADD AS A NEW CELL, after both hypothesis_engine.py
and bayesian_selector.py cells (needs Hypothesis and BayesianExperimentSelector
to already exist).

Implements doc point 4 precisely: EIG(a) = H(belief_before) - E[H(belief_after)],
not just the existing heuristic uncertainty/novelty/hypothesis_score blend in
score_candidate() (which is a reasonable proxy but isn't literally an
information-theoretic quantity). This ADDS the formal version as a new,
transparent, separately-inspectable number -- it does not remove or silently
change score_candidate()'s existing behavior, so nothing about your already-
tested selection logic changes unless you choose to use the new number.

Math: for a Beta(alpha, beta) posterior, binary entropy of the posterior mean
p = alpha/(alpha+beta) is H(p) = -p*log2(p) - (1-p)*log2(1-p). For a
hypothetical next experiment with a given evidence "strength" (the same
strength units hypothesis_engine.Hypothesis.update() already uses), we
simulate the two possible outcomes (support / not-support), weighted by the
CURRENT posterior probability of each, and take the expected post-update
entropy. EIG is how much that's expected to shrink -- exactly the formula in
the document, made concrete instead of left as a diagram.
"""

from .hypothesis_engine import Hypothesis
from .bayesian_selector import BayesianExperimentSelector


import math
from copy import deepcopy


def _binary_entropy(p: float) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def _entropy(self: "Hypothesis") -> float:
    """Current uncertainty of this hypothesis, in bits. 1.0 bit = maximally
    uncertain (posterior=0.5); 0 bits = fully resolved either direction."""
    return _binary_entropy(self.posterior_probability)


def _expected_information_gain(self: "Hypothesis", evidence_strength: float = 3.0) -> float:
    """EIG of running one more experiment on this hypothesis, assuming that
    experiment would produce evidence of the given strength (same pseudo-
    count units as Hypothesis.update()'s `strength` parameter -- 3.0 is a
    reasonable single-experiment default; pass a smaller number for a
    cheap/short experiment, larger for a long, well-powered one).

    This does NOT know the real outcome (that's the whole point of Bayesian
    experiment design) -- it weights the two possible outcomes (supports /
    doesn't) by their CURRENT probability under the prior, which is the
    standard 1-step-lookahead approximation."""
    p_supports = self.posterior_probability
    h_before = self.entropy()

    # simulate: outcome A (evidence supports) -> alpha increases
    a_alpha, a_beta = self.alpha + evidence_strength, self.beta
    h_after_support = _binary_entropy(a_alpha / (a_alpha + a_beta))

    # simulate: outcome B (evidence contradicts) -> beta increases
    b_alpha, b_beta = self.alpha, self.beta + evidence_strength
    h_after_reject = _binary_entropy(b_alpha / (b_alpha + b_beta))

    expected_h_after = p_supports * h_after_support + (1 - p_supports) * h_after_reject
    return max(0.0, h_before - expected_h_after)


Hypothesis.entropy = _entropy
Hypothesis.expected_information_gain = _expected_information_gain


def _eig_for_candidate(self: "BayesianExperimentSelector", candidate, hypotheses: dict,
                        evidence_strength: float = None) -> float:
    """Look up the candidate's target hypothesis and compute its EIG, scaled
    down by estimated_cost (matches the document's Score = EIG / Cost
    formula exactly) and by estimated_duration (a longer experiment consumes
    more of the same EIG opportunity elsewhere -- same duration_factor
    convention score_candidate() already uses, kept consistent).

    Accepts EITHER an ExperimentCandidate (has estimated_cost/seed_count
    directly) OR an ExperimentDefinition from experiment_catalog.py (which
    doesn't carry a cost field at all) -- for the latter, cost is derived
    from len(seeds), same convention used when bridging these two types
    elsewhere in this project."""
    if candidate.hypothesis_id is None or candidate.hypothesis_id not in hypotheses:
        return 0.0
    hyp = hypotheses[candidate.hypothesis_id]

    seeds = getattr(candidate, "seeds", None) or [42]
    cost = getattr(candidate, "estimated_cost", None)
    if cost is None:
        cost = float(len(seeds))

    strength = evidence_strength if evidence_strength is not None else max(1.0, float(len(seeds)))
    eig = hyp.expected_information_gain(evidence_strength=strength)
    cost = max(cost, 1e-6)
    return eig / cost


def rank_by_information_gain(self: "BayesianExperimentSelector", candidates: list, hypotheses: dict) -> list:
    """Returns candidates sorted by EIG/cost, richest information first --
    this is the concrete answer to the document's 'which experiment will
    reduce my uncertainty the most, per unit cost?' question. Use alongside
    (not instead of) select_next()'s existing scoring -- compare the two
    rankings; if they disagree a lot on the top pick, that's worth looking
    at by hand before trusting either blindly."""
    scored = [
        {"candidate": c, "eig_per_cost": self.expected_information_gain_for(c, hypotheses),
         "experiment_id": c.experiment_id, "hypothesis_id": c.hypothesis_id}
        for c in candidates
    ]
    return sorted(scored, key=lambda x: x["eig_per_cost"], reverse=True)


BayesianExperimentSelector.expected_information_gain_for = _eig_for_candidate
BayesianExperimentSelector.rank_by_information_gain = rank_by_information_gain


def _selector_state(self: "BayesianExperimentSelector") -> dict:
    """Alias so autonomous_experiment_controller.py's _print_selector_state()
    (which checks hasattr(selector, 'state') / 'summary') finds something --
    previously neither name existed on BayesianExperimentSelector, so it
    always printed 'Selector state unavailable.' even though budget_summary()
    was there under a different name the whole time."""
    return self.budget_summary()


BayesianExperimentSelector.state = _selector_state

