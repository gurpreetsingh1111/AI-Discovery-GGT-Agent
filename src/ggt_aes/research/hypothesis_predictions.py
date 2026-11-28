# Falsifiable predictions + follow-up proposals (patches Hypothesis)
# (extracted from notebook cell 19; logic unchanged)
"""
hypothesis_predictions.py -- ADD AS A NEW CELL, right after your
hypothesis_engine.py cell (so `Hypothesis` already exists).

Implements doc points 1 and 3:
  1. "Agent ko sirf hypothesis select nahi, ek explicit, falsifiable
      prediction banani chahiye before running the experiment."
  3. "Negative result bhi ek research result hai" -- on rejection/
     inconclusive, propose a concrete follow-up hypothesis instead of
     just recording failure and stopping.

Nothing here replaces hypothesis_engine.py -- it ADDS a Prediction
dataclass and three methods onto the existing Hypothesis class via
monkey-patching (`Hypothesis.set_prediction = ...`), which is safe because
Python classes are open for extension after definition. Your original cell
is untouched.
"""

from .hypothesis_engine import Hypothesis


from dataclasses import dataclass, field
from typing import Optional, List
import math


@dataclass
class Prediction:
    """A specific, falsifiable prediction made BEFORE an experiment runs --
    not the vague 'expected_direction' string already on Hypothesis, but a
    numeric claim that can be scored as right or wrong afterward."""
    experiment_id: str
    predicted_delta: float          # e.g. -0.02 = "removing this should worsen CE by ~0.02"
    predicted_direction: str        # "increase" | "decrease" | "no_change"
    rationale: str
    made_at: float = field(default_factory=lambda: __import__("time").time())
    observed_delta: Optional[float] = None
    was_correct_direction: Optional[bool] = None
    magnitude_error: Optional[float] = None

    def resolve(self, observed_delta: float) -> None:
        """Call once the experiment's actual delta is known."""
        self.observed_delta = observed_delta
        predicted_sign = 1 if self.predicted_delta > 0 else (-1 if self.predicted_delta < 0 else 0)
        observed_sign = 1 if observed_delta > 0 else (-1 if observed_delta < 0 else 0)
        self.was_correct_direction = (predicted_sign == observed_sign) if predicted_sign != 0 else None
        self.magnitude_error = abs(observed_delta - self.predicted_delta)


def _set_prediction(self: "Hypothesis", experiment_id: str, predicted_delta: float,
                     rationale: str) -> Prediction:
    """H1: Yang-Mills component improves representation stability.
    Current evidence: weak.
    -> set_prediction('E7', predicted_delta=-0.02,
                       rationale='If H1 true, removing YM should raise CE (delta>0); '
                                 'predicting +0.02 based on H1 prior effect sizes so far.')
    Stored on the hypothesis so calibration (how often its predictions were
    right) can be tracked over the whole research run, not just per-experiment."""
    direction = "increase" if predicted_delta > 0 else ("decrease" if predicted_delta < 0 else "no_change")
    pred = Prediction(experiment_id=experiment_id, predicted_delta=predicted_delta,
                       predicted_direction=direction, rationale=rationale)
    if not hasattr(self, "_predictions"):
        self._predictions: List[Prediction] = []
    self._predictions.append(pred)
    return pred


def _resolve_prediction(self: "Hypothesis", experiment_id: str, observed_delta: float) -> Optional[Prediction]:
    """Call after the experiment's Evidence comes back. Finds the matching
    open prediction and scores it."""
    for pred in getattr(self, "_predictions", []):
        if pred.experiment_id == experiment_id and pred.observed_delta is None:
            pred.resolve(observed_delta)
            return pred
    return None


def _calibration(self: "Hypothesis") -> dict:
    """How good has this hypothesis's prediction-making been? A hypothesis
    that's frequently right about direction is one whose model of the
    underlying mechanism is probably closer to correct -- distinct from (and
    a useful cross-check on) the posterior probability itself."""
    resolved = [p for p in getattr(self, "_predictions", []) if p.observed_delta is not None]
    if not resolved:
        return {"n_predictions": 0, "n_resolved": 0, "direction_accuracy": None, "mean_magnitude_error": None}
    correct = [p for p in resolved if p.was_correct_direction]
    return {
        "n_predictions": len(getattr(self, "_predictions", [])),
        "n_resolved": len(resolved),
        "direction_accuracy": len(correct) / len(resolved),
        "mean_magnitude_error": sum(p.magnitude_error for p in resolved) / len(resolved),
    }


# Deterministic, rule-based follow-up suggestions -- NOT a language model.
# Keyed on the pattern the document itself gives as an example ("test
# whether curvature helps only at larger sequence length"): when a
# hypothesis is rejected/inconclusive, the most useful next move is usually
# to check whether a plausible confound (sequence length, dataset domain,
# step count, seed count) explains the null result, before abandoning the
# hypothesis outright.
_FOLLOWUP_RULES = [
    ("sequence length", "Test whether {desc} holds only at larger sequence length "
                          "(current runs may be too short to expose the effect)."),
    ("training steps",   "Re-run with more training steps -- {desc} may need longer "
                          "optimization to manifest measurably."),
    ("seed count",       "Increase seed count for {hid} -- current evidence may be "
                          "underpowered (small N), not truly null."),
    ("interaction",      "Test {hid} in combination with other components -- the effect "
                          "may only appear as an interaction, not in isolation."),
]


def _propose_followup(self: "Hypothesis") -> Optional[dict]:
    """Only fires for a hypothesis that's actually been tested and come back
    not_supported or inconclusive -- a supported/untested hypothesis has
    nothing to follow up on yet."""
    if self.status not in ("not_supported", "inconclusive"):
        return None
    calibration = self.calibration()
    # Pick the rule cyclically based on how many experiments already tried,
    # so repeated follow-ups on the same hypothesis don't suggest the exact
    # same thing twice in a row.
    rule_idx = self.n_observations() % len(_FOLLOWUP_RULES)
    axis, template = _FOLLOWUP_RULES[rule_idx]
    return {
        "hypothesis_id": self.hypothesis_id,
        "current_status": self.status,
        "suggested_axis": axis,
        "suggestion": template.format(desc=self.description.rstrip("."), hid=self.hypothesis_id),
        "calibration": calibration,
    }


Hypothesis.set_prediction = _set_prediction
Hypothesis.resolve_prediction = _resolve_prediction
Hypothesis.calibration = _calibration
Hypothesis.propose_followup = _propose_followup

