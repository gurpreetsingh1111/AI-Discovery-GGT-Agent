# Deterministic rule-based narrative generator (no LLM)
# (extracted from notebook cell 35; logic unchanged)
"""
narrative_report.py -- ADD AS A NEW CELL, after statistical_upgrades.py
(needs Hypothesis, and the numeric fields an Evidence/ComparisonResult
object carries: mean_delta, p_value, effect_size, ci_low/ci_high,
bootstrap CI).

WHAT THIS IS: a deterministic, rule-based scientific-writing generator.
Given real numbers, it selects from a fixed set of well-established
statistical-reporting conventions (Cohen's effect-size bands, p-value
language, CI-width interpretation, seed-count caveats) and assembles them
into readable, multi-paragraph prose -- the kind of write-up a careful
human RA would produce filling in a report template.

WHAT THIS IS NOT: it does not call any language model, local or remote.
There is no free-generation step anywhere in this file -- every sentence
that can appear in the output exists in this file's source as a template
string, selected by an if/elif on real numbers. This is intentional and
should stay this way: the moment this function's job becomes "phrase this
however seems best," it stops being an auditable, reproducible part of a
research pipeline and starts being a black box you'd have to independently
verify the same way you'd verify an LLM's claims. Deterministic and
inspectable was the design goal, not "sounds smart."
"""

from typing import Optional


def _effect_size_band(d: float) -> str:
    d = abs(d)
    if d < 0.2:
        return "negligible"
    if d < 0.5:
        return "small"
    if d < 0.8:
        return "medium"
    return "large"


def _p_value_language(p: float) -> str:
    if p < 0.001:
        return "very strong evidence against the null hypothesis of no difference"
    if p < 0.01:
        return "strong evidence against the null hypothesis"
    if p < 0.05:
        return "evidence against the null hypothesis at the conventional 0.05 threshold"
    if p < 0.10:
        return "weak, marginal evidence -- often reported but not conventionally 'significant'"
    return "no meaningful evidence against the null hypothesis of no difference"


def _ci_width_note(ci_low: float, ci_high: float, mean: float) -> str:
    width = ci_high - ci_low
    if abs(mean) < 1e-9:
        return "the interval is uninformative about direction (mean is ~0)."
    relative_width = width / max(abs(mean), 1e-9)
    if relative_width > 4:
        return (f"the interval is wide relative to the point estimate (width={width:.4f} vs "
                f"mean={mean:.4f}) -- consistent with a small, underpowered sample; treat the "
                f"point estimate itself with caution, not just the significance test.")
    if ci_low * ci_high > 0:  # same sign -> doesn't cross zero
        return f"the interval does not cross zero, consistent with a real, directional effect."
    return f"the interval crosses zero, meaning 'no effect' remains statistically plausible."


def generate_deep_narrative(
    hypothesis_id: str,
    description: str,
    config_name: str,
    n_seeds: int,
    mean_delta_ce: float,
    p_value_ce: float,
    cohens_d: float,
    ci_low: float,
    ci_high: float,
    bootstrap_ci_low: Optional[float] = None,
    bootstrap_ci_high: Optional[float] = None,
    bh_significant: Optional[bool] = None,
    posterior_probability: Optional[float] = None,
    calibration: Optional[dict] = None,
) -> str:
    """Returns a multi-paragraph string. Every clause traces back to one of
    the numeric arguments -- nothing is invented, and nothing is phrased
    differently on different calls with the same inputs (fully
    deterministic, unlike an LLM's response to the same prompt twice)."""

    band = _effect_size_band(cohens_d)
    p_lang = _p_value_language(p_value_ce)
    direction = "removing the component hurt performance (evidence FOR it being useful)" \
        if mean_delta_ce > 0 else \
        "removing the component did not hurt performance, or improved it (evidence AGAINST it being useful)"

    paragraphs = []

    # --- Paragraph 1: what was tested and what was found ---
    paragraphs.append(
        f"**{hypothesis_id}** ({description}) was tested by ablating the corresponding component "
        f"(`{config_name}`) and comparing final validation cross-entropy against baseline across "
        f"{n_seeds} independent random seeds. The mean difference (ablated minus baseline) was "
        f"{mean_delta_ce:+.4f}, meaning {direction}."
    )

    # --- Paragraph 2: statistical significance ---
    paragraphs.append(
        f"A paired t-test on the {n_seeds} per-seed deltas gives p={p_value_ce:.3g}, which is "
        f"{p_lang}. On its own, a p-value only speaks to whether the observed difference is "
        f"larger than would be expected from seed-to-seed noise alone under the null hypothesis "
        f"of no true difference -- it says nothing about how large or practically important that "
        f"difference is, which is what the effect size below addresses."
    )

    # --- Paragraph 3: effect size + CI ---
    ci_note = _ci_width_note(ci_low, ci_high, mean_delta_ce)
    para3 = (
        f"Cohen's d for this comparison is {cohens_d:.2f}, conventionally classified as a "
        f"**{band}** effect. The 95% confidence interval on the mean delta is "
        f"[{ci_low:.4f}, {ci_high:.4f}]; {ci_note}"
    )
    if bootstrap_ci_low is not None and bootstrap_ci_high is not None:
        agree = abs((ci_high - ci_low) - (bootstrap_ci_high - bootstrap_ci_low)) < 0.3 * max(abs(ci_high - ci_low), 1e-9)
        para3 += (
            f" A percentile bootstrap CI (which does not assume the per-seed deltas are normally "
            f"distributed -- a real concern with only {n_seeds} seeds) gives "
            f"[{bootstrap_ci_low:.4f}, {bootstrap_ci_high:.4f}], which is "
            f"{'broadly consistent with' if agree else 'noticeably different from'} the normal-approximation "
            f"interval above{' -- the normal approximation is probably adequate here.' if agree else ', which is worth noting: the normal approximation may not be a great fit at this sample size.'}"
        )
    paragraphs.append(para3)

    # --- Paragraph 4: multiple-testing context, if provided ---
    if bh_significant is not None:
        if bh_significant:
            paragraphs.append(
                "This result remains significant after Benjamini-Hochberg correction for testing "
                "multiple hypotheses in the same research cycle -- the raw p-value above is not "
                "being oversold by ignoring how many other hypotheses were tested alongside it."
            )
        else:
            paragraphs.append(
                "**Caveat:** this result does NOT survive Benjamini-Hochberg correction once the "
                "other hypotheses tested in the same cycle are accounted for. Reported alone, the "
                "raw p-value above looks more convincing than it should -- treat this as suggestive, "
                "not confirmed, until re-tested with a larger, pre-registered comparison."
            )

    # --- Paragraph 5: Bayesian posterior + calibration, if provided ---
    if posterior_probability is not None:
        conf_word = "high" if posterior_probability > 0.75 or posterior_probability < 0.25 else "moderate"
        paragraphs.append(
            f"Folded into the running Bayesian posterior (which also weighs prior evidence from "
            f"earlier experiments on this hypothesis, not just this one result), "
            f"P({hypothesis_id} true | all evidence) = {posterior_probability:.2f} -- {conf_word} confidence."
        )
    if calibration and calibration.get("n_resolved"):
        paragraphs.append(
            f"This hypothesis's own track record of falsifiable predictions: "
            f"{calibration['direction_accuracy']:.0%} correct on direction across "
            f"{calibration['n_resolved']} resolved prediction(s), mean magnitude error "
            f"{calibration['mean_magnitude_error']:.4f}. A hypothesis with a good calibration "
            f"record is one whose underlying mechanism is probably closer to correctly understood, "
            f"independent of what the posterior alone says."
        )

    # --- Closing: honest caveat, always included ---
    paragraphs.append(
        f"**Standing caveat:** N={n_seeds} seeds is small by the standards of a fully powered "
        f"study. Treat this as a preliminary research finding worth acting on for prioritizing the "
        f"next experiment, not as a settled scientific conclusion -- exactly the distinction "
        f"between 'evidence updates a belief' and 'evidence proves a claim.'"
    )

    return "\n\n".join(paragraphs)


