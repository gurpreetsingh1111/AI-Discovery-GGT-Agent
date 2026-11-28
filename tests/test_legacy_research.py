"""The legacy GGT-ablation research engine imports cleanly and its additive patches are applied."""


def test_patches_applied():
    from ggt_aes import research
    from ggt_aes.research.bayesian_selector import BayesianExperimentSelector
    from ggt_aes.research.experiment_manager import ExperimentManager
    from ggt_aes.research.statistical_evidence import StatisticalEvidenceEngine
    from ggt_aes.research.training_runner import TrainingRunner

    H = research.Hypothesis
    for name in ("set_prediction", "resolve_prediction", "calibration", "propose_followup", "entropy", "expected_information_gain"):
        assert hasattr(H, name), name
    assert hasattr(BayesianExperimentSelector, "rank_by_information_gain")
    assert hasattr(ExperimentManager, "has_tried_similar") and hasattr(ExperimentManager, "research_timeline")
    assert hasattr(StatisticalEvidenceEngine, "bootstrap_ci") and hasattr(StatisticalEvidenceEngine, "benjamini_hochberg")
    assert hasattr(TrainingRunner, "_ggt_original_run_seed")   # cache layer installed


def test_default_hypotheses_and_catalog():
    from ggt_aes.research import DEFAULT_EXPERIMENT_CATALOG, default_hypotheses

    hyps = default_hypotheses()
    assert len(hyps) >= 3 and all(h.status == "untested" for h in hyps)
    assert len(DEFAULT_EXPERIMENT_CATALOG.all()) > 0


def test_protocol_audit_is_non_vacuous(tmp_path):
    from ggt_aes.research.protocol import audit_autonomous_discovery

    audit = audit_autonomous_discovery(controller=None, agent=None, catalog=[], protocol_dir=tmp_path)
    assert audit["status"] == "ATTENTION_REQUIRED"      # an empty run can never PASS
