"""End-to-end test of the LLM-free discovery agent on the bundled demo dataset."""
import json
import dataclasses

import pytest

from ggt_aes.discovery import DiscoveryConfig, run_discovery
from ggt_aes.settings import Settings


@pytest.fixture()
def settings(tmp_path):
    return dataclasses.replace(Settings(), runs_dir=tmp_path / "runs", uploads_dir=tmp_path / "up",
                               checkpoint_dir=tmp_path / "ckpt")


def test_demo_run_is_real_and_audited(settings):
    cfg = DiscoveryConfig.from_defaults(n_repeats=1, max_experiments=2, use_ggt_ranking=True)
    out = run_discovery(cfg, settings=settings)
    run_dir = settings.runs_dir / out["run_id"]

    assert out["workflow_audit_status"] == "PASS"
    assert out["cycles_completed"] == 2
    assert out["scientific_claim_status"] == "NOT_ESTABLISHED"
    assert out["ggt_status"] == "unavailable_fallback"          # empty checkpoint dir -> deterministic selector

    state = json.loads((run_dir / "discovery_state.json").read_text())
    assert state["llm_calls"] == 0 and state["gGT_retrained"] is False
    assert len(state["experiment_results"]) == 3                 # control + 2 treatments
    assert all(r["n_cv_scores"] == 5 for r in state["experiment_results"] if r["success"])

    # pre-registration is written before results exist and is hash-linked to every record
    pre = json.loads((run_dir / "pre_registration.json").read_text())
    assert pre["protocol_sha256"] == state["pre_registration"]["protocol_sha256"]
    assert pre["external_llm_used"] is False
    lineage = (run_dir / "experiment_lineage.jsonl").read_text().strip().splitlines()
    assert len(lineage) == 3


def test_user_csv_requires_explicit_target(settings, tmp_path):
    csv = tmp_path / "d.csv"
    csv.write_text("a,b,y\n" + "\n".join(f"{i},{i % 3},{i % 2}" for i in range(60)))
    with pytest.raises(ValueError):
        DiscoveryConfig.from_defaults(data_path=str(csv))
    cfg = DiscoveryConfig.from_defaults(data_path=str(csv), target_column="y", n_repeats=1, max_experiments=1)
    out = run_discovery(cfg, settings=settings)
    assert out["cycles_completed"] == 1
