"""FastAPI dashboard: endpoints, path-traversal guards, uploads and background jobs."""
import dataclasses
import time

import pytest
from fastapi.testclient import TestClient

from ggt_aes.dashboard import create_app
from ggt_aes.settings import Settings


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    s = dataclasses.replace(Settings(), runs_dir=root / "runs", uploads_dir=root / "up", checkpoint_dir=root / "ckpt")
    with TestClient(create_app(s)) as c:
        yield c


def _wait(client, job_id, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        job = client.get(f"/api/jobs/{job_id}").json()
        if job["status"] in ("done", "failed"):
            return job
        time.sleep(0.4)
    raise TimeoutError


def test_basic_endpoints(client):
    assert client.get("/api/health").json()["status"] == "ok"
    assert client.get("/").status_code == 200
    ck = client.get("/api/checkpoints").json()
    assert ck["present"] == 0 and ck["expected"] == 5 and ck["all_present"] is False
    assert client.get("/api/project").json()["checkpoint_seeds"] == [42, 123, 476, 789, 2024]
    assert client.get("/api/runs").json() == []
    assert client.get("/api/runs/latest").status_code == 404


def test_job_lifecycle_and_run_bundle(client):
    r = client.post("/api/jobs", json={"source": "demo", "n_repeats": 1, "max_experiments": 2})
    assert r.status_code == 202
    job = _wait(client, r.json()["job_id"])
    assert job["status"] == "done", job.get("error")
    run_id = job["run_id"]

    bundle = client.get(f"/api/runs/{run_id}").json()
    assert bundle["audit"]["workflow_audit_status"] == "PASS" and bundle["llm_calls"] == 0
    assert len(bundle["models"]) == 3 and bundle["models"][0]["role"] == "control"
    assert client.get(f"/api/runs/{run_id}/explain/{bundle['models'][1]['experiment_id']}").status_code == 200
    ans = client.post(f"/api/runs/{run_id}/ask", json={"question": "audit"}).json()["answer"]
    assert "PASS" in ans
    assert client.get(f"/api/runs/{run_id}/files/pre_registration.json").status_code == 200
    assert client.get(f"/api/runs/{run_id}/files/secret.txt").status_code == 404


def test_path_traversal_is_rejected(client):
    for bad in ["20260101T000000Z_deadbeef", "..%2f..%2fetc", "%2e%2e", "x"]:
        assert client.get(f"/api/runs/{bad}").status_code in (404, 422)


def test_upload_then_run(client):
    rows = "\n".join(f"{i},{(i * 7) % 11},{i % 2}" for i in range(80))
    up = client.post("/api/uploads?filename=toy.csv", content=("x1,x2,label\n" + rows).encode())
    assert up.status_code == 200 and up.json()["suggested_target"] == "label"
    assert client.post("/api/uploads?filename=bad.txt", content=b"a").status_code == 400
    r = client.post("/api/jobs", json={"source": "upload", "upload_id": up.json()["upload_id"], "target_column": "label",
                                       "n_repeats": 1, "max_experiments": 1})
    assert r.status_code == 202
    assert _wait(client, r.json()["job_id"])["status"] == "done"
    # missing target is a client error, not a crash
    assert client.post("/api/jobs", json={"source": "upload", "upload_id": up.json()["upload_id"]}).status_code == 400
