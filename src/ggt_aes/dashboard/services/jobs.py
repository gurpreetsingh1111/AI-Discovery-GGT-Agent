"""Background execution of discovery runs for the dashboard (single worker: runs never overlap)."""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

from ...discovery.config import DiscoveryConfig
from ...discovery.runner import run_discovery
from ...settings import Settings


class JobManager:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="discovery")
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def submit(self, cfg: DiscoveryConfig) -> Dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        job = {
            "job_id": job_id, "status": "queued", "created_at": time.time(), "config": cfg.to_dict(),
            "events": [], "run_id": None, "error": None, "stage": "queued",
            "total_treatments": cfg.max_experiments, "treatments_done": 0,
        }
        with self._lock:
            self._jobs[job_id] = job
            # keep memory bounded
            if len(self._jobs) > 50:
                for old in sorted(self._jobs, key=lambda k: self._jobs[k]["created_at"])[:-50]:
                    self._jobs.pop(old, None)
        self._pool.submit(self._run, job_id, cfg)
        return self.snapshot(job_id)

    def _emit(self, job_id: str, event: Dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs[job_id]
            job["events"].append({**event, "t": round(time.time() - job["created_at"], 2)})
            job["stage"] = event.get("stage", job["stage"])
            if event.get("stage") == "finished" and event.get("experiment_id") != "linear_scaled":
                job["treatments_done"] += 1
            if event.get("stage") == "running" and event.get("experiment_id"):
                job["current"] = event["experiment_id"]

    def _run(self, job_id: str, cfg: DiscoveryConfig) -> None:
        with self._lock:
            self._jobs[job_id]["status"] = "running"
        try:
            summary = run_discovery(cfg, settings=self.settings, progress=lambda e: self._emit(job_id, e))
            with self._lock:
                self._jobs[job_id].update(status="done", run_id=summary["run_id"], summary=summary, stage="done")
        except Exception as exc:  # reported to the UI, never swallowed
            with self._lock:
                self._jobs[job_id].update(status="failed", error=f"{type(exc).__name__}: {exc}", stage="failed",
                                          traceback=traceback.format_exc(limit=6))

    def snapshot(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            return {k: (list(v) if isinstance(v, list) else v) for k, v in job.items() if k != "traceback"} | (
                {"traceback": job["traceback"]} if job.get("traceback") else {})

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            ids = sorted(self._jobs, key=lambda k: self._jobs[k]["created_at"], reverse=True)
        return [self.snapshot(i) for i in ids[:10]]
