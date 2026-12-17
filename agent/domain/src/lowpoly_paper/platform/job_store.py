from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

from .contracts import utc_now, validate_job


class JobStore:
    def __init__(self, root: Path):
        self.root = root
        self.jobs_root = root / "jobs"
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._idempotency_path = root / "idempotency.json"
        self._recover_interrupted()

    def _path(self, job_id: str) -> Path:
        if not job_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for char in job_id):
            raise ValueError("invalid job id")
        return self.jobs_root / f"{job_id}.json"

    def save(self, job: dict[str, Any]) -> None:
        validate_job(job)
        path = self._path(job["job_id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(job, handle, ensure_ascii=False, indent=2)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)

    def get(self, job_id: str) -> dict[str, Any] | None:
        path = self._path(job_id)
        if not path.exists():
            return None
        with self._lock:
            return json.loads(path.read_text(encoding="utf-8"))

    def list(self, *, client_request_id_prefix: str, limit: int = 100) -> list[dict[str, Any]]:
        prefix = str(client_request_id_prefix or "")
        if not prefix:
            raise ValueError("client_request_id_prefix is required")
        bounded_limit = min(200, max(1, int(limit)))
        jobs: list[dict[str, Any]] = []
        with self._lock:
            paths = sorted(self.jobs_root.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True)
            for path in paths:
                try:
                    job = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                client_request_id = str((job.get("provenance") or {}).get("client_request_id") or "")
                if not client_request_id.startswith(prefix):
                    continue
                jobs.append(job)
                if len(jobs) >= bounded_limit:
                    break
        return jobs

    def find_idempotent(self, key: str) -> str | None:
        if not key or not self._idempotency_path.exists():
            return None
        with self._lock:
            payload = json.loads(self._idempotency_path.read_text(encoding="utf-8"))
        return payload.get(key)

    def bind_idempotency(self, key: str, job_id: str) -> None:
        if not key:
            return
        with self._lock:
            payload = {}
            if self._idempotency_path.exists():
                payload = json.loads(self._idempotency_path.read_text(encoding="utf-8"))
            payload[key] = job_id
            temporary = self._idempotency_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(temporary, self._idempotency_path)

    def _recover_interrupted(self) -> None:
        for path in self.jobs_root.glob("*.json"):
            try:
                job = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if job.get("status") not in {"queued", "running"}:
                continue
            now = utc_now()
            job.update({
                "status": "failed",
                "updated_at": now,
                "finished_at": now,
                "progress": 1.0,
                "error": {
                    "code": "gateway_restarted",
                    "message": "job was interrupted by a gateway restart",
                    "retryable": True,
                    "details": {},
                },
            })
            self.save(job)
