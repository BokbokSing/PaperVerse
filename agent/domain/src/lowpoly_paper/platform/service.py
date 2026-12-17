from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .backends import DgxHttpBackend, ExecutionRequest, LocalMacBackend
from .catalog import ToolCatalog, ToolSpec
from .config import PlatformSettings
from .contracts import ContractError, TERMINAL_STATUSES, utc_now, validate_job_request
from .job_store import JobStore


class ToolService:
    def __init__(self, settings: PlatformSettings, *, backend=None):
        self.settings = settings
        self.catalog = ToolCatalog(settings)
        self.store = JobStore(settings.state_root)
        if backend is not None:
            self.backend = backend
        elif settings.profile == "mac_local" and settings.orchestrator_base_url:
            self.backend = DgxHttpBackend(settings)
        elif settings.profile == "mac_local":
            if LocalMacBackend is None:
                raise RuntimeError("mac_local backend is not included in the DGX source distribution")
            self.backend = LocalMacBackend(settings, self.catalog)
        else:
            self.backend = DgxHttpBackend(settings)
        self._executor = ThreadPoolExecutor(max_workers=settings.max_workers, thread_name_prefix="lowpoly-tool")
        self._cancel_events: dict[str, threading.Event] = {}
        self._lock = threading.RLock()
        self._submit_lock = threading.Lock()

    def submit(self, payload: dict[str, Any]) -> dict[str, Any]:
        payload = validate_job_request(dict(payload))
        tool = self.catalog.get(payload["tool"])
        if payload["tool_version"] != tool.version:
            raise ContractError(f"tool version mismatch: requested {payload['tool_version']}, available {tool.version}")
        self._validate_object(tool.raw.get("input_schema", {}), payload["inputs"], "tool inputs")
        self._validate_object(tool.raw.get("parameter_schema", {}), payload["parameters"], "tool parameters")
        request_hash = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        with self._submit_lock:
            key = payload.get("idempotency_key", "")
            existing = self.store.find_idempotent(key)
            if existing:
                job = self.store.get(existing)
                if job:
                    if job.get("provenance", {}).get("request_sha256") != request_hash:
                        raise ContractError("idempotency_key was already used with a different request")
                    return job
            job_id = uuid.uuid4().hex[:20]
            now = utc_now()
            job = {
                "schema_version": "1.0",
                "job_id": job_id,
                "tool": tool.name,
                "tool_version": tool.version,
                "profile": self.settings.profile,
                "status": "queued",
                "created_at": now,
                "started_at": None,
                "updated_at": now,
                "finished_at": None,
                "progress": 0.0,
                "diagnostics": [],
                "provenance": {"client_request_id": payload["client_request_id"], "request_sha256": request_hash},
                "artifacts": [],
                "error": None,
                "remote_job_id": None,
            }
            self.store.save(job)
            self.store.bind_idempotency(key, job_id)
            event = threading.Event()
            with self._lock:
                self._cancel_events[job_id] = event
        self._executor.submit(self._run, job_id, tool, payload, event)
        return job

    def list_jobs(self, *, client_request_id_prefix: str, limit: int = 100) -> dict[str, Any]:
        jobs = self.store.list(client_request_id_prefix=client_request_id_prefix, limit=limit)
        return {
            "schema_version": "1.0",
            "client_request_id_prefix": client_request_id_prefix,
            "count": len(jobs),
            "jobs": jobs,
        }

    def list_run_jobs(self, run_id: str, *, limit: int = 100) -> dict[str, Any]:
        normalized_run_id = str(run_id or "")
        if not normalized_run_id or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for character in normalized_run_id):
            raise ValueError("invalid run id")
        payload = self.list_jobs(client_request_id_prefix=f"{normalized_run_id}:", limit=limit)
        return {**payload, "run_id": normalized_run_id}

    def _run(self, job_id: str, tool: ToolSpec, payload: dict[str, Any], event: threading.Event) -> None:
        job = self.store.get(job_id)
        if not job:
            return
        capability = self.catalog.capability(tool)
        if not capability["available"]:
            self._finish_unavailable(job, capability)
            return
        now = utc_now()
        job.update({"status": "running", "started_at": now, "updated_at": now, "progress": 0.01})
        self.store.save(job)
        output_dir = self.settings.artifact_root / job_id
        result = self.backend.execute(
            ExecutionRequest(
                job_id=job_id,
                tool=tool,
                payload=payload,
                output_dir=output_dir,
                progress_callback=lambda update: self._update_progress(job_id, update),
            ),
            event,
        )
        now = utc_now()
        job.update({
            "status": result.status,
            "updated_at": now,
            "finished_at": now,
            "progress": 1.0,
            "diagnostics": result.diagnostics,
            "provenance": {**job["provenance"], **result.provenance},
            "artifacts": result.artifacts,
            "error": result.error,
            "remote_job_id": result.remote_job_id,
        })
        self.store.save(job)
        with self._lock:
            self._cancel_events.pop(job_id, None)

    def _update_progress(self, job_id: str, update: dict[str, Any]) -> None:
        job = self.store.get(job_id)
        if not job or job.get("status") in TERMINAL_STATUSES:
            return
        try:
            candidate = float(update.get("progress", 0.0))
        except (TypeError, ValueError):
            return
        current = float(job.get("progress") or 0.0)
        progress = max(current, min(0.99, max(0.01, candidate)))
        nested = update.get("progress_detail")
        source = nested if isinstance(nested, dict) else update
        detail = {
            key: source[key]
            for key in ("stage", "message", "completed", "total")
            if source.get(key) is not None
        }
        if "message" in detail:
            detail["message"] = str(detail["message"])[:300]
        if "stage" in detail:
            detail["stage"] = str(detail["stage"])[:100]
        if progress == current and (not detail or detail == job.get("progress_detail")):
            return
        job.update(progress=progress, progress_detail=detail, updated_at=utc_now())
        self.store.save(job)

    def _finish_unavailable(self, job: dict[str, Any], capability: dict[str, Any]) -> None:
        now = utc_now()
        job.update({
            "status": "failed",
            "updated_at": now,
            "finished_at": now,
            "progress": 1.0,
            "diagnostics": [{"level": "error", "code": "tool_unavailable", "message": item} for item in capability["diagnostics"]],
            "error": {"code": "tool_unavailable", "message": "; ".join(capability["diagnostics"]), "retryable": False, "details": {"profile": self.settings.profile}},
        })
        self.store.save(job)

    @staticmethod
    def _validate_object(schema: dict[str, Any], value: dict[str, Any], label: str) -> None:
        missing = [key for key in schema.get("required", []) if key not in value]
        if missing:
            raise ContractError(f"missing {label}: {', '.join(missing)}")
        if schema.get("additionalProperties") is False:
            unknown = sorted(set(value) - set(schema.get("properties", {})))
            if unknown:
                raise ContractError(f"unknown {label}: {', '.join(unknown)}")
        for key, item in value.items():
            rule = schema.get("properties", {}).get(key, {})
            expected = rule.get("type")
            type_map = {"string": str, "integer": int, "number": (int, float), "array": list, "object": dict, "boolean": bool}
            numeric_bool = expected in {"integer", "number"} and isinstance(item, bool)
            if expected in type_map and (not isinstance(item, type_map[expected]) or numeric_bool):
                raise ContractError(f"{label}.{key} must be {expected}")
            if "enum" in rule and item not in rule["enum"]:
                raise ContractError(f"{label}.{key} must be one of {rule['enum']}")
            if isinstance(item, (int, float)) and "minimum" in rule and item < rule["minimum"]:
                raise ContractError(f"{label}.{key} must be >= {rule['minimum']}")
            if isinstance(item, list):
                if len(item) < rule.get("minItems", 0):
                    raise ContractError(f"{label}.{key} has too few items")
                item_type = rule.get("items", {}).get("type")
                if item_type in type_map and any(not isinstance(entry, type_map[item_type]) for entry in item):
                    raise ContractError(f"{label}.{key} items must be {item_type}")
            if isinstance(item, str) and len(item) < rule.get("minLength", 0):
                raise ContractError(f"{label}.{key} is too short")

    def get(self, job_id: str) -> dict[str, Any] | None:
        return self.store.get(job_id)

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        job = self.store.get(job_id)
        if not job:
            return None
        if job["status"] in TERMINAL_STATUSES:
            return job
        with self._lock:
            event = self._cancel_events.get(job_id)
        if event:
            event.set()
        return self.store.get(job_id)

    def wait(self, job_id: str, timeout: float = 60.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self.get(job_id)
            if not job:
                raise ValueError("job not found")
            if job["status"] in TERMINAL_STATUSES:
                return job
            time.sleep(0.05)
        raise TimeoutError(f"job did not finish within {timeout} seconds")

    def capabilities(self) -> dict[str, Any]:
        tools = self.catalog.capabilities()
        remote_capabilities = getattr(self.backend, "capabilities", None)
        if callable(remote_capabilities):
            try:
                remote = remote_capabilities()
                remote_profile = remote.get("profile")
                remote_role = remote.get("role")
                remote_tools = {str(item.get("name")): item for item in remote.get("tools", [])}
                for capability in tools:
                    if remote_profile != self.settings.profile:
                        capability["available"] = False
                        capability["diagnostics"] = [
                            *capability["diagnostics"],
                            f"remote orchestrator profile mismatch: {remote_profile!r} != {self.settings.profile!r}",
                        ]
                        continue
                    if remote_role not in {None, "orchestrator"}:
                        capability["available"] = False
                        capability["diagnostics"] = [
                            *capability["diagnostics"],
                            f"remote endpoint role is not orchestrator: {remote_role!r}",
                        ]
                        continue
                    upstream = remote_tools.get(capability["name"])
                    if upstream is None:
                        capability["available"] = False
                        capability["diagnostics"] = [*capability["diagnostics"], "remote orchestrator does not expose this tool"]
                        continue
                    if upstream.get("version") != capability["version"]:
                        capability["available"] = False
                        capability["diagnostics"] = [
                            *capability["diagnostics"],
                            (
                                "remote orchestrator version mismatch: "
                                f"expected {capability['version']}, got {upstream.get('version')!r}"
                            ),
                        ]
                        continue
                    capability["available"] = bool(capability["available"] and upstream.get("available", False))
                    capability["diagnostics"] = [*capability["diagnostics"], *list(upstream.get("diagnostics", []))]
                    capability["remote_profile"] = remote.get("profile")
                    if upstream.get("provider_id"):
                        capability["provider_id"] = upstream["provider_id"]
            except Exception as exc:
                message = str(exc)
                if self.settings.remote_token:
                    message = message.replace(self.settings.remote_token, "<redacted>")
                for capability in tools:
                    capability["available"] = False
                    capability["diagnostics"] = [*capability["diagnostics"], f"remote capability probe failed: {message}"]
        return {"schema_version": "1.0", "profile": self.settings.profile, "tools": tools}

    def tool_catalog(self) -> dict[str, Any]:
        return {"schema_version": "1.0", "tools": [tool.raw for tool in self.catalog.all()]}

    def find_artifact(self, artifact_id: str) -> dict[str, Any] | None:
        for path in self.store.jobs_root.glob("*.json"):
            job = self.store.get(path.stem)
            if not job:
                continue
            for artifact in job.get("artifacts", []):
                if artifact.get("artifact_id") == artifact_id:
                    return artifact
        return None

    def close(self) -> None:
        self._executor.shutdown(wait=True, cancel_futures=False)
