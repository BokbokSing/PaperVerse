from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import signal
import subprocess
import threading
import time
import urllib.parse
import uuid
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .bindings import BindingCatalog, CudaBinding
from .config import WorkerSettings
from .provider_client import ProviderClient, ProviderJobError, ProviderRegistry


TERMINAL = {"succeeded", "failed", "cancelled"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DgxWorkerService:
    def __init__(self, settings: WorkerSettings):
        self.settings = settings
        settings.ensure_directories()
        self.catalog = BindingCatalog(settings)
        self.providers = ProviderRegistry(settings)
        self.provider_client = ProviderClient(settings)
        self.jobs_root = settings.state_root / "jobs"
        self.artifact_index_root = settings.state_root / "artifacts"
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.artifact_index_root.mkdir(parents=True, exist_ok=True)
        self.executor = ThreadPoolExecutor(max_workers=settings.max_workers, thread_name_prefix="lowpoly-dgx")
        self._cancel: dict[str, threading.Event] = {}
        self._lock = threading.RLock()

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "service": "lowpoly-model-provider" if self.settings.role == "provider" else "lowpoly-dgx-orchestrator",
            "profile": self.settings.runtime_profile,
            "role": self.settings.role,
            "provider_id": self.settings.provider_id or None,
        }

    def capabilities(self) -> dict[str, Any]:
        bindings = self.catalog.all()
        provider_count = sum(1 for item in bindings if item.raw.get("kind") == "provider_http")
        if provider_count:
            with ThreadPoolExecutor(max_workers=min(provider_count, 8), thread_name_prefix="lowpoly-provider-probe") as executor:
                tools = list(executor.map(self._capability, bindings))
        else:
            tools = [self._capability(item) for item in bindings]
        return {
            "schema_version": "1.0",
            "profile": self.settings.runtime_profile,
            "role": self.settings.role,
            "provider_id": self.settings.provider_id or None,
            "tools": tools,
        }

    def _capability(self, binding: CudaBinding) -> dict[str, Any]:
        capability = self.catalog.capability(binding)
        if binding.raw.get("kind") != "provider_http":
            return capability
        provider_id = str(binding.raw.get("provider_id") or "")
        diagnostics = self.providers.configuration_diagnostics(provider_id, binding.name, binding.version)
        if not diagnostics:
            endpoint = self.providers.resolve(provider_id, binding.name, binding.version)
            diagnostics = self.provider_client.probe(endpoint, binding.name, binding.version)
        return {
            **capability,
            "available": not diagnostics,
            "diagnostics": diagnostics,
            "provider_id": provider_id,
        }

    def submit(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._validate_request(payload)
        binding = self.catalog.get(str(payload["tool"]))
        if payload["tool_version"] != binding.version:
            raise ValueError(f"tool version mismatch: {payload['tool_version']} != {binding.version}")
        key = str(payload.get("idempotency_key") or "")
        request_hash = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        if key:
            existing = self._find_idempotent(key)
            if existing:
                if existing.get("provenance", {}).get("request_sha256") != request_hash:
                    raise ValueError("idempotency_key was used with a different request")
                return existing
        job_id = uuid.uuid4().hex[:20]
        now = utc_now()
        job = {
            "schema_version": "1.0",
            "job_id": job_id,
            "tool": binding.name,
            "tool_version": binding.version,
            "profile": self.settings.runtime_profile,
            "status": "queued",
            "created_at": now,
            "started_at": None,
            "updated_at": now,
            "finished_at": None,
            "progress": 0.0,
            "diagnostics": [],
            "provenance": {
                "client_request_id": payload["client_request_id"],
                "request_sha256": request_hash,
                "idempotency_key": key,
            },
            "artifacts": [],
            "error": None,
        }
        self._save(job)
        cancel = threading.Event()
        with self._lock:
            self._cancel[job_id] = cancel
        self.executor.submit(self._run, job_id, binding, payload, cancel)
        return job

    def get(self, job_id: str) -> dict[str, Any] | None:
        path = self.jobs_root / f"{job_id}.json"
        if not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        job = self.get(job_id)
        if not job or job["status"] in TERMINAL:
            return job
        with self._lock:
            event = self._cancel.get(job_id)
        if event:
            event.set()
        return self.get(job_id)

    def wait(self, job_id: str, timeout: float = 30.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self.get(job_id)
            if not job:
                raise ValueError("job not found")
            if job["status"] in TERMINAL:
                return job
            time.sleep(0.02)
        raise TimeoutError(job_id)

    def artifact(self, artifact_id: str) -> tuple[dict[str, Any], Path] | None:
        for path in self.artifact_index_root.glob("*.json"):
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("artifact", {}).get("artifact_id") != artifact_id:
                continue
            local = self.settings.artifact_root / str(record["job_id"]) / str(record["relative_path"])
            resolved = local.resolve()
            root = self.settings.artifact_root.resolve()
            if root not in resolved.parents or not resolved.is_file():
                raise ValueError("artifact path is invalid")
            return record["artifact"], resolved
        return None

    def delete_artifact(self, artifact_id: str, expected_sha256: str) -> dict[str, Any]:
        if len(expected_sha256) != 64:
            raise ValueError("expected_sha256 must be a SHA-256 digest")
        with self._lock:
            for index_path in self.artifact_index_root.glob("*.json"):
                record = json.loads(index_path.read_text(encoding="utf-8"))
                artifact = record.get("artifact") or {}
                if artifact.get("artifact_id") != artifact_id:
                    continue
                local = (self.settings.artifact_root / str(record["job_id"]) / str(record["relative_path"])).resolve()
                if self.settings.artifact_root.resolve() not in local.parents or not local.is_file():
                    raise ValueError("artifact path is invalid")
                actual = _sha256(local)
                if actual != expected_sha256 or str(artifact.get("sha256") or "") != expected_sha256:
                    raise ValueError("artifact SHA-256 does not match the deletion precondition")
                size = local.stat().st_size
                local.unlink()
                index_path.unlink()
                return {
                    "schema_version": "1.0", "artifact_id": artifact_id, "state": "deleted",
                    "sha256": expected_sha256, "size_bytes": size, "deleted_at": utc_now(),
                }
        # Idempotent retry: the absence of both content and index is already the desired state.
        return {"schema_version": "1.0", "artifact_id": artifact_id, "state": "already_deleted"}

    def close(self) -> None:
        self.executor.shutdown(wait=True, cancel_futures=False)

    def _run(self, job_id: str, binding: CudaBinding, payload: dict[str, Any], cancel: threading.Event) -> None:
        job = self.get(job_id)
        if not job:
            return
        capability = self.catalog.capability(binding)
        if not capability["available"]:
            self._finish_failure(job, "tool_unavailable", "; ".join(capability["diagnostics"]), capability["diagnostics"])
            return
        output_dir = self.settings.artifact_root / job_id
        output_dir.mkdir(parents=True, exist_ok=True)
        job.update(status="running", started_at=utc_now(), updated_at=utc_now(), progress=0.01)
        self._save(job)
        try:
            execution_payload, resolved_artifact_ids = self._resolve_input_artifacts(binding, payload)
            self.catalog.validate_paths(binding, execution_payload)
            if binding.raw.get("kind") == "builtin":
                exit_code, provenance = self._run_builtin(binding, execution_payload, output_dir)
            elif binding.raw.get("kind") == "provider_http":
                endpoint = self.providers.resolve(str(binding.raw.get("provider_id") or ""), binding.name, binding.version)
                provenance = self.provider_client.execute(
                    endpoint,
                    execution_payload,
                    output_dir,
                    cancel,
                    timeout=float(binding.raw.get("timeout_seconds") or self.settings.provider_timeout_seconds),
                    progress_callback=lambda remote: self._update_progress(job_id, remote),
                )
                exit_code = 0
            else:
                exit_code, provenance = self._run_subprocess(
                    job_id, binding, execution_payload, output_dir, cancel
                )
            if resolved_artifact_ids:
                provenance["resolved_input_artifact_ids"] = resolved_artifact_ids
            status = "cancelled" if cancel.is_set() else ("succeeded" if exit_code == 0 else "failed")
            artifacts = self._collect_artifacts(job_id, binding, output_dir)
            error = None if status in {"succeeded", "cancelled"} else _subprocess_failure(
                output_dir, exit_code
            )
            now = utc_now()
            job.update(
                status=status,
                updated_at=now,
                finished_at=now,
                progress=1.0,
                artifacts=artifacts,
                provenance={**job["provenance"], **provenance},
                error=error,
            )
            self._save(job)
        except ProviderJobError as exc:
            artifacts = self._collect_artifacts(job_id, binding, output_dir)
            provenance = {
                "backend": "provider_http",
                "provider_id": exc.details.get("provider_id"),
                "remote_job_id": exc.details.get("remote_job_id"),
                "remote_provenance": exc.details.get("remote_provenance", {}),
            }
            self._finish_failure(
                job,
                exc.code,
                str(exc),
                [str(exc)],
                retryable=exc.retryable,
                details=exc.details,
                artifacts=artifacts,
                provenance=provenance,
            )
        except Exception as exc:
            self._finish_failure(job, "worker_execution_error", str(exc), [str(exc)])
        finally:
            with self._lock:
                self._cancel.pop(job_id, None)

    def _run_builtin(self, binding: CudaBinding, payload: dict[str, Any], output_dir: Path) -> tuple[int, dict[str, Any]]:
        if binding.name == "system.preflight":
            tools = self.capabilities()["tools"]
            optional_tools = {
                str(value) for value in payload.get("parameters", {}).get("optional_tools", []) if str(value)
            }
            unavailable = [
                item["name"] for item in tools
                if not item.get("available") and item["name"] not in optional_tools
            ]
            runtime = {
                "profile": self.settings.runtime_profile,
                "role": self.settings.role,
                "orchestrator_accelerator_required": False,
                "all_tools_available": not unavailable,
                "unavailable_tools": unavailable,
                "optional_tools": sorted(optional_tools),
            }
            report = {
                "schema_version": "1.0",
                "created_at": utc_now(),
                "profile": self.settings.runtime_profile,
                "runtime": runtime,
                "tools": tools,
            }
            (output_dir / "preflight.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            return (0 if runtime["all_tools_available"] else 1), {
                "backend": "orchestrator_builtin",
                "runtime": runtime,
            }
        if binding.name == "artifact.inspect":
            path = Path(str(payload["inputs"]["path"])).resolve()
            report = {"schema_version": "1.0", "path": str(path), "sha256": _sha256(path), "size_bytes": path.stat().st_size}
            (output_dir / "artifact_inspection.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            return 0, {"backend": "dgx_builtin"}
        raise ValueError(f"unsupported builtin: {binding.name}")

    def _resolve_input_artifacts(
        self,
        binding: CudaBinding,
        payload: dict[str, Any],
    ) -> tuple[dict[str, Any], list[str]]:
        resolved = deepcopy(payload)
        artifact_ids: list[str] = []
        for dotted in binding.raw.get("path_fields", []):
            value = _lookup(resolved, str(dotted))
            replacement = self._resolve_artifact_url(value)
            if replacement is not None:
                path, artifact_id = replacement
                _assign(resolved, str(dotted), str(path))
                artifact_ids.append(artifact_id)
        for dotted in binding.raw.get("path_list_fields", []):
            values = _lookup(resolved, str(dotted))
            if not isinstance(values, list):
                continue
            replacements = []
            for value in values:
                replacement = self._resolve_artifact_url(value)
                if replacement is None:
                    replacements.append(value)
                    continue
                path, artifact_id = replacement
                replacements.append(str(path))
                artifact_ids.append(artifact_id)
            _assign(resolved, str(dotted), replacements)
        return resolved, list(dict.fromkeys(artifact_ids))

    def _resolve_artifact_url(self, value: Any) -> tuple[Path, str] | None:
        if not isinstance(value, str):
            return None
        actual = urllib.parse.urlparse(value)
        expected = urllib.parse.urlparse(self.settings.public_base_url)
        if actual.scheme not in {"http", "https"}:
            return None
        if (actual.scheme, actual.netloc) != (expected.scheme, expected.netloc):
            return None
        prefix, suffix = "/v1/artifacts/", "/content"
        if not actual.path.startswith(prefix) or not actual.path.endswith(suffix):
            raise ValueError("same-origin artifact URL has an invalid route")
        artifact_id = urllib.parse.unquote(actual.path[len(prefix):-len(suffix)]).strip("/")
        found = self.artifact(artifact_id)
        if not found:
            raise ValueError(f"input artifact is not indexed: {artifact_id}")
        artifact, path = found
        if int(artifact.get("size_bytes", -1)) != path.stat().st_size or artifact.get("sha256") != _sha256(path):
            raise ValueError(f"input artifact integrity check failed: {artifact_id}")
        return path, artifact_id

    def _update_progress(self, job_id: str, update: dict[str, Any]) -> None:
        job = self.get(job_id)
        if not job or job.get("status") in TERMINAL:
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
        self._save(job)

    def _read_progress_file(self, job_id: str, progress_path: Path) -> None:
        try:
            payload = json.loads(progress_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return
        if isinstance(payload, dict):
            self._update_progress(job_id, payload)

    def _run_subprocess(self, job_id: str, binding: CudaBinding, payload: dict[str, Any], output_dir: Path, cancel: threading.Event) -> tuple[int, dict[str, Any]]:
        command = self.catalog.command(binding, payload, output_dir)
        log_path = output_dir / "command.log"
        progress_dir = self.settings.state_root / "progress"
        progress_dir.mkdir(parents=True, exist_ok=True)
        progress_path = progress_dir / f"{job_id}.json"
        progress_path.unlink(missing_ok=True)
        with log_path.open("wb") as log:
            process = subprocess.Popen(
                command,
                cwd=self.settings.project_root,
                env={
                    **os.environ,
                    "PYTHONUNBUFFERED": "1",
                    "LOWPOLY_PROGRESS_PATH": str(progress_path),
                },
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            while process.poll() is None:
                self._read_progress_file(job_id, progress_path)
                if cancel.is_set():
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait(timeout=5)
                    break
                time.sleep(0.1)
        self._read_progress_file(job_id, progress_path)
        progress_path.unlink(missing_ok=True)
        _truncate(log_path, self.settings.max_log_bytes)
        return int(process.returncode or 0), {
            "backend": f"{self.settings.runtime_profile}_subprocess",
            "argv": _redact_command(command),
        }
    def _collect_artifacts(self, job_id: str, binding: CudaBinding, output_dir: Path) -> list[dict[str, Any]]:
        artifacts = []
        for index, path in enumerate(sorted(output_dir.rglob("*"))):
            if not path.is_file():
                continue
            artifact_id = f"{job_id}:{index:04d}"
            relative = path.relative_to(output_dir).as_posix()
            artifact = {
                "schema_version": "1.0",
                "artifact_id": artifact_id,
                "name": relative,
                "kind": _kind(path),
                "uri": f"{self.settings.public_base_url}/v1/artifacts/{artifact_id}/content",
                "media_type": mimetypes.guess_type(path.name)[0] or "application/octet-stream",
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
                "created_at": utc_now(),
                "producer": {
                    "tool": binding.name,
                    "tool_version": binding.version,
                    "job_id": job_id,
                    "profile": self.settings.runtime_profile,
                },
            }
            artifacts.append(artifact)
            index_path = self.artifact_index_root / f"{job_id}_{index:04d}.json"
            index_path.write_text(
                json.dumps({"artifact": artifact, "job_id": job_id, "relative_path": relative}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return artifacts

    def _finish_failure(
        self,
        job: dict[str, Any],
        code: str,
        message: str,
        diagnostics: list[str],
        *,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
        artifacts: list[dict[str, Any]] | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> None:
        now = utc_now()
        job.update(
            status="failed",
            updated_at=now,
            finished_at=now,
            progress=1.0,
            diagnostics=[{"level": "error", "code": code, "message": item} for item in diagnostics],
            error={"code": code, "message": message, "retryable": retryable, "details": details or {}},
            artifacts=artifacts if artifacts is not None else job.get("artifacts", []),
            provenance={**job.get("provenance", {}), **(provenance or {})},
        )
        self._save(job)

    def _save(self, job: dict[str, Any]) -> None:
        path = self.jobs_root / f"{job['job_id']}.json"
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(job, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)

    def _find_idempotent(self, key: str) -> dict[str, Any] | None:
        for path in self.jobs_root.glob("*.json"):
            job = json.loads(path.read_text(encoding="utf-8"))
            if job.get("provenance", {}).get("idempotency_key") == key:
                return job
        return None

    @staticmethod
    def _validate_request(payload: dict[str, Any]) -> None:
        required = {"schema_version", "tool", "tool_version", "client_request_id", "inputs", "parameters"}
        missing = sorted(required - payload.keys())
        if missing:
            raise ValueError(f"missing request fields: {', '.join(missing)}")
        if payload.get("schema_version") != "1.0":
            raise ValueError("unsupported schema_version")
        if not isinstance(payload.get("inputs"), dict) or not isinstance(payload.get("parameters"), dict):
            raise ValueError("inputs and parameters must be objects")


def _subprocess_failure(output_dir: Path, exit_code: int) -> dict[str, Any]:
    """Preserve transient upstream failures across the subprocess boundary."""
    log_path = output_dir / "command.log"
    try:
        diagnostic = log_path.read_text(encoding="utf-8", errors="replace").casefold()
    except OSError:
        diagnostic = ""
    transient_markers = (
        "http 429", "http 502", "http 503", "http 504",
        "too many requests", "rate limit", "upstream load", "upstream_error",
        "temporarily unavailable", "上游负载已饱和", "请求过多",
    )
    retryable = any(marker in diagnostic for marker in transient_markers)
    return {
        "code": "upstream_temporarily_unavailable" if retryable else "tool_failed",
        "message": (
            "An upstream provider is temporarily unavailable"
            if retryable else f"DGX tool exited with code {exit_code}"
        ),
        "retryable": retryable,
        "details": {"log_artifact": "command.log", "exit_code": exit_code},
    }


def _lookup(payload: dict[str, Any], dotted: str) -> Any:
    value: Any = payload
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def _assign(payload: dict[str, Any], dotted: str, value: Any) -> None:
    target: dict[str, Any] = payload
    parts = dotted.split(".")
    for part in parts[:-1]:
        child = target.get(part)
        if not isinstance(child, dict):
            raise ValueError(f"cannot assign missing input field: {dotted}")
        target = child
    target[parts[-1]] = value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _kind(path: Path) -> str:
    return {
        ".glb": "model", ".obj": "model", ".svg": "dieline", ".pdf": "manual",
        ".json": "report", ".png": "image", ".jpg": "image", ".jpeg": "image", ".mp4": "video", ".log": "log",
    }.get(path.suffix.lower(), "file")


def _truncate(path: Path, maximum: int) -> None:
    if path.stat().st_size <= maximum:
        return
    with path.open("rb") as handle:
        handle.seek(-maximum, os.SEEK_END)
        tail = handle.read()
    path.write_bytes(b"[log truncated by DGX worker]\n" + tail)


def _redact_command(command: list[str]) -> list[str]:
    result = []
    for value in command:
        lowered = value.lower()
        result.append("<redacted>" if any(marker in lowered for marker in ("token=", "authorization=", "api_key=")) else value)
    return result
