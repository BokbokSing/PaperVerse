from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .config import WorkerSettings


TERMINAL = {"succeeded", "failed", "cancelled"}


class ProviderJobError(RuntimeError):
    def __init__(self, code: str, message: str, *, retryable: bool = False, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.details = details or {}


@dataclass(frozen=True)
class ProviderEndpoint:
    provider_id: str
    base_url: str
    token: str
    tools: dict[str, str]
    required: bool = True


class ProviderRegistry:
    def __init__(self, settings: WorkerSettings):
        self.settings = settings
        self._providers: dict[str, ProviderEndpoint] = {}
        self.diagnostics: list[str] = []
        path = settings.provider_registry_path
        if path is None:
            return
        if not path.is_file():
            self.diagnostics.append(f"provider registry not found: {path}")
            return
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != "1.0":
            raise ValueError("unsupported provider registry schema_version")
        for raw in payload.get("providers", []):
            provider_id = str(raw.get("provider_id") or "")
            if not provider_id or provider_id in self._providers:
                raise ValueError(f"invalid or duplicate provider_id: {provider_id!r}")
            base_url = os.environ.get(str(raw.get("base_url_env") or ""), str(raw.get("base_url_default") or "")).rstrip("/")
            if base_url:
                parsed = urllib.parse.urlparse(base_url)
                if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                    raise ValueError(f"invalid provider base URL for {provider_id}")
            token = os.environ.get(str(raw.get("token_env") or ""), "")
            tools = {str(item["name"]): str(item["version"]) for item in raw.get("tools", [])}
            if not tools:
                raise ValueError(f"provider {provider_id} has no tools")
            self._providers[provider_id] = ProviderEndpoint(
                provider_id=provider_id,
                base_url=base_url,
                token=token,
                tools=tools,
                required=bool(raw.get("required", True)),
            )

    def resolve(self, provider_id: str, tool: str, version: str) -> ProviderEndpoint:
        endpoint = self._providers.get(provider_id)
        if endpoint is None:
            raise ProviderJobError("provider_not_registered", f"provider is not registered: {provider_id}")
        if not endpoint.base_url:
            raise ProviderJobError("provider_not_configured", f"provider URL is not configured: {provider_id}")
        declared = endpoint.tools.get(tool)
        if declared != version:
            raise ProviderJobError(
                "provider_version_mismatch",
                f"provider {provider_id} declares {tool}={declared!r}, requested {version!r}",
            )
        return endpoint

    def configuration_diagnostics(self, provider_id: str, tool: str, version: str) -> list[str]:
        try:
            self.resolve(provider_id, tool, version)
        except ProviderJobError as exc:
            return [str(exc)]
        return []


class ProviderClient:
    def __init__(self, settings: WorkerSettings):
        self.settings = settings

    def probe(self, endpoint: ProviderEndpoint, tool: str, version: str) -> list[str]:
        try:
            health = self._json("GET", endpoint, "/healthz", None, timeout=min(3.0, self.settings.provider_timeout_seconds), authorized=False)
            if health.get("ok") is not True:
                return [f"provider health failed: {endpoint.provider_id}"]
            if health.get("role") != "provider" or health.get("provider_id") != endpoint.provider_id:
                return [f"provider identity mismatch: expected {endpoint.provider_id}"]
            if health.get("profile") != self.settings.runtime_profile:
                return [
                    f"provider profile mismatch: expected {self.settings.runtime_profile}, "
                    f"got {health.get('profile')!r}"
                ]
            capabilities = self._json(
                "GET",
                endpoint,
                "/v1/capabilities",
                None,
                timeout=min(45.0, self.settings.provider_timeout_seconds),
            )
            if capabilities.get("profile") != self.settings.runtime_profile:
                return [f"provider capability profile mismatch: expected {self.settings.runtime_profile}"]
            matches = [item for item in capabilities.get("tools", []) if item.get("name") == tool]
            if not matches:
                return [f"provider {endpoint.provider_id} does not expose {tool}"]
            candidate = matches[0]
            if candidate.get("version") != version:
                return [f"provider {endpoint.provider_id} version mismatch for {tool}"]
            if candidate.get("available") is False:
                return [str(item) for item in candidate.get("diagnostics", [])] or [f"provider tool unavailable: {tool}"]
            return []
        except ProviderJobError as exc:
            return [str(exc)]

    def execute(
        self,
        endpoint: ProviderEndpoint,
        payload: dict[str, Any],
        output_dir: Path,
        cancel: threading.Event,
        *,
        timeout: float | None = None,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        remote = self._json("POST", endpoint, "/v1/jobs", payload, timeout=min(30.0, self.settings.provider_timeout_seconds))
        if progress_callback is not None:
            progress_callback(remote)
        remote_job_id = str(remote.get("job_id") or "")
        if not remote_job_id:
            raise ProviderJobError("provider_invalid_response", "provider did not return job_id")
        deadline = time.monotonic() + (timeout or self.settings.provider_timeout_seconds)
        cancel_sent = False
        while remote.get("status") not in TERMINAL:
            if time.monotonic() >= deadline:
                self._json("POST", endpoint, f"/v1/jobs/{remote_job_id}/cancel", {}, timeout=10.0)
                raise ProviderJobError(
                    "provider_timeout",
                    f"provider job exceeded timeout: {endpoint.provider_id}/{remote_job_id}",
                    retryable=True,
                )
            if cancel.is_set() and not cancel_sent:
                self._json("POST", endpoint, f"/v1/jobs/{remote_job_id}/cancel", {}, timeout=10.0)
                cancel_sent = True
            time.sleep(self.settings.provider_poll_seconds)
            remote = self._json("GET", endpoint, f"/v1/jobs/{remote_job_id}", None, timeout=30.0)
            if progress_callback is not None:
                progress_callback(remote)
        (output_dir / "provider_job.json").write_text(json.dumps(remote, ensure_ascii=False, indent=2), encoding="utf-8")
        downloaded_artifacts = []
        for index, artifact in enumerate(remote.get("artifacts", [])):
            downloaded_artifacts.append(
                self._download_artifact(endpoint, artifact, output_dir, index).name
            )
        if remote.get("status") == "failed":
            error = remote.get("error") or {}
            raise ProviderJobError(
                str(error.get("code") or "provider_job_failed"),
                str(error.get("message") or f"provider job failed: {endpoint.provider_id}"),
                retryable=bool(error.get("retryable", False)),
                details={
                    "provider_id": endpoint.provider_id,
                    "remote_job_id": remote_job_id,
                    "remote_error": error,
                    "remote_provenance": remote.get("provenance", {}),
                    "downloaded_diagnostic_artifacts": downloaded_artifacts,
                },
            )
        if remote.get("status") == "cancelled" and not cancel.is_set():
            raise ProviderJobError(
                "provider_job_cancelled",
                f"provider cancelled the job: {endpoint.provider_id}/{remote_job_id}",
                retryable=True,
            )
        return {
            "backend": "provider_http",
            "provider_id": endpoint.provider_id,
            "provider_base": endpoint.base_url,
            "remote_job_id": remote_job_id,
            "remote_status": remote.get("status"),
            "remote_provenance": remote.get("provenance", {}),
        }

    def _json(
        self,
        method: str,
        endpoint: ProviderEndpoint,
        path: str,
        payload: dict[str, Any] | None,
        *,
        timeout: float,
        authorized: bool = True,
    ) -> dict[str, Any]:
        headers = {"Accept": "application/json"}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        if authorized and endpoint.token:
            headers["Authorization"] = f"Bearer {endpoint.token}"
        request = urllib.request.Request(
            f"{endpoint.base_url}{path}",
            data=None if payload is None else json.dumps(payload).encode("utf-8"),
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
                if not isinstance(result, dict):
                    raise ProviderJobError("provider_invalid_response", "provider response must be a JSON object")
                return result
        except ProviderJobError:
            raise
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:1000]
            raise ProviderJobError(
                "provider_http_error",
                f"provider HTTP {exc.code}: {body}",
                retryable=exc.code >= 500,
                details={"provider_id": endpoint.provider_id, "status": exc.code},
            ) from exc
        except Exception as exc:
            message = str(exc).replace(endpoint.token, "<redacted>") if endpoint.token else str(exc)
            raise ProviderJobError(
                "provider_transport_error",
                f"{type(exc).__name__}: {message}",
                retryable=True,
                details={"provider_id": endpoint.provider_id},
            ) from exc

    def _download_artifact(self, endpoint: ProviderEndpoint, artifact: dict[str, Any], output_dir: Path, index: int) -> Path:
        raw_uri = str(artifact.get("uri") or "")
        uri = urllib.parse.urljoin(f"{endpoint.base_url}/", raw_uri)
        expected_origin = urllib.parse.urlparse(endpoint.base_url)
        actual = urllib.parse.urlparse(uri)
        if (actual.scheme, actual.netloc) != (expected_origin.scheme, expected_origin.netloc):
            raise ProviderJobError("provider_artifact_origin_rejected", f"artifact URI is outside provider origin: {raw_uri}")
        declared_size = int(artifact.get("size_bytes") or 0)
        if declared_size > self.settings.max_provider_artifact_bytes:
            raise ProviderJobError("provider_artifact_too_large", f"provider artifact exceeds size limit: {declared_size}")
        declared_name = Path(str(artifact.get("name") or "")).name
        basename = declared_name or Path(urllib.parse.unquote(actual.path)).name or "artifact.bin"
        basename = re.sub(r"[^A-Za-z0-9._-]+", "_", basename)[:120] or "artifact.bin"
        target = output_dir / f"provider_{index:04d}_{basename}"
        headers = {"Authorization": f"Bearer {endpoint.token}"} if endpoint.token else {}
        request = urllib.request.Request(uri, headers=headers, method="GET")
        digest = hashlib.sha256()
        size = 0
        try:
            with urllib.request.urlopen(request, timeout=self.settings.provider_timeout_seconds) as response, target.open("wb") as handle:
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > self.settings.max_provider_artifact_bytes:
                        raise ProviderJobError("provider_artifact_too_large", "provider artifact exceeded streaming size limit")
                    digest.update(chunk)
                    handle.write(chunk)
        except ProviderJobError:
            target.unlink(missing_ok=True)
            raise
        except urllib.error.HTTPError as exc:
            target.unlink(missing_ok=True)
            raise ProviderJobError(
                "provider_artifact_http_error",
                f"provider artifact HTTP {exc.code}",
                retryable=exc.code >= 500,
                details={"provider_id": endpoint.provider_id, "status": exc.code},
            ) from exc
        except Exception as exc:
            target.unlink(missing_ok=True)
            message = str(exc).replace(endpoint.token, "<redacted>") if endpoint.token else str(exc)
            raise ProviderJobError(
                "provider_artifact_transport_error",
                f"{type(exc).__name__}: {message}",
                retryable=True,
                details={"provider_id": endpoint.provider_id},
            ) from exc
        expected_sha = str(artifact.get("sha256") or "").lower()
        if declared_size and size != declared_size:
            target.unlink(missing_ok=True)
            raise ProviderJobError("provider_artifact_size_mismatch", f"provider artifact size mismatch: {size} != {declared_size}")
        if expected_sha and digest.hexdigest() != expected_sha:
            target.unlink(missing_ok=True)
            raise ProviderJobError("provider_artifact_checksum_mismatch", "provider artifact SHA-256 mismatch")
        return target
