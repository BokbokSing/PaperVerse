from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Optional

from ..config import PlatformSettings
from .base import BackendResult, ExecutionRequest


Transport = Callable[[str, str, Optional[dict[str, Any]], dict[str, str], float], dict[str, Any]]


def _urllib_transport(method: str, url: str, payload: dict[str, Any] | None, headers: dict[str, str], timeout: float) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"DGX API HTTP {exc.code}: {body[:500]}") from exc


class DgxHttpBackend:
    def __init__(self, settings: PlatformSettings, transport: Transport | None = None):
        self.settings = settings
        self.transport = transport or _urllib_transport

    def capabilities(self) -> dict[str, Any]:
        base_url = self.settings.remote_base_url
        if not base_url:
            raise RuntimeError("remote orchestrator API is not configured")
        headers = {"Accept": "application/json"}
        if self.settings.remote_token:
            headers["Authorization"] = f"Bearer {self.settings.remote_token}"
        return self.transport("GET", f"{base_url}/v1/capabilities", None, headers, self.settings.dgx_timeout_seconds)

    def execute(self, request: ExecutionRequest, cancel_event: threading.Event) -> BackendResult:
        base_url = self.settings.remote_base_url
        token = self.settings.remote_token
        backend_name = "dgx_http" if self.settings.profile == "dgx_cuda" and not self.settings.orchestrator_base_url else "remote_orchestrator_http"
        if not base_url:
            code = "dgx_not_configured" if self.settings.profile == "dgx_cuda" else "remote_orchestrator_not_configured"
            return BackendResult(status="failed", error={"code": code, "message": "remote orchestrator API is not configured", "retryable": False, "details": {}})
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            remote = self.transport("POST", f"{base_url}/v1/jobs", request.payload, headers, self.settings.dgx_timeout_seconds)
            if request.progress_callback is not None:
                request.progress_callback(remote)
            remote_job_id = str(remote["job_id"])
            deadline = time.monotonic() + request.tool.timeout_seconds
            cancel_sent = False
            while remote.get("status") not in {"succeeded", "failed", "cancelled"}:
                if time.monotonic() >= deadline:
                    self.transport("POST", f"{base_url}/v1/jobs/{remote_job_id}/cancel", {}, headers, self.settings.dgx_timeout_seconds)
                    return BackendResult(
                        status="failed",
                        remote_job_id=remote_job_id,
                        error={"code": "tool_timeout", "message": "remote job exceeded its declared timeout", "retryable": True, "details": {}},
                        provenance={"backend": backend_name, "remote_base": base_url},
                    )
                if cancel_event.is_set() and not cancel_sent:
                    self.transport("POST", f"{base_url}/v1/jobs/{remote_job_id}/cancel", {}, headers, self.settings.dgx_timeout_seconds)
                    cancel_sent = True
                time.sleep(self.settings.dgx_poll_seconds)
                remote = self.transport("GET", f"{base_url}/v1/jobs/{remote_job_id}", None, headers, self.settings.dgx_timeout_seconds)
                if request.progress_callback is not None:
                    request.progress_callback(remote)
            return BackendResult(
                status=remote["status"],
                diagnostics=list(remote.get("diagnostics", [])),
                artifacts=list(remote.get("artifacts", [])),
                provenance={"backend": backend_name, "remote_base": base_url, "remote_profile": remote.get("profile"), "remote_provenance": remote.get("provenance", {})},
                error=remote.get("error"),
                remote_job_id=remote_job_id,
            )
        except Exception as exc:
            message = str(exc)
            if token:
                message = message.replace(token, "<redacted>")
            code = "dgx_transport_error" if backend_name == "dgx_http" else "remote_orchestrator_transport_error"
            return BackendResult(status="failed", error={"code": code, "message": message, "retryable": True, "details": {}}, provenance={"backend": backend_name})
