from __future__ import annotations

import json
import time
from typing import Any
from urllib.parse import urlencode
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class GatewayError(RuntimeError):
    def __init__(self, message: str, *, code: str = "gateway_error", retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.retryable = retryable


class GatewayClient:
    def __init__(self, base_url: str, *, token: str = "", timeout: float = 30.0, poll_seconds: float = 0.5):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.poll_seconds = poll_seconds

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/healthz")

    def capabilities(self) -> dict[str, Any]:
        return self._request("GET", "/v1/capabilities")

    def submit(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/v1/jobs", payload)

    def get_job(self, job_id: str) -> dict[str, Any]:
        return self._request("GET", f"/v1/jobs/{job_id}")

    def cancel(self, job_id: str) -> dict[str, Any]:
        return self._request("POST", f"/v1/jobs/{job_id}/cancel", {})

    def submit_dag(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/v1/dags", payload)

    def get_dag(self, dag_id: str) -> dict[str, Any]:
        return self._request("GET", f"/v1/dags/{dag_id}")

    def cancel_dag(self, dag_id: str) -> dict[str, Any]:
        return self._request("POST", f"/v1/dags/{dag_id}/cancel", {})

    def hold_run_artifacts(self, run_id: str, *, reason: str = "approved release") -> dict[str, Any]:
        return self._request("POST", f"/v1/runs/{run_id}/artifacts/hold", {"reason": reason})

    def list_jobs(self, *, client_request_id_prefix: str, limit: int = 100) -> dict[str, Any]:
        query = urlencode({
            "client_request_id_prefix": client_request_id_prefix,
            "limit": min(200, max(1, int(limit))),
        })
        return self._request("GET", f"/v1/jobs?{query}")

    def list_run_jobs(self, run_id: str, *, limit: int = 100) -> dict[str, Any]:
        normalized = str(run_id or "")
        if not normalized or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for character in normalized):
            raise ValueError("invalid run id")
        query = urlencode({"limit": min(200, max(1, int(limit)))})
        return self._request("GET", f"/v1/runs/{normalized}/jobs?{query}")

    def wait(self, job_id: str, *, timeout: float = 120.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self.get_job(job_id)
            if job.get("status") in {"succeeded", "failed", "cancelled", "timed_out"}:
                return job
            time.sleep(self.poll_seconds)
        raise GatewayError(f"gateway job {job_id} did not finish before timeout", code="gateway_timeout", retryable=True)

    def artifact_metadata(self, artifact_id: str) -> dict[str, Any]:
        return self._request("GET", f"/v1/artifacts/{artifact_id}")

    def artifact_content(self, artifact_id: str, *, max_bytes: int | None = None) -> tuple[bytes, str, bool]:
        return self._request_bytes("GET", f"/v1/artifacts/{artifact_id}/content", max_bytes=max_bytes)

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Accept": "application/json"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = Request(self.base_url + path, data=data, headers=headers, method=method)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            try:
                error = json.loads(body).get("error", {})
            except json.JSONDecodeError:
                error = {}
            raise GatewayError(
                error.get("message") or f"gateway returned HTTP {exc.code}",
                code=error.get("code") or "gateway_http_error",
                retryable=bool(error.get("retryable")),
            ) from exc
        except (URLError, OSError) as exc:
            reason = getattr(exc, "reason", str(exc))
            raise GatewayError(f"gateway unavailable: {reason}", code="gateway_unavailable", retryable=True) from exc

    def _request_bytes(self, method: str, path: str, *, max_bytes: int | None = None) -> tuple[bytes, str, bool]:
        headers = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = Request(self.base_url + path, headers=headers, method=method)
        try:
            with urlopen(request, timeout=self.timeout) as response:
                if max_bytes is None:
                    return response.read(), response.headers.get_content_type(), False
                bounded = max(1, int(max_bytes))
                data = response.read(bounded + 1)
                return data[:bounded], response.headers.get_content_type(), len(data) > bounded
        except (HTTPError, URLError, OSError) as exc:
            raise GatewayError(f"artifact content unavailable: {exc}", code="artifact_unavailable", retryable=False) from exc
