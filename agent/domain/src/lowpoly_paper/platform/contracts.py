from __future__ import annotations

import hashlib
import mimetypes
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "1.0"
TERMINAL_STATUSES = {"succeeded", "failed", "cancelled"}
VALID_STATUSES = {"queued", "running", *TERMINAL_STATUSES}
MEDIA_TYPE_OVERRIDES = {".obj": "model/obj"}


class ContractError(ValueError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_job_request(payload: dict[str, Any]) -> dict[str, Any]:
    required = {"schema_version", "tool", "tool_version", "client_request_id", "inputs", "parameters"}
    missing = sorted(required - payload.keys())
    if missing:
        raise ContractError(f"missing request fields: {', '.join(missing)}")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ContractError(f"unsupported schema_version: {payload.get('schema_version')!r}")
    for key in ("tool", "tool_version", "client_request_id"):
        if not isinstance(payload.get(key), str) or not payload[key].strip():
            raise ContractError(f"{key} must be a non-empty string")
    if not isinstance(payload.get("inputs"), dict) or not isinstance(payload.get("parameters"), dict):
        raise ContractError("inputs and parameters must be objects")
    idempotency_key = payload.get("idempotency_key")
    if idempotency_key is not None and (not isinstance(idempotency_key, str) or not idempotency_key.strip()):
        raise ContractError("idempotency_key must be a non-empty string when present")
    return payload


def validate_job(job: dict[str, Any]) -> dict[str, Any]:
    if job.get("status") not in VALID_STATUSES:
        raise ContractError(f"invalid job status: {job.get('status')!r}")
    if job.get("schema_version") != SCHEMA_VERSION:
        raise ContractError("invalid job schema version")
    return job


def artifact_ref(
    path: Path,
    *,
    artifact_id: str,
    kind: str,
    producer: dict[str, Any],
    name: str | None = None,
) -> dict[str, Any]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_id": artifact_id,
        "name": name or path.name,
        "kind": kind,
        "uri": path.resolve().as_uri(),
        "media_type": MEDIA_TYPE_OVERRIDES.get(path.suffix.lower()) or mimetypes.guess_type(path.name)[0] or "application/octet-stream",
        "sha256": digest.hexdigest(),
        "size_bytes": path.stat().st_size,
        "created_at": utc_now(),
        "producer": producer,
    }
