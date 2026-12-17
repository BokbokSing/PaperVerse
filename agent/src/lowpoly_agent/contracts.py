from __future__ import annotations

import json
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{7,63}$")
EVENT_TYPES = {
    "plan",
    "observation",
    "tool_submission",
    "tool_progress",
    "artifact_publication",
    "decision",
    "approval_request",
    "user_decision",
    "gate_result",
    "handoff",
    "failure",
    "cancellation",
    "completion",
    "diagnostic",
}
STAGES = (
    "provide_object",
    "confirm_subject",
    "inspect_3d",
    "design_papercraft",
    "print_assemble",
)


class ContractError(ValueError):
    pass


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(8)}"


def require_id(value: Any, field: str) -> str:
    text = str(value or "")
    if not ID_PATTERN.fullmatch(text):
        raise ContractError(f"{field} is invalid")
    return text


def validate_event(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ContractError("event must be an object")
    event_type = str(payload.get("event_type", ""))
    if event_type not in EVENT_TYPES:
        raise ContractError(f"unsupported event_type: {event_type}")
    stage = str(payload.get("stage", ""))
    if stage and stage not in STAGES:
        raise ContractError(f"unsupported stage: {stage}")
    result = dict(payload)
    result["agent_role"] = str(result.get("agent_role") or "system")
    result["stage"] = stage or "provide_object"
    result["attempt"] = max(1, int(result.get("attempt", 1)))
    result["payload"] = dict(result.get("payload") or {})
    return result


def load_schema_set(root: Path) -> dict[str, dict[str, Any]]:
    schemas: dict[str, dict[str, Any]] = {}
    for path in sorted(root.glob("*.json")):
        schemas[path.name] = json.loads(path.read_text(encoding="utf-8"))
    return schemas

