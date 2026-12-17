from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from ..catalog import ToolSpec


@dataclass(frozen=True)
class ExecutionRequest:
    job_id: str
    tool: ToolSpec
    payload: dict[str, Any]
    output_dir: Path
    progress_callback: Callable[[dict[str, Any]], None] | None = None


@dataclass
class BackendResult:
    status: str
    exit_code: int | None = None
    diagnostics: list[dict[str, Any]] = field(default_factory=list)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] | None = None
    remote_job_id: str | None = None


class ExecutionBackend(Protocol):
    def execute(self, request: ExecutionRequest, cancel_event: threading.Event) -> BackendResult: ...
