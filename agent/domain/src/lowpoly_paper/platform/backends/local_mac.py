from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from ..catalog import ToolCatalog
from ..config import PlatformSettings
from ..contracts import artifact_ref
from .base import BackendResult, ExecutionRequest


_PLACEHOLDER = re.compile(r"\$\{([^{}]+)\}")


class LocalMacBackend:
    def __init__(self, settings: PlatformSettings, catalog: ToolCatalog):
        self.settings = settings
        self.catalog = catalog

    def execute(self, request: ExecutionRequest, cancel_event: threading.Event) -> BackendResult:
        binding = request.tool.binding("mac_local")
        try:
            self._validate_paths(binding, request.payload)
            if binding.get("kind") == "builtin":
                return self._execute_builtin(request)
            if binding.get("kind") != "subprocess":
                raise ValueError(f"unsupported mac binding kind: {binding.get('kind')!r}")
            return self._execute_subprocess(request, binding, cancel_event)
        except Exception as exc:
            return BackendResult(
                status="failed",
                error={"code": "local_execution_error", "message": str(exc), "retryable": False, "details": {}},
                provenance={"backend": "local_mac"},
            )

    def _execute_builtin(self, request: ExecutionRequest) -> BackendResult:
        request.output_dir.mkdir(parents=True, exist_ok=True)
        producer = self._producer(request)
        if request.tool.name == "system.preflight":
            report = request.output_dir / "preflight.json"
            report.write_text(
                json.dumps(
                    {"schema_version": "1.0", "profile": "mac_local", "status": "succeeded"},
                    indent=2,
                ),
                encoding="utf-8",
            )
            artifacts = [artifact_ref(report, artifact_id=f"{request.job_id}:preflight", kind="report", producer=producer)]
        elif request.tool.name == "artifact.inspect":
            source = Path(str(request.payload["inputs"]["path"])).expanduser().resolve()
            artifacts = [artifact_ref(source, artifact_id=f"{request.job_id}:inspect", kind="inspection", producer=producer)]
        else:
            raise ValueError(f"unsupported builtin tool: {request.tool.name}")
        return BackendResult(status="succeeded", artifacts=artifacts, provenance={"backend": "local_mac"})

    def _execute_subprocess(
        self,
        request: ExecutionRequest,
        binding: dict[str, Any],
        cancel_event: threading.Event,
    ) -> BackendResult:
        request.output_dir.mkdir(parents=True, exist_ok=True)
        executable = str(binding.get("executable", "python3"))
        executable_path = self.settings.project_root / executable
        command = [str(executable_path) if executable_path.is_file() else executable]
        if binding.get("script"):
            command.append(str((self.settings.project_root / str(binding["script"])).resolve()))
        command.extend(_expand_argv(binding, {**request.payload, "_job_output_dir": str(request.output_dir)}))
        process = subprocess.Popen(
            command,
            cwd=self.settings.project_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + request.tool.timeout_seconds
        while process.poll() is None:
            if cancel_event.is_set() or time.monotonic() >= deadline:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                code = "cancelled" if cancel_event.is_set() else "tool_timeout"
                status = "cancelled" if cancel_event.is_set() else "failed"
                return BackendResult(
                    status=status,
                    error={"code": code, "message": f"local tool {code}", "retryable": code == "tool_timeout", "details": {}},
                    provenance={"backend": "local_mac", "command": command},
                )
            time.sleep(0.05)
        stdout, stderr = process.communicate()
        diagnostics = []
        if stdout:
            diagnostics.append({"level": "info", "code": "stdout", "message": stdout[-self.settings.max_log_bytes :]})
        if stderr:
            diagnostics.append({"level": "error" if process.returncode else "warning", "code": "stderr", "message": stderr[-self.settings.max_log_bytes :]})
        if process.returncode:
            return BackendResult(
                status="failed",
                exit_code=process.returncode,
                diagnostics=diagnostics,
                error={"code": "tool_failed", "message": f"local tool exited with {process.returncode}", "retryable": False, "details": {}},
                provenance={"backend": "local_mac", "command": command},
            )
        artifacts = self._collect_artifacts(request)
        return BackendResult(
            status="succeeded",
            exit_code=0,
            diagnostics=diagnostics,
            artifacts=artifacts,
            provenance={"backend": "local_mac", "command": command},
        )

    def _collect_artifacts(self, request: ExecutionRequest) -> list[dict[str, Any]]:
        paths: list[Path] = []
        result_path = request.output_dir / "tool_result.json"
        if result_path.is_file():
            result = json.loads(result_path.read_text(encoding="utf-8"))
            for relative in result.get("artifacts", {}).values():
                candidate = (request.output_dir / str(relative)).resolve()
                if candidate.is_file() and request.output_dir.resolve() in candidate.parents:
                    paths.append(candidate)
        if not paths:
            paths = [path for path in request.output_dir.rglob("*") if path.is_file()]
        producer = self._producer(request)
        return [
            artifact_ref(path, artifact_id=f"{request.job_id}:{index}", kind="output", producer=producer)
            for index, path in enumerate(sorted(set(paths)), start=1)
        ]

    def _validate_paths(self, binding: dict[str, Any], payload: dict[str, Any]) -> None:
        for dotted in binding.get("path_fields", []):
            value = _lookup(payload, str(dotted))
            if value not in {None, ""}:
                self._ensure_allowed(Path(str(value)))
        for dotted in binding.get("path_list_fields", []):
            values = _lookup(payload, str(dotted))
            if not isinstance(values, list) or not values:
                raise ValueError(f"missing path list field: {dotted}")
            for value in values:
                self._ensure_allowed(Path(str(value)))

    def _ensure_allowed(self, path: Path) -> None:
        resolved = path.expanduser().resolve()
        roots = tuple(root.expanduser().resolve() for root in self.settings.allowed_input_roots)
        if not any(resolved == root or root in resolved.parents for root in roots):
            raise ValueError(f"input path is outside allowlisted roots: {resolved}")
        if not resolved.exists():
            raise ValueError(f"input path does not exist: {resolved}")

    @staticmethod
    def _producer(request: ExecutionRequest) -> dict[str, Any]:
        return {"tool": request.tool.name, "tool_version": request.tool.version, "job_id": request.job_id, "profile": "mac_local"}


def _lookup(payload: dict[str, Any], dotted: str, default: Any = None) -> Any:
    if dotted == "job.output_dir":
        return payload.get("_job_output_dir", default)
    value: Any = payload
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def _expand_argv(binding: dict[str, Any], payload: dict[str, Any]) -> list[str]:
    argv: list[str] = []
    for item in binding.get("argv", []):
        exact = _PLACEHOLDER.fullmatch(str(item))
        if not exact:
            argv.append(_expand_composite(str(item), payload))
            continue
        expression = exact.group(1)
        dotted, separator, default = expression.partition("|")
        spread = dotted.endswith("...")
        dotted = dotted[:-3] if spread else dotted
        value = _lookup(payload, dotted, default if separator else None)
        if spread:
            if not isinstance(value, list):
                raise ValueError(f"{dotted} must be a list")
            argv.extend(str(entry) for entry in value)
        elif value not in {None, ""}:
            argv.append(str(value))
    for optional in binding.get("optional_argv", []):
        value = _lookup(payload, str(optional["value"]))
        if value not in {None, ""}:
            argv.extend((str(optional["flag"]), str(value)))
    return argv


def _expand_composite(template: str, payload: dict[str, Any]) -> str:
    def replace(match: re.Match[str]) -> str:
        dotted, separator, default = match.group(1).partition("|")
        value = _lookup(payload, dotted, default if separator else None)
        if value is None or isinstance(value, (list, dict, tuple, set)):
            raise ValueError(f"invalid composite argument value: {dotted}")
        return str(value)

    return _PLACEHOLDER.sub(replace, template)
