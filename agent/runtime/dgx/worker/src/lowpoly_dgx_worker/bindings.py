from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import WorkerSettings


_PLACEHOLDER = re.compile(r"\$\{([^{}]+)\}")


def lookup(payload: dict[str, Any], dotted: str, default: Any = None) -> Any:
    if dotted == "job.output_dir":
        return payload.get("_job_output_dir", default)
    value: Any = payload
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def expand_argv(binding: dict[str, Any], payload: dict[str, Any]) -> list[str]:
    argv: list[str] = []
    for item in binding.get("argv", []):
        if not isinstance(item, str):
            argv.append(str(item))
            continue
        exact = _PLACEHOLDER.fullmatch(item)
        if not exact:
            argv.append(_expand_composite_arg(item, payload))
            continue
        expression = exact.group(1)
        dotted, separator, default = expression.partition("|")
        spread = dotted.endswith("...")
        if spread:
            dotted = dotted[:-3]
        value = lookup(payload, dotted, default if separator else None)
        if spread:
            if not isinstance(value, list):
                raise ValueError(f"{dotted} must be a list")
            argv.extend(str(entry) for entry in value)
        elif value not in {None, ""}:
            argv.append(str(value))
    for optional in binding.get("optional_argv", []):
        value = lookup(payload, str(optional["value"]))
        if value not in {None, ""}:
            argv.extend((str(optional["flag"]), str(value)))
    return argv


def _expand_composite_arg(template: str, payload: dict[str, Any]) -> str:
    def replace(match: re.Match[str]) -> str:
        expression = match.group(1)
        dotted, separator, default = expression.partition("|")
        if dotted.endswith("..."):
            raise ValueError(f"{dotted[:-3]} list expansion must occupy a complete argument")
        value = lookup(payload, dotted, default if separator else None)
        if value is None:
            raise ValueError(f"missing composite argument value: {dotted}")
        if isinstance(value, (list, dict, tuple, set)):
            raise ValueError(f"{dotted} must be a scalar in a composite argument")
        return str(value)

    return _PLACEHOLDER.sub(replace, template)


@dataclass(frozen=True)
class CudaBinding:
    raw: dict[str, Any]

    @property
    def name(self) -> str:
        return str(self.raw["name"])

    @property
    def version(self) -> str:
        return str(self.raw["version"])


class BindingCatalog:
    def __init__(self, settings: WorkerSettings):
        self.settings = settings
        payload = json.loads(settings.bindings_path.read_text(encoding="utf-8"))
        if payload.get("schema_version") != "1.0" or payload.get("profile") != settings.runtime_profile:
            raise ValueError(f"binding catalog profile must be {settings.runtime_profile}")
        if settings.role == "provider" and payload.get("provider_id") != settings.provider_id:
            raise ValueError(
                "provider binding catalog identity must match LOWPOLY_PROVIDER_ID: "
                f"{payload.get('provider_id')!r} != {settings.provider_id!r}"
            )
        raw_bindings = list(payload.get("tools", []))
        # In the agentd architecture this worker is only the deterministic
        # execution provider. Model ToolJobs are routed by agentd directly to
        # their owning Provider, so this process must not re-probe or proxy them.
        if settings.role == "orchestrator" and settings.agentd_execution_provider:
            raw_bindings = [item for item in raw_bindings if item.get("kind") != "provider_http"]
        bindings = [CudaBinding(item) for item in raw_bindings]
        if len({item.name for item in bindings}) != len(bindings):
            raise ValueError("duplicate tool binding")
        if settings.role == "provider" and any(item.raw.get("kind") == "provider_http" for item in bindings):
            raise ValueError("provider role cannot contain provider_http bindings")
        for item in bindings:
            if item.raw.get("kind") == "provider_http" and not item.raw.get("provider_id"):
                raise ValueError(f"provider_http binding requires provider_id: {item.name}")
        self._bindings = {item.name: item for item in bindings}

    def get(self, name: str) -> CudaBinding:
        try:
            return self._bindings[name]
        except KeyError as exc:
            raise ValueError(f"unknown tool: {name}") from exc

    def all(self) -> list[CudaBinding]:
        return list(self._bindings.values())

    def capability(self, binding: CudaBinding) -> dict[str, Any]:
        raw = binding.raw
        reasons: list[str] = []
        executable = self.executable(binding)
        if raw.get("kind") == "subprocess" and not _command_exists(executable, self.settings.project_root):
            reasons.append(f"executable not found: {executable}")
        script = raw.get("script")
        if script and not (self.settings.project_root / str(script)).is_file():
            reasons.append(f"script not found: {script}")
        for relative in raw.get("required_paths", []):
            if not (self.settings.project_root / str(relative)).exists():
                reasons.append(f"required model/runtime path not found: {relative}")
        for command in raw.get("required_commands", []):
            if not _command_exists(str(command), self.settings.project_root):
                reasons.append(f"required command not found: {command}")
        modules = [str(value) for value in raw.get("required_python_modules", []) if str(value)]
        if modules:
            paths = [
                str((self.settings.project_root / str(value)).resolve())
                for value in raw.get("required_python_paths", [])
            ]
            missing = _missing_python_modules(executable, modules, paths, self.settings.project_root)
            reasons.extend(f"required Python module not importable: {module}" for module in missing)
        required_any_env = [str(name) for name in raw.get("required_any_env", []) if str(name)]
        if required_any_env and not any(os.environ.get(name, "") for name in required_any_env):
            reasons.append("one required credential environment must be configured: " + ", ".join(required_any_env))
        return {
            "name": binding.name,
            "version": binding.version,
            "profile": self.settings.runtime_profile,
            "available": not reasons,
            "diagnostics": reasons,
            "binding_kind": raw.get("kind"),
        }

    def executable(self, binding: CudaBinding) -> str:
        raw = binding.raw
        env_name = str(raw.get("executable_env") or "")
        return os.environ.get(env_name, str(raw.get("executable_default") or "python3")) if env_name else str(raw.get("executable_default") or "python3")

    def command(self, binding: CudaBinding, payload: dict[str, Any], output_dir: Path) -> list[str]:
        raw = binding.raw
        if raw.get("kind") != "subprocess":
            raise ValueError(f"binding is not a subprocess: {binding.name}")
        command = [self.executable(binding)]
        if raw.get("script"):
            command.append(str((self.settings.project_root / str(raw["script"])).resolve()))
        command.extend(expand_argv(raw, {**payload, "_job_output_dir": str(output_dir)}))
        return command

    def validate_paths(self, binding: CudaBinding, payload: dict[str, Any]) -> None:
        for dotted in binding.raw.get("path_fields", []):
            value = lookup(payload, str(dotted))
            if value in {None, ""}:
                continue
            _ensure_allowed(Path(str(value)), self.settings.allowed_input_roots)
        for dotted in binding.raw.get("path_list_fields", []):
            values = lookup(payload, str(dotted))
            if not isinstance(values, list) or not values:
                raise ValueError(f"missing path list field: {dotted}")
            for value in values:
                _ensure_allowed(Path(str(value)), self.settings.allowed_input_roots)


def _command_exists(command: str, project_root: Path) -> bool:
    candidate = Path(command)
    if not candidate.is_absolute():
        candidate = project_root / candidate
    return candidate.is_file() or shutil.which(command) is not None


def _missing_python_modules(executable: str, modules: list[str], paths: list[str], project_root: Path) -> list[str]:
    failed: list[str] = []
    for module in modules:
        # Capability discovery must stay side-effect free and bounded. Importing a
        # model package can initialize CUDA or load checkpoints merely because a
        # client requested /v1/capabilities. Full imports are covered by image
        # build checks and happen naturally when the ToolJob executes.
        probe = (
            "import importlib.util,sys;"
            + f"sys.path[:0]={paths!r};"
            + f"raise SystemExit(0 if importlib.util.find_spec({module!r}) else 1)"
        )
        try:
            result = subprocess.run(
                [executable, "-c", probe],
                cwd=project_root,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return modules
        if result.returncode != 0:
            failed.append(module)
    return failed


def _ensure_allowed(path: Path, roots: tuple[Path, ...]) -> Path:
    resolved = path.expanduser().resolve()
    if not any(resolved == root or root in resolved.parents for root in roots):
        raise ValueError(f"input path is outside allowlisted DGX roots: {resolved}")
    if not resolved.exists():
        raise ValueError(f"input path does not exist: {resolved}")
    return resolved
