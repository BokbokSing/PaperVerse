from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any


REQUIRED_RUNTIME_KEYS = {
    "provider_id", "enabled_on_mac", "environment_path", "bootstrap_environment",
    "dependency_group", "mac_device", "dgx_device", "operator_probe",
    "minimum_forward", "benchmark_runner", "result_schema",
}
RUN_MODES = {"operator_probe", "minimum_forward", "benchmark_runner"}


class ProviderRuntimeError(RuntimeError):
    pass


def load_provider_runtime_registry(path: Path | str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_provider_runtime_registry(payload)
    return payload


def validate_provider_runtime_registry(payload: dict[str, Any]) -> None:
    if payload.get("schema_version") != "v1.15":
        raise ValueError("provider runtime registry schema_version must be v1.15")
    if payload.get("protocol_version") != "reconstruction-provider-v1":
        raise ValueError("unsupported provider runtime protocol")
    providers = payload.get("providers")
    if not isinstance(providers, list) or not providers:
        raise ValueError("provider runtime registry requires providers")
    ids: set[str] = set()
    for runtime in providers:
        missing = REQUIRED_RUNTIME_KEYS - set(runtime)
        if missing:
            raise ValueError(f"runtime {runtime.get('provider_id')} missing keys: {sorted(missing)}")
        provider_id = str(runtime["provider_id"])
        if not provider_id or provider_id in ids:
            raise ValueError(f"duplicate or empty runtime provider id: {provider_id}")
        ids.add(provider_id)
        for mode in RUN_MODES:
            command = runtime[mode]
            if not isinstance(command, list) or not all(isinstance(item, str) for item in command):
                raise ValueError(f"runtime {provider_id} has invalid {mode} command")
        if runtime["enabled_on_mac"] and not runtime["environment_path"]:
            raise ValueError(f"enabled Mac runtime {provider_id} requires environment_path")


def inspect_provider_environment(
    runtime: dict[str, Any], *, project_root: Path | str
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    environment_path = root / runtime["environment_path"] if runtime["environment_path"] else None
    interpreter = environment_path / "bin/python" if environment_path else None
    report: dict[str, Any] = {
        "provider_id": runtime["provider_id"],
        "environment_path": environment_path.as_posix() if environment_path else "",
        "environment_exists": bool(environment_path and environment_path.is_dir()),
        "interpreter": interpreter.as_posix() if interpreter else "",
        "interpreter_exists": bool(interpreter and interpreter.is_file()),
        "configured_mac_device": runtime["mac_device"],
    }
    if not interpreter or not interpreter.is_file():
        report["fingerprint"] = ""
        return report
    probe = subprocess.run(
        [interpreter.as_posix(), "-c", _ENV_PROBE],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    report["probe_returncode"] = probe.returncode
    report["probe_stderr"] = probe.stderr[-2000:]
    try:
        report["python"] = json.loads(probe.stdout)
    except json.JSONDecodeError:
        report["python"] = {"raw_stdout": probe.stdout[-2000:]}
    report["fingerprint"] = _fingerprint(report)
    return report


def run_provider_command(
    runtime: dict[str, Any],
    *,
    mode: str,
    project_root: Path | str,
    output_path: Path | str,
    extra_args: list[str] | None = None,
    timeout_seconds: int = 600,
) -> dict[str, Any]:
    if mode not in RUN_MODES:
        raise ProviderRuntimeError(f"unsupported provider run mode: {mode}")
    root = Path(project_root).resolve()
    output_path = Path(output_path).resolve()
    environment = inspect_provider_environment(runtime, project_root=root)
    command_template = runtime[mode]
    probe_allowed = mode == "operator_probe" and runtime.get("operator_probe_enabled_on_mac", False)
    minimum_forward_allowed = (
        mode == "minimum_forward" and runtime.get("minimum_forward_enabled_on_mac", False)
    )
    if not runtime.get("enabled_on_mac", False) and not probe_allowed and not minimum_forward_allowed:
        return _write_result(output_path, {
            "schema_version": "reconstruction-provider-v1",
            "status": "blocked_runtime_not_enabled",
            "provider_id": runtime["provider_id"],
            "mode": mode,
            "blocked_reason": runtime.get("blocked_reason", "Mac runtime is not enabled"),
            "environment": environment,
            "claims": {"can_claim_provider_executed": False, "can_claim_full_provider_reproduction": False},
        })
    if not environment["interpreter_exists"]:
        return _write_result(output_path, {
            "schema_version": "reconstruction-provider-v1",
            "status": "failed_environment_missing",
            "provider_id": runtime["provider_id"],
            "mode": mode,
            "environment": environment,
            "claims": {"can_claim_provider_executed": False},
        })
    if not command_template:
        return _write_result(output_path, {
            "schema_version": "reconstruction-provider-v1",
            "status": "blocked_command_not_implemented",
            "provider_id": runtime["provider_id"],
            "mode": mode,
            "environment": environment,
            "claims": {"can_claim_provider_executed": False},
        })

    interpreter = environment["interpreter"]
    command = [interpreter, *command_template, *(extra_args or [])]
    started = time.monotonic()
    child_env = os.environ.copy()
    for name in ("EXTERNAL_API_TOKEN", "EXTERNAL_API_KEY", "EXTERNAL_TOKEN", "OPENAI_API_KEY"):
        child_env.pop(name, None)
    try:
        completed = subprocess.run(
            command,
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_seconds,
            env=child_env,
        )
        status = "executed_passed" if completed.returncode == 0 else "executed_failed"
        result = {
            "schema_version": "reconstruction-provider-v1",
            "status": status,
            "provider_id": runtime["provider_id"],
            "mode": mode,
            "command": command,
            "returncode": completed.returncode,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "stdout": completed.stdout[-20000:],
            "stderr": completed.stderr[-20000:],
            "environment": environment,
            "secrets_forwarded": False,
            "claims": {
                "can_claim_provider_executed": True,
                "can_claim_provider_passed": completed.returncode == 0,
                "can_claim_full_provider_reproduction": False,
            },
        }
    except subprocess.TimeoutExpired as exc:
        result = {
            "schema_version": "reconstruction-provider-v1",
            "status": "failed_timeout",
            "provider_id": runtime["provider_id"],
            "mode": mode,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "timeout_seconds": timeout_seconds,
            "stdout": _tail(exc.stdout),
            "stderr": _tail(exc.stderr),
            "environment": environment,
            "secrets_forwarded": False,
            "claims": {"can_claim_provider_executed": True, "can_claim_provider_passed": False},
        }
    return _write_result(output_path, result)


def runtime_by_provider(registry: dict[str, Any], provider_id: str) -> dict[str, Any]:
    for runtime in registry["providers"]:
        if runtime["provider_id"] == provider_id:
            return runtime
    raise ProviderRuntimeError(f"provider runtime not found: {provider_id}")


def _write_result(path: Path, payload: dict[str, Any]) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def _fingerprint(report: dict[str, Any]) -> str:
    stable = {
        "provider_id": report.get("provider_id"),
        "interpreter": report.get("interpreter"),
        "python": report.get("python"),
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode("utf-8")).hexdigest()


def _tail(value: bytes | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    return value[-20000:]


_ENV_PROBE = r'''import json, platform, sys
payload = {"version": sys.version, "executable": sys.executable, "platform": platform.platform()}
try:
    import torch
    payload["torch"] = {
        "version": torch.__version__,
        "mps_built": bool(torch.backends.mps.is_built()),
        "mps_available": bool(torch.backends.mps.is_available()),
        "cuda_available": bool(torch.cuda.is_available()),
    }
except Exception as exc:
    payload["torch"] = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
print(json.dumps(payload))'''
