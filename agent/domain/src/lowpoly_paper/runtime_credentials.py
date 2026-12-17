from __future__ import annotations

import os
import subprocess
from dataclasses import replace
from typing import Any

from .config import EXTERNAL_TOKEN_ENV_NAMES, Settings


def resolve_external_provider_settings(
    settings: Settings,
    *,
    allow_login_shell: bool = False,
    shell: str = "/bin/zsh",
) -> tuple[Settings, dict[str, Any]]:
    """Resolve an external provider credential without persisting or reporting its value."""
    if settings.external_api_token:
        return settings, _report(settings.external_api_token_source, "process_environment")
    if not allow_login_shell:
        return settings, _report("", "not_found")

    login_env = _login_shell_environment(shell)
    for name in EXTERNAL_TOKEN_ENV_NAMES:
        value = login_env.get(name, "")
        if value:
            resolved = replace(
                settings,
                external_api_token=value,
                external_api_token_source=name,
            )
            return resolved, _report(name, "login_shell_whitelist")
    return settings, _report("", "not_found_in_login_shell")


def credential_availability_report(*, allow_login_shell: bool = False) -> dict[str, Any]:
    settings, report = resolve_external_provider_settings(
        Settings.from_env(), allow_login_shell=allow_login_shell
    )
    report["configured"] = bool(settings.external_api_token)
    report["accepted_variable_names"] = list(EXTERNAL_TOKEN_ENV_NAMES)
    return report


def _login_shell_environment(shell: str) -> dict[str, str]:
    completed = subprocess.run(
        [shell, "-lic", "exec /usr/bin/env -0"],
        capture_output=True,
        check=False,
        timeout=15,
    )
    if completed.returncode != 0:
        return {}
    environment: dict[str, str] = {}
    for item in completed.stdout.split(b"\0"):
        if b"=" not in item:
            continue
        name, value = item.split(b"=", 1)
        decoded_name = name.decode("utf-8", "replace")
        if decoded_name in EXTERNAL_TOKEN_ENV_NAMES:
            environment[decoded_name] = value.decode("utf-8", "replace")
    return environment


def _report(source: str, resolution: str) -> dict[str, Any]:
    return {
        "configured": bool(source),
        "source_variable": source,
        "resolution": resolution,
        "secret_persisted": False,
        "secret_value_reported": False,
    }
