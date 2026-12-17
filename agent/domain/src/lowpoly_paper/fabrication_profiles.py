from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .registries import fabrication_profile_registry


def get_fabrication_profile(profile_id: str | None = None) -> dict[str, Any]:
    profiles = fabrication_profile_registry()
    selected = profile_id or "manual_print"
    if selected not in profiles:
        known = ", ".join(sorted(profiles))
        raise ValueError(f"unknown fabrication profile {selected!r}; expected one of: {known}")
    return profiles[selected]


def write_fabrication_profile(path: Path, profile_id: str | None = None) -> dict[str, Any]:
    profile = get_fabrication_profile(profile_id)
    payload = {
        "stage": "fabrication_profile",
        "profile": profile,
        "qa": validate_profile(profile),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def validate_profile(profile: dict[str, Any]) -> dict[str, Any]:
    issues: list[str] = []
    if profile.get("kerf_mm", 0) < 0:
        issues.append("kerf_mm must be non-negative")
    if profile.get("paper_thickness_mm", 0) <= 0:
        issues.append("paper_thickness_mm must be positive")
    if not profile.get("required_layers"):
        issues.append("required_layers must not be empty")
    if profile.get("id") == "print_then_cut" and not profile.get("registration_marks"):
        issues.append("print_then_cut profile requires registration marks")
    if profile.get("id") == "soft_fill_papercraft" and not profile.get("final_closure_required"):
        issues.append("soft_fill_papercraft requires a final closure")
    return {
        "ok": not issues,
        "issues": issues,
        "required_layers": profile.get("required_layers", []),
        "optional_layers": profile.get("optional_layers", []),
    }
