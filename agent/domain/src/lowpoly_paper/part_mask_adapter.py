from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Any

from .config import Settings


class PartMaskAdapterError(RuntimeError):
    pass


def write_part_mask_adapter_report(
    settings: Settings,
    recipe: dict[str, Any] | None,
    multiview: dict[str, Any],
    reports_dir: Path,
) -> dict[str, Any]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    request_path = reports_dir / "part_mask_adapter_request.json"
    output_path = reports_dir / "part_mask_adapter_output.json"
    report_path = reports_dir / "part_mask_adapter_report.json"
    request = _build_request(recipe, multiview)
    request_path.write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")

    cmd_text = os.environ.get("PART_MASK_ADAPTER_CMD", "").strip() or _default_part_mask_adapter_cmd()
    if not cmd_text:
        report = _diagnostic_report(
            settings,
            status="not_configured",
            reason="PART_MASK_ADAPTER_CMD is not configured; Grounded-SAM2/SAM2 masks were not generated.",
            request_path=request_path,
            mask_sets=[],
        )
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report

    cmd = shlex.split(cmd_text) + ["--request", str(request_path), "--output", str(output_path)]
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=900)
    if proc.returncode != 0:
        report = _diagnostic_report(
            settings,
            status="failed",
            reason="Configured part mask adapter returned a non-zero exit code.",
            request_path=request_path,
            mask_sets=[],
            command=cmd,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        raise PartMaskAdapterError(report["reason"])
    if not output_path.exists():
        report = _diagnostic_report(
            settings,
            status="failed",
            reason="Configured part mask adapter did not write its output JSON.",
            request_path=request_path,
            mask_sets=[],
            command=cmd,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        raise PartMaskAdapterError(report["reason"])

    output = json.loads(output_path.read_text(encoding="utf-8"))
    mask_sets = output.get("mask_sets", [])
    report = _diagnostic_report(
        settings,
        status="succeeded",
        reason="Configured part mask adapter generated mask evidence.",
        request_path=request_path,
        mask_sets=mask_sets,
        command=cmd,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )
    report["adapter_output"] = "reports/part_mask_adapter_output.json"
    report["adapter"] = output.get("adapter", "")
    report["device"] = output.get("device", {})
    report["skipped_calls"] = output.get("skipped_calls", [])
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def _build_request(recipe: dict[str, Any] | None, multiview: dict[str, Any]) -> dict[str, Any]:
    recipe = recipe or {}
    parts = [
        {
            "part_id": part.get("id", ""),
            "label": part.get("label", part.get("id", "")),
            "primitive": part.get("primitive", ""),
            "representation": part.get("representation", ""),
            "prompt": _part_prompt(recipe, part),
        }
        for part in recipe.get("parts", [])
    ]
    return {
        "stage": "part_mask_adapter",
        "adapter_contract": "grounded_sam2_sam2_part_masks_v1",
        "recipe_id": recipe.get("id", "unknown"),
        "parts": parts,
        "views": [
            {
                "view_id": view.get("view_id"),
                "face_id_svg": view.get("face_id_svg"),
                "camera_direction": view.get("camera_direction"),
                "resolution": view.get("resolution"),
                "face_observations": view.get("face_observations", []),
                "face_polygons": view.get("face_polygons", []),
            }
            for view in multiview.get("views", [])
        ],
        "expected_output": {
            "mask_sets": [
                {
                    "part_id": "body",
                    "view_id": "view_00",
                    "mask_path": "absolute or job-relative PNG mask",
                    "confidence": 0.0,
                    "source": "grounded_sam2|sam2|manual",
                    "face_ids": [0, 1, 2],
                    "face_vote_count": 3,
                }
            ]
        },
    }


def _part_prompt(recipe: dict[str, Any], part: dict[str, Any]) -> str:
    label = part.get("label", part.get("id", "part"))
    recipe_name = recipe.get("display_name", recipe.get("id", "object"))
    return f"{recipe_name} {label}, one visible semantic part, accurate boundary"


def _diagnostic_report(
    settings: Settings,
    *,
    status: str,
    reason: str,
    request_path: Path,
    mask_sets: list[Any],
    command: list[str] | None = None,
    stdout: str = "",
    stderr: str = "",
) -> dict[str, Any]:
    return {
        "stage": "part_mask_adapter",
        "status": status,
        "reason": reason,
        "sam2_home": settings.sam2_home,
        "sam2_available": bool(settings.sam2_home and Path(settings.sam2_home).exists()),
        "grounded_sam2_home": os.environ.get("GROUNDED_SAM2_HOME", ""),
        "grounded_sam2_available": bool(os.environ.get("GROUNDED_SAM2_HOME", "") and Path(os.environ.get("GROUNDED_SAM2_HOME", "")).exists()),
        "default_part_mask_adapter_cmd": _default_part_mask_adapter_cmd(),
        "request": "reports/part_mask_adapter_request.json",
        "request_file_exists": request_path.exists(),
        "mask_sets": mask_sets,
        "usable_for_product_evidence": status == "succeeded" and bool(mask_sets),
        "command": command or [],
        "stdout_tail": stdout[-2000:],
        "stderr_tail": stderr[-2000:],
    }


def _default_part_mask_adapter_cmd() -> str:
    root = Path(__file__).resolve().parents[2]
    script = root / "scripts" / "run_part_mask_sam2.py"
    python_bin = root / ".venv-sf3d" / "bin" / "python"
    checkpoint = root / "vendor" / "sam2" / "checkpoints" / "sam2.1_hiera_tiny.pt"
    if script.exists() and python_bin.exists() and checkpoint.exists():
        return f"{python_bin} {script}"
    return ""
