from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
PROJECT_ROOT = ROOT.parents[1]
DEFAULT_MANIFEST = ROOT / "assets" / "hunyuan_mv_inputs" / "hunyuan_mv_input_manifest.json"
DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "hunyuan3d_2mv"
DEFAULT_PAINT_MODEL_ROOT = PROJECT_ROOT / "vendor" / "hunyuan3d_models" / "Hunyuan3D-2"
DEFAULT_PAINT_SUBFOLDER = "hunyuan3d-paint-v2-0"
DEFAULT_DELIGHT_SUBFOLDER = "hunyuan3d-delight-v2-0"
CUDA_PAINT_VIEW_ORDER = ("front", "right", "back", "left", "top", "bottom")


def inspect_official_paint_environment(
    paint_model_root: Path | str = DEFAULT_PAINT_MODEL_ROOT,
    paint_subfolder: str = DEFAULT_PAINT_SUBFOLDER,
) -> dict[str, Any]:
    root = Path(paint_model_root)
    vendor_root = PROJECT_ROOT / "vendor" / "Hunyuan3D-2"
    if vendor_root.is_dir() and str(vendor_root) not in sys.path:
        sys.path.insert(0, str(vendor_root))
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        torch_version = str(torch.__version__)
    except Exception:
        cuda_available = False
        torch_version = ""
    paint_exists = (root / paint_subfolder / "model_index.json").is_file()
    delight_exists = (root / DEFAULT_DELIGHT_SUBFOLDER / "model_index.json").is_file()
    texgen_importable = _module_available("hy3dgen.texgen")
    rasterizer_importable = _module_available("custom_rasterizer")
    reasons = []
    if not vendor_root.is_dir():
        reasons.append(f"Hunyuan3D-2 source missing: {_display_path(vendor_root)}")
    if not paint_exists:
        reasons.append(f"Paint model missing: {_display_path(root / paint_subfolder)}")
    if not delight_exists:
        reasons.append(f"Delight model missing: {_display_path(root / DEFAULT_DELIGHT_SUBFOLDER)}")
    if not cuda_available:
        reasons.append("torch CUDA is unavailable")
    if not texgen_importable:
        reasons.append("hy3dgen.texgen is not importable")
    if not rasterizer_importable:
        reasons.append("custom_rasterizer is not importable")
    return {
        "schema_version": "v1",
        "vendor_source_exists": vendor_root.is_dir(),
        "paint_model_exists": paint_exists,
        "delight_model_exists": delight_exists,
        "torch_cuda_available": cuda_available,
        "torch_version": torch_version,
        "texgen_importable": texgen_importable,
        "custom_rasterizer_importable": rasterizer_importable,
        "can_run_unmodified_official_pipeline": not reasons,
        "blocking_reasons": reasons,
    }


def run_hunyuan_paint_views_attempt(
    object_id: str,
    *,
    manifest_path: Path | str = DEFAULT_MANIFEST,
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    paint_model_root: Path | str = DEFAULT_PAINT_MODEL_ROOT,
    paint_subfolder: str = DEFAULT_PAINT_SUBFOLDER,
    preferred_device: str = "auto",
    force_attempt: bool = False,
    **_: Any,
) -> dict[str, Any]:
    output = Path(output_root) / object_id / "reports" / "hunyuan_paint_views_report.json"
    preflight = inspect_official_paint_environment(paint_model_root, paint_subfolder)
    report = {
        "schema_version": "v1",
        "stage": "hunyuan_paint_views_attempt",
        "status": "unavailable_missing_original_hybrid_algorithm",
        "object_id": object_id,
        "manifest": _display_path(manifest_path),
        "preferred_device": preferred_device,
        "force_attempt": bool(force_attempt),
        "official_paint_preflight": preflight,
        "failure_reason": (
            "The original hybrid multi-view Paint implementation was absent from the delivery; "
            "the unmodified official mesh texture route remains available through hunyuan_official_texture.py."
        ),
        "claim_boundary": {"can_claim_actual_hunyuan_paint_texture_views": False},
        "report": _display_path(output),
    }
    _write_json(output, report)
    return report


def _read_manifest(path: Path | str) -> dict[str, Any]:
    resolved = Path(path)
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("manifest must be a JSON object")
    return payload


def _find_object(manifest: dict[str, Any], object_id: str) -> dict[str, Any]:
    candidates = manifest.get("objects") or manifest.get("items") or []
    if isinstance(candidates, dict):
        candidate = candidates.get(object_id)
        if isinstance(candidate, dict):
            return candidate
    for candidate in candidates if isinstance(candidates, list) else []:
        if isinstance(candidate, dict) and str(candidate.get("object_id") or candidate.get("id")) == object_id:
            return candidate
    if str(manifest.get("object_id") or manifest.get("id")) == object_id:
        return manifest
    raise KeyError(f"object not found in manifest: {object_id}")


def _resolve_path(value: Path | str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _display_path(value: Path | str | None) -> str:
    if value is None:
        return ""
    path = Path(value)
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def _write_json(path: Path | str, payload: dict[str, Any]) -> None:
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ModuleNotFoundError, ValueError):
        return False
