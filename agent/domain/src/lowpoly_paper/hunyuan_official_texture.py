from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from PIL import Image

from .hunyuan_paint_hybrid import (
    DEFAULT_MANIFEST,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_PAINT_MODEL_ROOT,
    DEFAULT_PAINT_SUBFOLDER,
    ROOT,
    _display_path,
    _find_object,
    _read_manifest,
    _resolve_path,
    _write_json,
    inspect_official_paint_environment,
)


class HunyuanOfficialTextureError(RuntimeError):
    pass


def run_hunyuan_official_texture_reproduction(
    object_id: str,
    *,
    manifest_path: Path | str = DEFAULT_MANIFEST,
    input_glb: Path | str | None = None,
    source_image: Path | str | None = None,
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    paint_model_root: Path | str = DEFAULT_PAINT_MODEL_ROOT,
    paint_subfolder: str = DEFAULT_PAINT_SUBFOLDER,
    force_attempt: bool = False,
    conditioning_view: str = "front",
) -> dict[str, Any]:
    """Reproduce the unmodified official Hunyuan3DPaintPipeline route.

    This runner intentionally does not use the Mac hybrid path. It should match
    the vendored Hunyuan README examples: Hunyuan3DPaintPipeline(mesh, image)
    followed by mesh.export(...). If the official CUDA/custom_rasterizer path is
    unavailable, the function writes a diagnostic report instead of substituting
    adapted Paint views, source projection, or Blender/CPU bake.
    """
    started = time.time()
    manifest_path = Path(manifest_path)
    output_root = Path(output_root)
    output_dir = output_root / object_id
    model_dir = output_dir / "model"
    reports_dir = output_dir / "reports"
    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    input_glb_path = Path(input_glb) if input_glb else model_dir / "hunyuan3d_2mv_shape.glb"
    input_is_final_abstract_mesh = "abstract_mesh" in input_glb_path.stem.lower()
    output_glb = model_dir / (
        "textured_abstract_mesh.glb"
        if input_is_final_abstract_mesh
        else "hunyuan_official_paint_textured.glb"
    )
    output_texture = model_dir / "hunyuan_official_paint_texture_atlas.png"
    report_path = reports_dir / "hunyuan_official_paint_reproduction_report.json"
    gate_path = reports_dir / "hunyuan_official_paint_quality_gate.json"
    paint_model_root = Path(paint_model_root)
    preflight = inspect_official_paint_environment(paint_model_root, paint_subfolder)

    report: dict[str, Any] = {
        "schema_version": "v1",
        "stage": "hunyuan_official_paint_reproduction",
        "object_id": object_id,
        "status": "started",
        "manifest": _display_path(manifest_path),
        "input_glb": _display_path(input_glb_path),
        "input_geometry_role": "final_papercraft_abstract_geometry"
        if input_is_final_abstract_mesh else "upstream_shape_geometry",
        "source_image": _display_path(source_image) if source_image else "",
        "outputs": {
            "textured_glb": _display_path(output_glb),
            "texture_map": _display_path(output_texture),
            "report": _display_path(report_path),
            "quality_gate": _display_path(gate_path),
        },
        "force_attempt": bool(force_attempt),
        "parameters": {"conditioning_view": conditioning_view},
        "official_paint_preflight": preflight,
        "claim_boundary": _official_claim_boundary(False),
        "source_code_boundary": {
            "route": "unmodified_official_hunyuan3d_paint_pipeline",
            "allowed_call": "Hunyuan3DPaintPipeline.from_pretrained(...)(mesh, image=front_image)",
            "disallowed_substitutes": [
                "adapted_hunyuan_paint_generated",
                "source_view_dev",
                "BlenderBakeBackend",
                "vertex_color_projection",
                "feature_decal_projection",
            ],
            "reference_files": [
                "vendor/Hunyuan3D-2/README.md",
                "vendor/Hunyuan3D-2/examples/textured_shape_gen_multiview.py",
                "vendor/Hunyuan3D-2/hy3dgen/texgen/pipelines.py",
            ],
        },
    }
    _write_json(report_path, report)

    try:
        entry = _find_object(_read_manifest(manifest_path), object_id)
        source_image_path = _resolve_source_image(entry, source_image, conditioning_view)
        report["source_image"] = _display_path(source_image_path)
        if not preflight.get("can_run_unmodified_official_pipeline") and not force_attempt:
            blockers = list(preflight.get("blocking_reasons", []))
            report.update({
                "status": "failed_preflight",
                "elapsed_seconds": round(time.time() - started, 3),
                "failure_reason": "unmodified official Hunyuan texture route is blocked before model execution",
                "blocking_reasons": blockers,
            })
            gate = evaluate_hunyuan_official_texture_gate(report, output_glb=output_glb)
            report["quality_gate"] = gate
            report["claim_boundary"] = gate["claim_boundary"]
            _write_json(report_path, report)
            _write_json(gate_path, gate)
            return report

        textured_mesh = _run_unmodified_official_pipeline(
            input_glb=input_glb_path,
            source_image=source_image_path,
            output_glb=output_glb,
            paint_model_root=paint_model_root,
            paint_subfolder=paint_subfolder,
        )
        _export_base_color_texture(textured_mesh, output_texture, exported_glb=output_glb)
        report.update({
            "status": "succeeded",
            "elapsed_seconds": round(time.time() - started, 3),
            "textured_mesh_type": type(textured_mesh).__name__,
            "outputs": {
                **report["outputs"],
                "textured_glb": _display_path(output_glb),
                "texture_map": _display_path(output_texture),
            },
        })
        gate = evaluate_hunyuan_official_texture_gate(report, output_glb=output_glb)
        report["quality_gate"] = gate
        report["claim_boundary"] = gate["claim_boundary"]
        _write_json(report_path, report)
        _write_json(gate_path, gate)
        return report
    except Exception as exc:
        report.update({
            "status": "failed_model_attempt",
            "elapsed_seconds": round(time.time() - started, 3),
            "failure_reason": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        })
        gate = evaluate_hunyuan_official_texture_gate(report, output_glb=output_glb)
        report["quality_gate"] = gate
        report["claim_boundary"] = gate["claim_boundary"]
        _write_json(report_path, report)
        _write_json(gate_path, gate)
        return report


def evaluate_hunyuan_official_texture_gate(report: dict[str, Any], *, output_glb: Path) -> dict[str, Any]:
    preflight = report.get("official_paint_preflight", {})
    output_exists = output_glb.exists() and output_glb.stat().st_size > 0
    pipeline_call_succeeded = report.get("status") == "succeeded"
    unmodified_preflight = bool(preflight.get("can_run_unmodified_official_pipeline"))
    passed = bool(pipeline_call_succeeded and output_exists and unmodified_preflight)
    score = 100.0 if passed else 0.0
    if passed:
        failure_reason = ""
        status = "passed"
    else:
        status = "failed"
        failure_reason = report.get("failure_reason") or "official Hunyuan texture output was not produced"
    return {
        "schema_version": "v1",
        "stage": "hunyuan_official_paint_quality_gate",
        "status": status,
        "object_id": report.get("object_id", ""),
        "score": score,
        "threshold": 70.0,
        "metrics": {
            "pipeline_call_succeeded": 1.0 if pipeline_call_succeeded else 0.0,
            "textured_glb_exists": 1.0 if output_exists else 0.0,
            "unmodified_official_preflight": 1.0 if unmodified_preflight else 0.0,
            "torch_cuda_available": 1.0 if preflight.get("torch_cuda_available") else 0.0,
            "custom_rasterizer_importable": 1.0 if preflight.get("custom_rasterizer_importable") else 0.0,
            "paint_model_exists": 1.0 if preflight.get("paint_model_exists") else 0.0,
            "delight_model_exists": 1.0 if preflight.get("delight_model_exists") else 0.0,
        },
        "claims": {
            "can_claim_official_hunyuan_texture": passed,
            "can_use_as_official_hunyuan_texture_baseline": passed,
            "can_compare_against_hybrid_texture": passed,
            "can_claim_source_fidelity": False,
        },
        "failure_reason": failure_reason,
        "official_paint_preflight": preflight,
        "claim_boundary": _official_claim_boundary(passed),
    }


def _run_unmodified_official_pipeline(
    *,
    input_glb: Path,
    source_image: Path,
    output_glb: Path,
    paint_model_root: Path,
    paint_subfolder: str,
) -> Any:
    if not input_glb.exists():
        raise FileNotFoundError(f"input GLB missing: {input_glb}")
    if not source_image.exists():
        raise FileNotFoundError(f"source image missing: {source_image}")
    vendor_root = ROOT / "vendor" / "Hunyuan3D-2"
    if str(vendor_root) not in sys.path:
        sys.path.insert(0, str(vendor_root))
    from hy3dgen.texgen import Hunyuan3DPaintPipeline

    mesh = _load_trimesh_for_official_pipeline(input_glb)
    image = Image.open(source_image).convert("RGBA")
    pipeline = Hunyuan3DPaintPipeline.from_pretrained(str(paint_model_root), subfolder=paint_subfolder)
    textured_mesh = pipeline(mesh, image=image)
    output_glb.parent.mkdir(parents=True, exist_ok=True)
    textured_mesh.export(output_glb)
    return textured_mesh


def _export_base_color_texture(textured_mesh: Any, output_path: Path, *, exported_glb: Path) -> Path:
    """Materialize the official pipeline's embedded base-color texture.

    The official exporter embeds the atlas in the GLB.  ToolJob/ArtifactRef
    consumers also need a standalone, hashable texture-map artifact so the
    association between base geometry, textured geometry, and texture evidence
    can be verified without parsing a binary GLB.
    """
    candidates = [textured_mesh]
    try:
        import trimesh

        candidates.append(trimesh.load(exported_glb))
    except Exception:
        pass

    for candidate in candidates:
        geometries = list(candidate.geometry.values()) if hasattr(candidate, "geometry") else [candidate]
        for geometry in geometries:
            material = getattr(getattr(geometry, "visual", None), "material", None)
            if material is None:
                continue
            image = getattr(material, "baseColorTexture", None)
            if image is None:
                image = getattr(material, "image", None)
            if image is None:
                continue
            if not isinstance(image, Image.Image):
                image = Image.fromarray(image)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            image.convert("RGBA").save(output_path, format="PNG")
            if output_path.stat().st_size <= 0:
                raise HunyuanOfficialTextureError(f"exported texture map is empty: {output_path}")
            return output_path
    raise HunyuanOfficialTextureError("official Hunyuan Paint output does not expose an embedded base-color texture")


def _load_trimesh_for_official_pipeline(path: Path) -> Any:
    import trimesh

    loaded = trimesh.load(path)
    if isinstance(loaded, trimesh.Trimesh):
        return loaded
    if isinstance(loaded, trimesh.Scene):
        geometries = []
        for node_name in loaded.graph.nodes_geometry:
            transform, geometry_name = loaded.graph[node_name]
            geometry = loaded.geometry[geometry_name].copy()
            geometry.apply_transform(transform)
            geometries.append(geometry)
        if not geometries:
            raise HunyuanOfficialTextureError(f"GLB scene has no geometries: {path}")
        mesh = trimesh.util.concatenate(geometries)
        if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            raise HunyuanOfficialTextureError(f"GLB scene has no usable faces: {path}")
        return mesh
    forced = trimesh.load(path, force="mesh")
    if not hasattr(forced, "vertices") or len(forced.vertices) == 0 or len(forced.faces) == 0:
        raise HunyuanOfficialTextureError(f"input GLB has no usable mesh: {path}")
    return forced


def _resolve_source_image(
    entry: dict[str, Any], source_image: Path | str | None, conditioning_view: str = "front"
) -> Path:
    if source_image:
        path = Path(source_image)
        return path if path.is_absolute() else ROOT / path
    views = entry.get("views") or {}
    selected = views.get(conditioning_view)
    if not selected:
        raise FileNotFoundError(f"manifest object does not provide the {conditioning_view} source image")
    path = _resolve_path(selected)
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def _official_claim_boundary(passed: bool) -> dict[str, Any]:
    return {
        "can_claim_official_hunyuan_texture": passed,
        "can_use_as_official_hunyuan_texture_baseline": passed,
        "meaning": (
            "Official texture can be claimed only when the unmodified vendored Hunyuan3DPaintPipeline "
            "runs end-to-end with CUDA/custom_rasterizer and exports a textured mesh. This gate does not "
            "measure source-feature fidelity; it only establishes the official-method baseline."
        ),
    }
