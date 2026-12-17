from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .api_client import ExternalProviderClient
from .config import Settings
from .hunyuan_paint_hybrid import CUDA_PAINT_VIEW_ORDER, run_hunyuan_paint_views_attempt
from .nonoverlap_texture_bake import apply_calibrated_feature_decals, run_nonoverlap_multiview_texture_bake
from .source_feature_graph import build_source_feature_graph
from .visual_texture_qa import compare_render_to_source, run_blender_visual_texture_qa


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = ROOT / "assets" / "hunyuan_mv_inputs" / "hunyuan_mv_input_manifest.json"
DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "hunyuan3d_2mv"
SOURCE_VIEW_ORDER = ("front", "left", "back")


def run_cuda_quality_texture_reproduction(
    object_id: str,
    *,
    manifest_path: Path | str = DEFAULT_MANIFEST,
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    input_glb: Path | str | None = None,
    preferred_device: str = "mps",
    paint_subfolder: str = "hunyuan3d-paint-v2-0-turbo",
    atlas_size: int = 2048,
    visibility_resolution: int = 768,
    blender_bin: Path | str | None = None,
    cuda_reference_glb: Path | str | None = None,
    use_agent: bool = True,
    reuse_existing_paint_views: bool = False,
    enable_palette_quantization: bool = False,
    enable_source_feature_projection: bool = False,
    enable_paint_view_harmonization: bool = False,
    harmonize_derived_paint_views: bool = True,
) -> dict[str, Any]:
    manifest_path = Path(manifest_path)
    output_root = Path(output_root)
    object_dir = output_root / object_id
    model_dir = object_dir / "model"
    texture_dir = object_dir / "texture"
    reports_dir = object_dir / "reports"
    preview_dir = object_dir / "preview_cuda_quality_v1_13"
    for path in (model_dir, texture_dir, reports_dir, preview_dir):
        path.mkdir(parents=True, exist_ok=True)
    source_mesh = Path(input_glb) if input_glb else model_dir / "hunyuan3d_2mv_shape.glb"
    if not source_mesh.is_file():
        raise FileNotFoundError(source_mesh)
    entry = _find_object(json.loads(manifest_path.read_text(encoding="utf-8")), object_id)
    source_views = {name: _resolve_path(entry["views"][name]) for name in SOURCE_VIEW_ORDER}
    canonical_path = reports_dir / "canonical_frame_graph_v1_8.json"
    if not canonical_path.is_file():
        raise FileNotFoundError(f"canonical frame graph missing: {canonical_path}")

    freeze_path = reports_dir / "texture_mesh_freeze_v1_13.json"
    freeze = build_texture_mesh_freeze(source_mesh, report_path=freeze_path)
    paint_variant = "standard" if paint_subfolder == "hunyuan3d-paint-v2-0" else "turbo"
    raw_views_dir = object_dir / f"paint_model_views_v1_13_{paint_variant}"
    balanced_views_dir = object_dir / f"paint_model_views_v1_13_{paint_variant}_balanced"
    paint_report_path = reports_dir / f"hunyuan_paint_views_report_v1_13_{paint_variant}.json"
    if reuse_existing_paint_views and paint_report_path.is_file() and all(
        (raw_views_dir / f"{name}.png").is_file() for name in CUDA_PAINT_VIEW_ORDER
    ):
        paint_report = json.loads(paint_report_path.read_text(encoding="utf-8"))
    else:
        paint_report = run_hunyuan_paint_views_attempt(
            object_id,
            manifest_path=manifest_path,
            output_root=output_root,
            paint_subfolder=paint_subfolder,
            preferred_device=preferred_device,
            canonical_frame_graph=canonical_path,
            views_dir_name=raw_views_dir.name,
            report_suffix=f"v1_13_{paint_variant}",
        )
    paint_gate = evaluate_and_harmonize_paint_views(
        raw_views_dir,
        balanced_views_dir,
        source_views,
        control_report=paint_report.get("paint_model_view_report", {}).get("control_maps", {}),
        enable_palette_harmonization=enable_paint_view_harmonization,
        harmonize_derived_views=harmonize_derived_paint_views,
        report_path=reports_dir / "paint_view_aesthetic_gate_v1_13.json",
        contact_sheet_path=preview_dir / "paint_views_raw_vs_balanced.png",
    )
    if not paint_gate["claims"]["can_proceed_to_v1_13_uv_bake"]:
        result = _stopped_result(
            object_id,
            freeze=freeze,
            paint_report=paint_report,
            paint_gate=paint_gate,
            report_path=reports_dir / "cuda_quality_texture_report_v1_13.json",
        )
        return result

    paint_views = {name: balanced_views_dir / f"{name}.png" for name in CUDA_PAINT_VIEW_ORDER}
    base_atlas = texture_dir / "hunyuan_cuda_quality_xatlas_base_v1_13.png"
    mapping_path = texture_dir / "hunyuan_cuda_quality_xatlas_mapping_v1_13.npz"
    base_glb = model_dir / "hunyuan_cuda_quality_xatlas_base_v1_13.glb"
    base_obj = model_dir / "hunyuan_cuda_quality_xatlas_base_v1_13.obj"
    bake = run_nonoverlap_multiview_texture_bake(
        source_mesh,
        source_views,
        canonical_path,
        output_glb=base_glb,
        output_obj=base_obj,
        atlas_path=base_atlas,
        mapping_path=mapping_path,
        report_path=reports_dir / "cuda_quality_nonoverlap_bake_v1_13.json",
        atlas_size=atlas_size,
        visibility_resolution=visibility_resolution,
        paint_views=paint_views,
        paint_view_gate=paint_gate,
        paint_control_report=paint_report.get("paint_model_view_report", {}).get("control_maps", {}),
        fusion_policy="balanced_paint_primary",
    )
    _assert_frozen_source_mesh(source_mesh, freeze)

    quantized_atlas = texture_dir / "hunyuan_cuda_quality_palette_base_v1_13.png"
    palette_report_path = reports_dir / "cuda_quality_palette_quantization_v1_13.json"
    if enable_palette_quantization:
        palette_report = apply_source_bounded_palette_quantization(
            base_atlas,
            source_views,
            output_atlas=quantized_atlas,
            report_path=palette_report_path,
            color_count=12,
        )
        feature_base_atlas = quantized_atlas
    else:
        palette_report = {
            "schema_version": "v1.13",
            "stage": "source_bounded_palette_quantization",
            "status": "skipped",
            "reason": "disabled_by_default_after_real_visual_qa_regression",
            "claims": {"can_claim_source_bounded_product_palette": False},
            "outputs": {"atlas": _display_path(base_atlas)},
            "claim_boundary": (
                "The unquantized Paint/source fusion atlas is retained; this is not a palette-quality claim."
            ),
        }
        _write_json(palette_report_path, palette_report)
        feature_base_atlas = base_atlas
    feature_graph_path = reports_dir / "source_feature_graph.json"
    feature_graph = (
        json.loads(feature_graph_path.read_text(encoding="utf-8"))
        if feature_graph_path.is_file()
        else build_source_feature_graph(entry, output_dir=object_dir, report_path=feature_graph_path)
    )
    semantic_path = reports_dir / "semantic_texture_parts_v1_8.json"
    segments_path = reports_dir / "part_segments.json"
    final_atlas = texture_dir / "hunyuan_cuda_quality_balanced_texture_v1_13.png"
    final_glb = model_dir / "hunyuan_cuda_quality_balanced_textured_v1_13.glb"
    feature_report_path = reports_dir / "cuda_quality_feature_projection_v1_13.json"
    if enable_source_feature_projection:
        feature_projection = apply_calibrated_feature_decals(
            atlas_path=feature_base_atlas,
            mapping_path=mapping_path,
            source_feature_graph=feature_graph,
            source_views=source_views,
            semantic_parts=semantic_path if semantic_path.is_file() else None,
            part_segments=segments_path if segments_path.is_file() else None,
            output_atlas=final_atlas,
            output_glb=final_glb,
            output_obj=model_dir / "hunyuan_cuda_quality_balanced_textured_v1_13.obj",
            report_path=feature_report_path,
        )
    else:
        shutil.copy2(feature_base_atlas, final_atlas)
        shutil.copy2(base_glb, final_glb)
        feature_projection = {
            "schema_version": "v1.13",
            "stage": "calibrated_feature_decal_projection",
            "status": "skipped",
            "reason": "generated_paint_identity_is_preserved; avoid duplicate or misregistered source decals",
            "claims": {"can_claim_calibrated_mesh_visible_feature_projection": False},
            "outputs": {"atlas": _display_path(final_atlas), "glb": _display_path(final_glb)},
            "claim_boundary": "Identity preservation is evaluated from the final six-view render instead of a decal claim.",
        }
        _write_json(feature_report_path, feature_projection)
    rendered = run_blender_visual_texture_qa(
        final_glb,
        source_views,
        output_dir=preview_dir / "final",
        report_path=reports_dir / "cuda_quality_blender_visual_qa_v1_13.json",
        blender_bin=blender_bin,
        camera_graph=canonical_path,
        texture_bake_report=bake,
    )
    cuda_comparison = compare_cuda_reference(
        final_render_dir=preview_dir / "final",
        reference_glb=Path(cuda_reference_glb) if cuda_reference_glb else None,
        source_views=source_views,
        camera_graph=canonical_path,
        output_dir=preview_dir / "cuda_reference",
        blender_bin=blender_bin,
    )
    agent = evaluate_texture_aesthetic_agent(
        Path(rendered.get("outputs", {}).get("contact_sheet", "")),
        settings=Settings.from_env(),
        use_agent=use_agent,
    )
    final_gate = evaluate_v1_13_texture_gate(
        freeze=freeze,
        paint_gate=paint_gate,
        bake=bake,
        palette_report=palette_report,
        feature_projection=feature_projection,
        rendered=rendered,
        cuda_comparison=cuda_comparison,
        agent=agent,
    )
    gate_path = reports_dir / "cuda_quality_texture_gate_v1_13.json"
    _write_json(gate_path, final_gate)
    result = {
        "schema_version": "v1.13",
        "stage": "cuda_quality_texture_reproduction",
        "object_id": object_id,
        "status": "passed_texture_gate" if final_gate["claims"]["can_claim_v1_13_balanced_texture"] else "failed_texture_gate",
        "texture_policy": "confidence_balanced_source_and_generated_paint",
        "paint_model": {"subfolder": paint_subfolder, "variant": paint_variant},
        "stages": {
            "mesh_freeze": freeze,
            "paint_generation": paint_report,
            "paint_aesthetic_gate": paint_gate,
            "nonoverlap_bake": bake,
            "palette_quantization": palette_report,
            "feature_projection": feature_projection,
            "blender_visual_qa": rendered,
            "cuda_reference_comparison": cuda_comparison,
            "aesthetic_agent": agent,
        },
        "quality_gate": final_gate,
        "outputs": {
            "final_glb": _display_path(final_glb),
            "final_atlas": _display_path(final_atlas),
            "palette_base_atlas": _display_path(feature_base_atlas),
            "paint_contact_sheet": paint_gate["outputs"]["contact_sheet"],
            "visual_contact_sheet": rendered.get("outputs", {}).get("contact_sheet", ""),
            "quality_gate": _display_path(gate_path),
        },
        "deferred": ["abstract_mesh_texture_transfer", "dieline_texture_transfer", "missing_part_recovery", "mesh_optimization"],
        "claims": {
            "can_claim_high_poly_balanced_texture": final_gate["claims"]["can_claim_v1_13_balanced_texture"],
            "can_claim_geometry_complete": False,
            "can_claim_abstract_mesh_texture": False,
            "can_claim_dieline_texture": False,
        },
        "claim_boundary": (
            "V1.13 validates a frozen high-poly mesh texture only. It cannot hide missing geometry or claim "
            "AbstractMesh/dieline readiness."
        ),
    }
    _write_json(reports_dir / "cuda_quality_texture_report_v1_13.json", result)
    return result


def build_texture_mesh_freeze(source_mesh: Path | str, *, report_path: Path | str | None = None) -> dict[str, Any]:
    import trimesh

    path = Path(source_mesh)
    loaded = trimesh.load(path, force="mesh", process=False)
    report = {
        "schema_version": "v1.13",
        "stage": "texture_mesh_freeze",
        "status": "frozen",
        "source_mesh": _display_path(path),
        "source_mesh_sha256": _sha256(path),
        "source_mesh_bytes": path.stat().st_size,
        "vertex_count": int(len(loaded.vertices)),
        "face_count": int(len(loaded.faces)),
        "claims": {"can_claim_texture_input_mesh_immutable": True},
        "claim_boundary": "UV vertex duplication is allowed in output assets; source geometry bytes and face count are immutable.",
    }
    if report_path:
        _write_json(Path(report_path), report)
    return report


def evaluate_and_harmonize_paint_views(
    raw_dir: Path | str,
    output_dir: Path | str,
    source_views: dict[str, Path | str],
    *,
    control_report: dict[str, Any],
    enable_palette_harmonization: bool = False,
    harmonize_derived_views: bool = True,
    report_path: Path | str | None = None,
    contact_sheet_path: Path | str | None = None,
) -> dict[str, Any]:
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pooled_source = np.concatenate([
        _foreground_pixels(Image.open(Path(source_views[name])).convert("RGBA"))
        for name in SOURCE_VIEW_ORDER
    ], axis=0)
    rows = []
    raw_images: dict[str, Image.Image] = {}
    balanced_images: dict[str, Image.Image] = {}
    for name in CUDA_PAINT_VIEW_ORDER:
        raw_path = raw_dir / f"{name}.png"
        if not raw_path.is_file():
            rows.append({"view": name, "status": "missing"})
            continue
        raw = Image.open(raw_path).convert("RGBA")
        target_view = {"right": "left", "top": "back", "bottom": "back"}.get(name, name)
        target = (
            _foreground_pixels(Image.open(Path(source_views[target_view])).convert("RGBA"))
            if target_view in source_views
            else pooled_source
        )
        should_harmonize = enable_palette_harmonization or (
            harmonize_derived_views and name not in SOURCE_VIEW_ORDER
        )
        balanced = _bounded_palette_harmonize(raw, target) if should_harmonize else raw.copy()
        output_path = output_dir / f"{name}.png"
        balanced.save(output_path)
        raw_images[name] = raw
        balanced_images[name] = balanced
        alpha = np.asarray(balanced.getchannel("A"), dtype=np.uint8) >= 16
        foreground = np.asarray(balanced, dtype=np.uint8)[alpha, :3]
        largest_ratio = _largest_component_ratio(alpha)
        saturation = _mean_saturation(foreground)
        source_metrics = {}
        if name in source_views:
            source_metrics, _, _ = compare_render_to_source(
                Image.open(Path(source_views[name])).convert("RGBA"), balanced
            )
        rows.append({
            "view": name,
            "status": "measured",
            "foreground_ratio": round(float(np.mean(alpha)), 5),
            "largest_component_ratio": round(largest_ratio, 5),
            "mean_saturation": round(saturation, 5),
            "source_palette_score": source_metrics.get("color_histogram_score"),
            "source_feature_score": source_metrics.get("distinctive_feature_score"),
            "output": _display_path(output_path),
        })
    measured = [item for item in rows if item.get("status") == "measured"]
    complete = len(measured) == len(CUDA_PAINT_VIEW_ORDER)
    control_parity = bool(
        control_report.get("algorithm") in {
            "official_frame_cpu_triangle_orthographic_control_maps_v2",
            "official_frame_cpu_triangle_orthographic_control_maps_v3",
        }
        and control_report.get("background_rgb") == [255, 255, 255]
        and int(control_report.get("view_count", 0)) == 6
    )
    component_score = float(np.mean([item["largest_component_ratio"] for item in measured])) if measured else 0.0
    saturation_score = float(np.mean([
        np.clip(item["mean_saturation"] / 0.24, 0.0, 1.0) for item in measured
    ])) if measured else 0.0
    palette_values = [float(item["source_palette_score"]) for item in measured if item.get("source_palette_score") is not None]
    feature_values = [float(item["source_feature_score"]) for item in measured if item.get("source_feature_score") is not None]
    palette_score = float(np.mean(palette_values)) if palette_values else 0.0
    feature_score = float(np.mean(feature_values)) if feature_values else 0.0
    score = (
        (1.0 if complete else 0.0) * 0.20
        + (1.0 if control_parity else 0.0) * 0.20
        + component_score * 0.15
        + saturation_score * 0.10
        + palette_score * 0.20
        + feature_score * 0.15
    )
    failures = []
    if not complete:
        failures.append("six_paint_views_missing")
    if not control_parity:
        failures.append("official_control_map_contract_not_reproduced")
    if component_score < 0.94:
        failures.append("paint_view_floating_fragment_ratio_high")
    if palette_score < 0.62:
        failures.append("paint_view_palette_fidelity_low")
    warnings = []
    if feature_score < 0.42:
        warnings.append("paint_view_identity_features_require_source_projection")
    if score < 0.70:
        failures.append("paint_view_aesthetic_score_below_70")
    contact_sheet_path = Path(contact_sheet_path) if contact_sheet_path else output_dir / "paint_views_raw_vs_balanced.png"
    _write_view_contact_sheet(raw_images, balanced_images, contact_sheet_path)
    report = {
        "schema_version": "v1.13",
        "stage": "paint_view_aesthetic_gate",
        "palette_harmonization_policy": (
            "all_views_experiment"
            if enable_palette_harmonization
            else ("derived_views_only" if harmonize_derived_views else "disabled_preserve_generated_paint")
        ),
        "status": "passed" if not failures else "failed",
        "texture_policy": "generated_paint_view_quality_before_evidence_fusion",
        "score": round(score, 4),
        "threshold": 0.70,
        "views": rows,
        "metrics": {
            "view_completeness_score": 1.0 if complete else 0.0,
            "control_map_parity_score": 1.0 if control_parity else 0.0,
            "largest_component_score": round(component_score, 4),
            "saturation_score": round(saturation_score, 4),
            "source_palette_score": round(palette_score, 4),
            "source_feature_score": round(feature_score, 4),
        },
        "claims": {
            "can_claim_actual_hunyuan_paint_texture_views": complete,
            "can_claim_canonical_frame_control_maps": control_parity,
            "can_claim_six_view_generated_paint": complete,
            "can_proceed_to_v1_13_uv_bake": not failures,
            "requires_downstream_identity_feature_projection": feature_score < 0.42,
        },
        "hard_failures": failures,
        "warnings": warnings,
        "outputs": {"contact_sheet": _display_path(contact_sheet_path), "balanced_views_dir": _display_path(output_dir)},
        "claim_boundary": "This gate scores generated Paint views before UV bake; it does not score geometry completeness.",
    }
    if report_path:
        _write_json(Path(report_path), report)
    return report


def compare_cuda_reference(
    *,
    final_render_dir: Path,
    reference_glb: Path | None,
    source_views: dict[str, Path | str],
    camera_graph: Path,
    output_dir: Path,
    blender_bin: Path | str | None,
) -> dict[str, Any]:
    if reference_glb is None or not reference_glb.is_file():
        return {"status": "not_configured", "metrics": {}, "claims": {"can_claim_cuda_reference_comparison": False}}
    reference_report = run_blender_visual_texture_qa(
        reference_glb,
        source_views,
        output_dir=output_dir,
        report_path=output_dir / "cuda_reference_blender_qa.json",
        blender_bin=blender_bin,
        camera_graph=camera_graph,
    )
    scores = []
    for name in CUDA_PAINT_VIEW_ORDER:
        left = output_dir / f"{name}.png"
        right = final_render_dir / f"{name}.png"
        if not left.is_file() or not right.is_file():
            continue
        metrics, _, _ = compare_render_to_source(Image.open(left).convert("RGBA"), Image.open(right).convert("RGBA"))
        scores.append(float(metrics["score"]))
    average = float(np.mean(scores)) if scores else 0.0
    return {
        "status": "measured" if len(scores) == 6 else "incomplete",
        "reference_glb": reference_glb.as_posix(),
        "metrics": {"six_view_cuda_reference_similarity": round(average, 4), "compared_view_count": len(scores)},
        "claims": {"can_claim_cuda_reference_comparison": len(scores) == 6},
        "reference_render": reference_report,
    }


def apply_source_bounded_palette_quantization(
    atlas_path: Path | str,
    source_views: dict[str, Path | str],
    *,
    output_atlas: Path | str,
    report_path: Path | str | None = None,
    color_count: int = 12,
) -> dict[str, Any]:
    atlas_path = Path(atlas_path)
    output_atlas = Path(output_atlas)
    atlas = np.asarray(Image.open(atlas_path).convert("RGBA"), dtype=np.uint8).copy()
    mask = atlas[:, :, 3] >= 16
    source_pixels = np.concatenate([
        _foreground_pixels(Image.open(Path(source_views[name])).convert("RGBA"))
        for name in SOURCE_VIEW_ORDER
    ], axis=0)
    if len(source_pixels) > 250_000:
        sample_indices = np.linspace(0, len(source_pixels) - 1, 250_000, dtype=np.int64)
        source_pixels = source_pixels[sample_indices]
    sample_image = Image.fromarray(source_pixels.reshape(1, -1, 3), mode="RGB")
    quantized = sample_image.quantize(colors=color_count, method=Image.Quantize.MEDIANCUT)
    raw_palette = np.asarray(quantized.getpalette()[: color_count * 3], dtype=np.uint8).reshape(-1, 3)
    used_indices = np.unique(np.asarray(quantized, dtype=np.uint8))
    palette = raw_palette[used_indices]
    active = atlas[mask, :3].astype(np.float32)
    mapped = np.empty_like(active, dtype=np.uint8)
    total_distance = 0.0
    for start in range(0, len(active), 100_000):
        chunk = active[start : start + 100_000]
        distances = np.sum((chunk[:, None, :] - palette[None, :, :].astype(np.float32)) ** 2, axis=2)
        owners = np.argmin(distances, axis=1)
        mapped[start : start + len(chunk)] = palette[owners]
        total_distance += float(np.sqrt(np.min(distances, axis=1)).sum())
    atlas[mask, :3] = mapped
    output_atlas.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(atlas, mode="RGBA").save(output_atlas)
    mean_distance = total_distance / max(len(active), 1)
    report = {
        "schema_version": "v1.13",
        "stage": "source_bounded_palette_quantization",
        "status": "passed" if len(palette) >= 5 and mean_distance <= 95.0 else "failed",
        "algorithm": "source_foreground_median_cut_palette_nearest_texel_v1",
        "metrics": {
            "requested_color_count": color_count,
            "actual_color_count": int(len(palette)),
            "active_texel_count": int(len(active)),
            "mean_rgb_mapping_distance": round(mean_distance, 4),
        },
        "palette_rgb": palette.tolist(),
        "claims": {"can_claim_source_bounded_product_palette": bool(len(palette) >= 5 and mean_distance <= 95.0)},
        "outputs": {"atlas": _display_path(output_atlas)},
        "claim_boundary": "Palette colors come only from foreground source pixels; identity decals are applied after quantization.",
    }
    if report_path:
        _write_json(Path(report_path), report)
    return report


def evaluate_texture_aesthetic_agent(
    contact_sheet: Path,
    *,
    settings: Settings,
    use_agent: bool,
) -> dict[str, Any]:
    if not use_agent or not settings.external_api_token or not contact_sheet.is_file():
        return {"status": "not_run", "score": 0.0, "claims": {"can_claim_visual_agent_aesthetic_pass": False}}
    mime = mimetypes.guess_type(contact_sheet.name)[0] or "image/png"
    encoded = base64.b64encode(contact_sheet.read_bytes()).decode("ascii")
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            response = ExternalProviderClient(settings, timeout=180).chat([
            {
                "role": "system",
                "content": (
                    "You are a strict 3D product texture art director. Judge texture only, not missing geometry. "
                    "Prefer coherent, attractive, complete surfaces and recognizable identity features. Return JSON only."
                ),
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "The sheet compares source views with six Blender renders of one textured mesh. Score 0..1: "
                            "overall_aesthetic, surface_completeness, cross_view_coherence, identity_feature_quality, "
                            "artifact_cleanliness. Exact source pixels are not required. Return "
                            '{"scores":{"overall_aesthetic":0,"surface_completeness":0,"cross_view_coherence":0,'
                            '"identity_feature_quality":0,"artifact_cleanliness":0},"hard_failures":[],"reason":"..."}'
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}},
                ],
            },
            ], temperature=0.0)
            payload = _parse_json(response)
            scores = {key: float(value) for key, value in payload.get("scores", {}).items()}
            overall = float(np.mean(list(scores.values()))) if scores else 0.0
            failures = [str(item) for item in payload.get("hard_failures", [])]
            passed = bool(overall >= 0.70 and not failures)
            return {
                "status": "passed" if passed else "failed",
                "model": settings.external_chat_model,
                "attempt_count": attempt,
                "score": round(overall, 4),
                "scores": scores,
                "hard_failures": failures,
                "reason": str(payload.get("reason", "")),
                "claims": {"can_claim_visual_agent_aesthetic_pass": passed},
            }
        except Exception as exc:
            last_error = exc
            if attempt < 3:
                time.sleep(2 ** attempt)
    return {
        "status": "failed_agent",
        "attempt_count": 3,
        "score": 0.0,
        "error": f"{type(last_error).__name__}: {last_error}",
        "claims": {"can_claim_visual_agent_aesthetic_pass": False},
    }


def evaluate_v1_13_texture_gate(
    *,
    freeze: dict[str, Any],
    paint_gate: dict[str, Any],
    bake: dict[str, Any],
    palette_report: dict[str, Any],
    feature_projection: dict[str, Any],
    rendered: dict[str, Any],
    cuda_comparison: dict[str, Any],
    agent: dict[str, Any],
) -> dict[str, Any]:
    visual_coverage = float(bake.get("metrics", {}).get("per_texel_visual_coverage", 0.0))
    rendered_metrics = rendered.get("metrics", {})
    checks = {
        "source_mesh_frozen": bool(freeze.get("claims", {}).get("can_claim_texture_input_mesh_immutable", False)),
        "paint_views_passed": bool(paint_gate.get("claims", {}).get("can_proceed_to_v1_13_uv_bake", False)),
        "xatlas_nonoverlap": bool(bake.get("claims", {}).get("can_claim_xatlas_nonoverlap_uv", False)),
        "edge_robust_depth_visibility": bool(
            bake.get("claims", {}).get("can_claim_edge_robust_interpolated_depth_visibility", False)
        ),
        "six_view_paint_used": bool(bake.get("claims", {}).get("can_claim_six_view_generated_paint", False)),
        "palette_policy_valid": bool(
            palette_report.get("status") == "skipped"
            or palette_report.get("claims", {}).get("can_claim_source_bounded_product_palette", False)
        ),
        "visual_surface_coverage": visual_coverage >= 0.90,
        "identity_texture_policy_valid": bool(
            feature_projection.get("status") == "skipped"
            or feature_projection.get("claims", {}).get("can_claim_calibrated_mesh_visible_feature_projection", False)
        ),
        "six_view_render_complete": bool(rendered.get("claims", {}).get("can_claim_six_view_render_complete", False)),
        "rendered_source_fidelity": float(rendered_metrics.get("average_rendered_source_fidelity_score", 0.0)) >= 0.66,
        "front_identity_features": float(rendered_metrics.get("front_distinctive_feature_score", 0.0)) >= 0.60,
        "visual_agent_aesthetic": bool(agent.get("claims", {}).get("can_claim_visual_agent_aesthetic_pass", False)),
    }
    failures = [name for name, value in checks.items() if not value]
    passed = not failures
    return {
        "schema_version": "v1.13",
        "stage": "cuda_quality_texture_gate",
        "status": "passed" if passed else "failed",
        "checks": checks,
        "metrics": {
            "paint_view_aesthetic_score": paint_gate.get("score", 0.0),
            "visual_surface_coverage": round(visual_coverage, 5),
            "rendered_source_fidelity": rendered_metrics.get("average_rendered_source_fidelity_score", 0.0),
            "front_feature_score": rendered_metrics.get("front_distinctive_feature_score", 0.0),
            "visual_agent_aesthetic_score": agent.get("score", 0.0),
            "cuda_reference_similarity": cuda_comparison.get("metrics", {}).get("six_view_cuda_reference_similarity"),
        },
        "claims": {
            "can_claim_v1_13_balanced_texture": passed,
            "can_claim_geometry_complete": False,
            "can_claim_abstract_mesh_or_dieline_texture": False,
        },
        "hard_failures": failures,
        "claim_boundary": "This is a high-poly texture-development gate only; geometry and papercraft transfer remain separate.",
    }


def _bounded_palette_harmonize(image: Image.Image, target_pixels: np.ndarray) -> Image.Image:
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8).copy()
    mask = rgba[:, :, 3] >= 16
    source = rgba[mask, :3].astype(np.float32)
    target = np.asarray(target_pixels, dtype=np.float32)
    if not len(source) or not len(target):
        return Image.fromarray(rgba, mode="RGBA")
    mapped = source.copy()
    for channel in range(3):
        source_q = np.quantile(source[:, channel], [0.10, 0.50, 0.90])
        target_q = np.quantile(target[:, channel], [0.10, 0.50, 0.90])
        if source_q[2] - source_q[0] < 1.0:
            mapped[:, channel] = target_q[1]
        else:
            mapped[:, channel] = np.interp(source[:, channel], source_q, target_q)
    rgba[mask, :3] = np.clip(np.round(source * 0.35 + mapped * 0.65), 0, 255).astype(np.uint8)
    rgba[~mask, :3] = 255
    rgba[~mask, 3] = 0
    return Image.fromarray(rgba, mode="RGBA")


def _largest_component_ratio(mask: np.ndarray) -> float:
    try:
        from scipy import ndimage

        labels, count = ndimage.label(mask)
        if count == 0:
            return 0.0
        sizes = np.bincount(labels.ravel())[1:]
        return float(sizes.max() / max(sizes.sum(), 1))
    except Exception:
        return 1.0 if np.any(mask) else 0.0


def _mean_saturation(pixels: np.ndarray) -> float:
    if not len(pixels):
        return 0.0
    rgb = pixels.astype(np.float32) / 255.0
    maximum = rgb.max(axis=1)
    minimum = rgb.min(axis=1)
    return float(np.mean((maximum - minimum) / np.maximum(maximum, 1e-6)))


def _foreground_pixels(image: Image.Image) -> np.ndarray:
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    return rgba[rgba[:, :, 3] >= 16, :3]


def _write_view_contact_sheet(raw: dict[str, Image.Image], balanced: dict[str, Image.Image], path: Path) -> None:
    tile = 220
    label = 24
    sheet = Image.new("RGB", (tile * 3, (tile + label) * 4), (238, 241, 242))
    draw = ImageDraw.Draw(sheet)
    for index, name in enumerate(CUDA_PAINT_VIEW_ORDER):
        column = index % 3
        block_row = index // 3
        for variant_index, (variant, images) in enumerate((("raw", raw), ("balanced", balanced))):
            y = (block_row * 2 + variant_index) * (tile + label)
            image = images.get(name, Image.new("RGBA", (tile, tile), (255, 255, 255, 0)))
            fitted = image.resize((tile, tile), Image.Resampling.LANCZOS)
            background = Image.new("RGBA", fitted.size, (127, 127, 127, 255))
            background.alpha_composite(fitted)
            sheet.paste(background.convert("RGB"), (column * tile, y))
            draw.text((column * tile + 6, y + tile + 4), f"{name} {variant}", fill=(20, 28, 32))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def _stopped_result(
    object_id: str,
    *,
    freeze: dict[str, Any],
    paint_report: dict[str, Any],
    paint_gate: dict[str, Any],
    report_path: Path,
) -> dict[str, Any]:
    result = {
        "schema_version": "v1.13",
        "stage": "cuda_quality_texture_reproduction",
        "object_id": object_id,
        "status": "failed_paint_view_gate",
        "stages": {"mesh_freeze": freeze, "paint_generation": paint_report, "paint_aesthetic_gate": paint_gate},
        "quality_gate": {"status": "failed", "hard_failures": paint_gate.get("hard_failures", [])},
        "claims": {
            "can_claim_high_poly_balanced_texture": False,
            "can_claim_geometry_complete": False,
            "can_claim_abstract_mesh_texture": False,
            "can_claim_dieline_texture": False,
        },
        "outputs": {"paint_contact_sheet": paint_gate.get("outputs", {}).get("contact_sheet", "")},
        "claim_boundary": "Paint views failed before UV bake; no textured GLB was promoted.",
    }
    _write_json(report_path, result)
    return result


def _assert_frozen_source_mesh(source_mesh: Path, freeze: dict[str, Any]) -> None:
    if _sha256(source_mesh) != freeze.get("source_mesh_sha256"):
        raise RuntimeError("frozen texture source mesh changed during V1.13")


def _find_object(manifest: dict[str, Any], object_id: str) -> dict[str, Any]:
    for entry in manifest.get("objects", []):
        if entry.get("object_id") == object_id:
            return entry
    raise KeyError(f"object_id not found in manifest: {object_id}")


def _parse_json(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_path(value: Path | str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _display_path(path: Path | str) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
