from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .assembly_constraints import apply_assembly_constraints
from .connectors import write_connector_plan
from .cut_plan import write_cut_plan
from .dieline_layers import write_dieline_graph, write_dieline_svg
from .exporters import export_dxf, export_multi_svg, export_pdf, export_report, export_svg
from .fabrication_profiles import write_fabrication_profile
from .manual_thumbnails import write_pattern_assembly_plan, write_pattern_assembly_thumbnails
from .mesh import read_obj
from .multiview_dataset import DEFAULT_MANIFEST, DEFAULT_OUTPUT_ROOT, load_multiview_manifest
from .multiview_evidence import evaluate_multiview_object
from .multiview_visual_hull import pattern_parameters_from_visual_hull, write_visual_hull_report
from .parameter_graph import build_parameter_graph, write_parameter_graph
from .pattern_chain import write_parameter_chain_reports
from .pattern_generators import build_pattern_graph
from .pattern_primitives import primitive_graph_from_pattern_graph, recipe_from_pattern_graph
from .pattern_quality import evaluate_pattern_graph
from .patterns import select_pattern_for_recipe
from .primitive_generators import build_primitive_mesh
from .primitives import write_abstract_mesh
from .registries import ROOT, category_recipes
from .texture_transfer import apply_front_texture_transfer
from .unfold import unfold_mesh


class MultiviewPapercraftError(RuntimeError):
    pass


def run_multiview_papercraft_pipeline(
    object_id: str,
    *,
    assets_root: Path | str = DEFAULT_OUTPUT_ROOT,
    output_root: Path | str = ROOT / "artifacts" / "multiview_pipeline",
    sf3d_dir: Path | str | None = None,
    paper: str = "A4",
    tab_width_mm: float = 6.0,
) -> dict[str, Any]:
    assets_root = Path(assets_root)
    object_dir = assets_root / object_id
    if not object_dir.exists():
        raise MultiviewPapercraftError(f"standardized multi-view object is missing: {object_dir}")

    output_dir = Path(output_root) / object_id
    reports_dir = output_dir / "reports"
    model_dir = output_dir / "model"
    paper_dir = output_dir / "paper"
    reports_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    paper_dir.mkdir(parents=True, exist_ok=True)

    metadata = _read_json(object_dir / "metadata.json")
    manifest_entry = _manifest_entry(object_id)
    quality_result = evaluate_multiview_object(object_dir, manifest_entry=manifest_entry)
    shape_evidence = _read_json(object_dir / "multiview_shape_evidence.json")
    quality = _read_json(object_dir / "multiview_seed_quality.json")
    if not quality.get("can_use_for_multiview_volume_prior"):
        raise MultiviewPapercraftError(
            f"{object_id} cannot drive a multi-view volume prior: {quality.get('hard_failures', [])}"
        )
    visual_hull = write_visual_hull_report(object_dir, reports_dir / "multiview_visual_hull_report.json")

    category = str(metadata.get("category") or shape_evidence.get("category") or "object")
    recipe = category_recipes().get(category) or _recipe_from_shape_evidence(category, shape_evidence)
    pattern_id = _pattern_for_shape(category, shape_evidence)
    pattern_params = _pattern_parameters(pattern_id, shape_evidence, visual_hull)
    texture_evidence = _write_texture_evidence(metadata, object_dir, reports_dir, sf3d_dir)
    parameter_graph = build_parameter_graph(
        pattern_id,
        pattern_params,
        source={
            "kind": "multiview_visual_hull_parameter_contract",
            "object_id": object_id,
            "category": category,
            "visual_evidence": "reports/multiview_visual_hull_report.json",
        },
        visual_evidence={
            "source": "multiview_visual_hull_report",
            "quality": visual_hull.get("quality", {}),
        },
    )
    write_parameter_graph(parameter_graph, reports_dir / "parameter_graph.json")

    selection_context = {
        "object_id": object_id,
        "parameter_graph": "reports/parameter_graph.json",
        "multiview_shape_evidence": _display_path(object_dir / "multiview_shape_evidence.json"),
        "multiview_visual_hull": "reports/multiview_visual_hull_report.json",
        "multiview_quality": _display_path(object_dir / "multiview_seed_quality.json"),
        "sf3d_texture_evidence": "reports/multiview_texture_evidence.json",
        "volume_source": "multiview_visual_hull_proxy",
        "sf3d_volume_role": "not_used_for_volume",
        "does_not_claim_true_3d_reconstruction": True,
    }
    selection = select_pattern_for_recipe(
        recipe,
        None,
        forced_pattern_id=pattern_id,
        forced_confidence=_pattern_confidence(quality, texture_evidence),
        forced_decision_type="multiview_volume_pattern_prior",
        forced_reason="multi-view silhouette volume prior selected a manufacturable pattern family",
        selection_context=selection_context,
    )
    pattern_graph = build_pattern_graph(selection["selected_pattern_id"], parameters=parameter_graph["parameters"])
    pattern_graph["pattern_selection"] = selection
    pattern_graph["parameter_graph"] = {
        "source": "reports/parameter_graph.json",
        "generic_family": parameter_graph.get("pattern", {}).get("generic_family", ""),
        "manual_policy": parameter_graph.get("manual_policy", ""),
        "texture_policy": parameter_graph.get("texture_policy", ""),
    }
    pattern_graph["multiview_volume_prior"] = {
        "source": "multiview_visual_hull_report",
        "shape_evidence": "reports/multiview_shape_evidence.json",
        "visual_hull": "reports/multiview_visual_hull_report.json",
        "parameters": pattern_params,
        "quality_scores": quality.get("scores", {}),
        "visual_hull_quality": visual_hull.get("quality", {}),
        "can_claim_true_3d_reconstruction": False,
    }
    texture_transfer = apply_front_texture_transfer(pattern_graph, metadata, object_dir, reports_dir)
    _write_json(reports_dir / "pattern_selection_report.json", selection)
    _write_json(reports_dir / "papercraft_pattern_graph.json", pattern_graph)

    profile = write_fabrication_profile(reports_dir / "fabrication_profile.json", pattern_graph.get("fabrication_profile"))
    dieline = write_dieline_graph(pattern_graph, reports_dir / "dieline_graph.json", pattern_graph.get("fabrication_profile"))
    manual = write_pattern_assembly_plan(pattern_graph, reports_dir / "pattern_assembly_plan.json")
    chain = write_parameter_chain_reports(parameter_graph, pattern_graph, dieline, manual, reports_dir)
    dieline = chain["dieline_graph"]
    _write_json(reports_dir / "dieline_graph.json", dieline)
    write_dieline_svg(dieline, paper_dir / "pattern_layout.svg")
    manual["connector_compiler"] = chain["manual_compiler"]
    manual.setdefault("qa", {})["manual_compiler_ok"] = bool(chain["manual_compiler"].get("qa", {}).get("ok"))
    manual["qa"]["all_connector_labels_referenced"] = bool(
        chain["manual_compiler"].get("qa", {}).get("all_connector_labels_referenced")
    )
    manual = write_pattern_assembly_thumbnails(pattern_graph, manual, paper_dir / "manual_thumbnails")
    _write_json(reports_dir / "pattern_assembly_plan.json", manual)
    pattern_quality = evaluate_pattern_graph(pattern_graph, dieline, manual)
    _write_json(reports_dir / "pattern_quality_report.json", pattern_quality)

    pattern_recipe = recipe_from_pattern_graph(pattern_graph)
    primitive_graph = primitive_graph_from_pattern_graph(pattern_graph, reports_dir)
    primitive_graph["multiview_volume_prior"] = {
        "enabled": True,
        "source": "multiview_visual_hull_report",
        "can_drive_abstract_mesh_volume": shape_evidence.get("can_drive_abstract_mesh_volume", False),
        "can_claim_true_3d_reconstruction": False,
        "primitive_prior": shape_evidence.get("primitive_prior", {}),
        "visual_hull_dimensions_mm": visual_hull.get("fitted_dimensions_mm", {}),
        "texture_evidence_role": texture_evidence.get("sf3d_evidence_role"),
    }
    _write_json(reports_dir / "primitive_graph.json", primitive_graph)
    primitive_graph = apply_assembly_constraints(pattern_recipe, primitive_graph, reports_dir)
    primitive_graph["multiview_volume_prior"] = {
        "enabled": True,
        "source": "multiview_visual_hull_report",
        "can_claim_true_3d_reconstruction": False,
        "primitive_prior": shape_evidence.get("primitive_prior", {}),
        "visual_hull_dimensions_mm": visual_hull.get("fitted_dimensions_mm", {}),
    }
    _write_json(reports_dir / "primitive_graph_assembled.json", primitive_graph)
    model_texture_manifest = _write_model_texture_manifest(primitive_graph, texture_transfer, reports_dir)

    connector_plan = write_connector_plan(pattern_recipe, reports_dir, primitive_graph)
    cut_plan = write_cut_plan(pattern_recipe, connector_plan, reports_dir, primitive_graph)

    abstract_obj = model_dir / "abstract_mesh.obj"
    pseudo_source = object_dir / "multiview_shape_evidence.json"
    abstract_report = write_abstract_mesh(pseudo_source, abstract_obj, reports_dir, primitive_graph)
    abstract_mesh = read_obj(abstract_obj)
    unfold = unfold_mesh(abstract_mesh, paper=paper, tab_width=tab_width_mm)
    export_svg(unfold, paper_dir / "layout.svg")
    export_multi_svg(unfold, paper_dir / "pages")
    export_pdf(unfold, paper_dir / "layout.pdf")
    export_dxf(unfold, paper_dir / "layout.dxf")
    export_report(unfold, reports_dir / "unfold_report.json")

    report = {
        "stage": "multiview_papercraft_pipeline",
        "status": "succeeded",
        "object_id": object_id,
        "category": category,
        "output_dir": _display_path(output_dir),
        "inputs": {
            "metadata": _display_path(object_dir / "metadata.json"),
            "multiview_quality": _display_path(object_dir / "multiview_seed_quality.json"),
            "multiview_shape_evidence": _display_path(object_dir / "multiview_shape_evidence.json"),
        },
        "roles": {
            "volume": "multi-view visual-hull proxy coarse volume prior",
            "texture_and_front_features": texture_evidence.get("sf3d_evidence_role"),
            "manufacturable_geometry": "pattern/primitive generated AbstractMesh",
        },
        "claims": {
            "can_claim_true_3d_reconstruction": False,
            "can_claim_commercial_product_asset": bool(metadata.get("product_usable", False)),
            "can_claim_manufacturable_abstract_mesh": bool(abstract_report.get("product_output_written")),
            "can_claim_standard_unfold": bool(abstract_report.get("standard_unfold_compatibility", {}).get("can_claim_standard_unfold")),
            "can_claim_connector_geometry": bool(connector_plan.get("quality", {}).get("can_claim_connector_geometry")),
        },
        "pattern": {
            "selected_pattern_id": selection["selected_pattern_id"],
            "parameters": pattern_params,
            "quality": pattern_quality,
        },
        "parameter_chain": {
            "parameter_graph": "reports/parameter_graph.json",
            "connector_graph": "reports/connector_graph.json",
            "dieline_connection_graph": "reports/dieline_connection_graph.json",
            "manual_compiler": "reports/manual_compiler_report.json",
            "viewer_qa": "reports/viewer_qa.json",
            "qa": {
                "parameter_graph_ok": bool(parameter_graph.get("qa", {}).get("ok")),
                "connector_graph_ok": bool(chain["connector_graph"].get("qa", {}).get("ok")),
                "dieline_connection_graph_ok": bool(chain["dieline_connection_graph"].get("qa", {}).get("ok")),
                "manual_compiler_ok": bool(chain["manual_compiler"].get("qa", {}).get("ok")),
                "viewer_qa_ok": bool(chain["viewer_qa"].get("qa", {}).get("ok")),
            },
        },
        "texture_evidence": texture_evidence,
        "texture_transfer": {
            "status": texture_transfer.get("status"),
            "report": "reports/dieline_texture_transfer_report.json",
            "can_claim_texture_transfer": texture_transfer.get("can_claim_texture_transfer", False),
        },
        "visual_hull": {
            "report": "reports/multiview_visual_hull_report.json",
            "dimensions_mm": visual_hull.get("fitted_dimensions_mm", {}),
            "can_claim_true_3d_reconstruction": False,
        },
        "abstract_mesh": {
            "path": _display_path(abstract_obj),
            "quality": abstract_report,
            "texture_manifest": "reports/model_texture_manifest.json",
        },
        "cut_plan": {
            "status": cut_plan.get("score", {}).get("status"),
            "standard_template_coverage": cut_plan.get("score", {}).get("standard_template_coverage"),
            "selected_cut_candidate_id": cut_plan.get("selected_cut_candidate_id"),
            "tab_geometry_score": cut_plan.get("score", {}).get("tab_geometry_score"),
        },
        "unfold": {
            "layout_svg": _display_path(paper_dir / "layout.svg"),
            "layout_pdf": _display_path(paper_dir / "layout.pdf"),
            "report": _display_path(reports_dir / "unfold_report.json"),
            "stats": unfold.stats,
        },
        "manual": {
            "step_count": manual.get("step_count"),
            "thumbnail_files_written": manual.get("qa", {}).get("thumbnail_files_written", 0),
        },
        "model_texture_manifest": model_texture_manifest,
        "warnings": sorted(set(metadata.get("warnings", []) + quality.get("warnings", []))),
    }
    if category == "apple":
        from .apple_effect_showcase import run_apple_effect_showcase

        effect_showcase = run_apple_effect_showcase(object_id, assets_root=assets_root, output_root=output_root)
        report["effect_showcase"] = {
            "status": effect_showcase.get("status"),
            "report": "reports/apple_pattern_effect_showcase.json",
            "effect_count": effect_showcase.get("effect_count", 0),
            "effect_ids": effect_showcase.get("effect_ids", []),
            "refreshed_after_pipeline": True,
        }
    _write_json(reports_dir / "multiview_papercraft_pipeline_report.json", report)
    return report


def _pattern_for_shape(category: str, shape_evidence: dict[str, Any]) -> str:
    primitive_family = str(shape_evidence.get("primitive_prior", {}).get("primitive_family", ""))
    if category in {"apple", "orange", "pear"} or primitive_family == "oval_polyhedron":
        return "gore_ellipsoid"
    if category in {"volleyball", "ball", "sports_ball"}:
        return "gore_ball_with_caps"
    if category in {"strawberry"} or primitive_family == "teardrop_panel_shell":
        return "teardrop_panel_shell"
    if category in {"box", "gift_box"} or primitive_family == "box":
        return "lidded_box"
    return "gore_ellipsoid"


def _pattern_parameters(pattern_id: str, shape_evidence: dict[str, Any], visual_hull: dict[str, Any] | None = None) -> dict[str, Any]:
    if visual_hull and visual_hull.get("can_drive_pattern_parameters"):
        params = pattern_parameters_from_visual_hull(pattern_id, visual_hull)
        if params:
            return params
    dims = (shape_evidence.get("dimension_evidence") or {}).get("pixel_dimensions") or {}
    width = float(dims.get("width") or 500.0)
    depth = float(dims.get("depth") or width)
    height = float(dims.get("height") or width)
    max_dim = max(width, depth, height, 1.0)
    target_height = 90.0
    target_width = max(42.0, min(130.0, width / max_dim * target_height))
    target_depth = max(36.0, min(130.0, depth / max_dim * target_height))
    target_h = max(42.0, min(130.0, height / max_dim * target_height))
    if pattern_id == "gore_ellipsoid":
        return {
            "gore_count": 8,
            "width_mm": round(target_width, 2),
            "depth_mm": round(target_depth, 2),
            "height_mm": round(target_h, 2),
            "equator_radius_mm": round((target_width + target_depth) / 4.0, 2),
            "top_cap_radius_mm": 7,
            "bottom_cap_radius_mm": 6,
            "tab_width_mm": 5,
        }
    if pattern_id == "gore_ball_with_caps":
        diameter = round(max(target_width, target_depth, target_h), 2)
        return {"gore_count": 6, "diameter_mm": diameter, "cap_radius_mm": round(diameter * 0.22, 2), "tab_width_mm": 5}
    if pattern_id == "teardrop_panel_shell":
        return {"panel_count": 8, "height_mm": round(target_h, 2), "shoulder_radius_mm": round(target_width / 2.2, 2), "top_radius_mm": 18, "tab_width_mm": 5}
    if pattern_id == "lidded_box":
        return {"width_mm": round(target_width, 2), "depth_mm": round(target_depth, 2), "height_mm": round(target_h * 0.55, 2), "lid_height_mm": 18, "tab_width_mm": 6}
    return {}


def _write_model_texture_manifest(
    primitive_graph: dict[str, Any],
    texture_transfer: dict[str, Any],
    reports_dir: Path,
) -> dict[str, Any]:
    materials = texture_transfer.get("part_materials", {}) if isinstance(texture_transfer, dict) else {}
    palette = texture_transfer.get("palette", {}) if isinstance(texture_transfer, dict) else {}
    face_start = 0
    ranges = []
    for node in primitive_graph.get("nodes", []):
        mesh = build_primitive_mesh(node)
        face_count = len(mesh.faces)
        part_id = str(node.get("part_id", ""))
        material = materials.get(part_id) or _fallback_material(part_id, palette)
        ranges.append({
            "part_id": part_id,
            "primitive": node.get("primitive", ""),
            "face_start": face_start,
            "face_count": face_count,
            "fill": material.get("fill", "#d8dee2"),
            "stroke": material.get("stroke", "#5d6870"),
            "texture_source": "dieline_texture_transfer_report",
        })
        face_start += face_count
    manifest = {
        "stage": "model_texture_manifest",
        "status": "succeeded" if ranges else "empty",
        "texture_model": "face_range_part_materials_v1",
        "can_claim_uv_texture": False,
        "face_ranges": ranges,
        "palette": palette,
    }
    _write_json(reports_dir / "model_texture_manifest.json", manifest)
    return manifest


def _fallback_material(part_id: str, palette: dict[str, Any]) -> dict[str, str]:
    if "leaf" in part_id:
        return {"fill": str(palette.get("green") or "#2f7d3a"), "stroke": "#285a32"}
    if "stem" in part_id:
        return {"fill": str(palette.get("dark") or "#6c442c"), "stroke": "#45301f"}
    return {"fill": str(palette.get("dominant") or "#d66b4f"), "stroke": str(palette.get("accent") or "#7f2c1d")}


def _pattern_confidence(quality: dict[str, Any], texture_evidence: dict[str, Any]) -> float:
    scores = quality.get("scores", {})
    volume = float(scores.get("coarse_volume_evidence_score", 0.0) or 0.0)
    texture_bonus = 0.04 if texture_evidence.get("front_feature_source") else 0.0
    return round(min(0.95, max(0.72, volume * 0.82 + texture_bonus)), 3)


def _write_texture_evidence(
    metadata: dict[str, Any],
    object_dir: Path,
    reports_dir: Path,
    sf3d_dir: Path | str | None,
) -> dict[str, Any]:
    front = _view_path(metadata, "front")
    sf3d_path = Path(sf3d_dir) if sf3d_dir else None
    sf3d_artifacts: dict[str, str] = {}
    if sf3d_path and sf3d_path.exists():
        for candidate in [sf3d_path / "0" / "mesh.glb", sf3d_path / "mesh.glb", sf3d_path / "texture.png"]:
            if candidate.exists():
                sf3d_artifacts[candidate.name] = _display_path(candidate)
    status = "sf3d_texture_available" if sf3d_artifacts else "front_view_texture_only_sf3d_missing"
    evidence = {
        "stage": "multiview_texture_evidence",
        "status": status,
        "sf3d_evidence_role": "texture_front_features_only_not_volume",
        "sf3d_volume_role": "not_used_for_volume",
        "front_feature_source": _display_path(front) if front else "",
        "sf3d_artifacts": sf3d_artifacts,
        "policy": (
            "SF3D may preserve texture/front visible details, but volume comes from multi-view masks and "
            "manufacturable geometry comes from pattern/primitive generation."
        ),
    }
    _write_json(reports_dir / "multiview_texture_evidence.json", evidence)
    return evidence


def _view_path(metadata: dict[str, Any], label: str) -> Path | None:
    for item in metadata.get("views", []):
        if item.get("label") == label and item.get("path"):
            path = Path(str(item["path"]))
            return path if path.is_absolute() else ROOT / path
    return None


def _recipe_from_shape_evidence(category: str, shape_evidence: dict[str, Any]) -> dict[str, Any]:
    primitive = shape_evidence.get("primitive_prior", {}).get("primitive_family") or "oval_polyhedron"
    return {
        "id": category or "multiview_object",
        "display_name": (category or "Multiview Object").replace("_", " ").title(),
        "category": category,
        "strategy": "multiview_volume_prior",
        "parts": [{"id": "body", "label": "Body", "primitive": primitive, "representation": "3d_volume"}],
        "connectors": [{"id": "body_wrap", "type": "wrap_seam", "from_part": "body", "to_part": "body", "order": 1}],
        "cut_policy": {"prefer": ["hidden_seam"], "protect": ["front_visible_texture"]},
        "manual_order": ["body"],
    }


def _manifest_entry(object_id: str) -> dict[str, Any] | None:
    manifest = load_multiview_manifest(DEFAULT_MANIFEST)
    for entry in manifest.get("objects", []):
        if entry.get("object_id") == object_id:
            return entry
    return None


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise MultiviewPapercraftError(f"required JSON missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _display_path(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()
