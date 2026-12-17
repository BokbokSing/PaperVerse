from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_VIDEO_NAME = "assembly_evidence.mp4"
DEFAULT_REPORT_NAME = "assembly_video_report.json"
DEFAULT_MANIFEST_NAME = "assembly_video_manifest.json"
DEFAULT_FRAMES_DIR = "assembly_video_frames"


def build_effect_assembly_video_manifest(
    effect_dir: Path | str,
    *,
    object_id: str = "",
    algorithm_id: str = "gore_ellipsoid_apple",
    fps: int = 24,
    frame_count: int = 144,
    resolution: tuple[int, int] = (1280, 720),
) -> dict[str, Any]:
    effect_dir = Path(effect_dir)
    gore_body = _read_json(effect_dir / "gore_body_model.json")
    fold_map = _read_json(effect_dir / "fold_map.json")
    edge_mate_map = _read_json(effect_dir / "edge_mate_map.json")
    reverse_assembly = _read_json(effect_dir / "reverse_assembly_report.json")
    panel_count = int(fold_map.get("panel_count", gore_body.get("gore_count", 0)) or 0)
    side_labels = [str(item.get("label", "")) for item in edge_mate_map.get("side_seams", [])]
    top_labels = [str(item.get("label", "")) for item in edge_mate_map.get("top_closure", [])]
    bottom_labels = [str(item.get("label", "")) for item in edge_mate_map.get("bottom_closure", [])]
    feature_labels = [str(item.get("label", "")) for item in edge_mate_map.get("feature_connectors", [])]
    phases = _phase_timeline(frame_count)
    reverse_ok = bool(reverse_assembly.get("qa", {}).get("can_claim_hand_buildable"))
    fold_ok = bool(fold_map.get("qa", {}).get("ok"))
    edge_ok = bool(edge_mate_map.get("qa", {}).get("ok"))
    can_render = panel_count >= 6 and fold_ok and edge_ok and reverse_ok
    return {
        "schema_version": "v1",
        "stage": "assembly_video_manifest",
        "algorithm": "blender-gore-assembly-evidence-video-v1",
        "object_id": object_id,
        "algorithm_id": algorithm_id,
        "effect_dir": effect_dir.as_posix(),
        "source_artifacts": {
            "gore_body_model": "gore_body_model.json",
            "fold_map": "fold_map.json",
            "edge_mate_map": "edge_mate_map.json",
            "reverse_assembly_report": "reverse_assembly_report.json",
            "layout_svg": "layout.svg",
            "model_obj": "model.obj",
        },
        "outputs": {
            "video": DEFAULT_VIDEO_NAME,
            "render_report": DEFAULT_REPORT_NAME,
            "frames_dir": DEFAULT_FRAMES_DIR,
            "animation_frames_dir": f"{DEFAULT_FRAMES_DIR}/animation",
            "animation_frame_pattern": f"{DEFAULT_FRAMES_DIR}/animation/frame_####.png",
            "key_frames": {
                "assembled_3d": f"{DEFAULT_FRAMES_DIR}/assembled_3d.png",
                "unfolded_2d": f"{DEFAULT_FRAMES_DIR}/unfolded_2d.png",
                "reverse_assembly": f"{DEFAULT_FRAMES_DIR}/reverse_assembly.png",
                "final_assembled": f"{DEFAULT_FRAMES_DIR}/final_assembled.png",
            },
        },
        "render_settings": {
            "fps": int(fps),
            "frame_count": int(frame_count),
            "resolution": {"width": int(resolution[0]), "height": int(resolution[1])},
            "engine": "BLENDER_EEVEE_NEXT",
        },
        "phase_timeline": phases,
        "assembly_evidence": {
            "panel_count": panel_count,
            "side_seams": side_labels,
            "top_closure": top_labels,
            "bottom_closure": bottom_labels,
            "feature_connectors": feature_labels,
            "manual_steps": reverse_assembly.get("manual_steps", []),
            "final_closure_label": _final_closure_label(edge_mate_map),
        },
        "claim_boundary": {
            "is_video_evidence": True,
            "is_physics_simulation": False,
            "is_source_mesh_unfold": False,
            "uses_same_pattern_evidence_as_effect": True,
            "purpose": "Visualize edge mapping and assembly sequence from validated pattern evidence.",
        },
        "qa": {
            "ok": can_render,
            "can_render_video_evidence": can_render,
            "can_claim_video_evidence": False,
            "source_reverse_assembly_ok": reverse_ok,
            "source_fold_map_ok": fold_ok,
            "source_edge_mate_map_ok": edge_ok,
            "issues": [] if can_render else _manifest_issues(panel_count, fold_ok, edge_ok, reverse_ok),
        },
    }


def write_effect_assembly_video_manifest(
    effect_dir: Path | str,
    *,
    object_id: str = "",
    algorithm_id: str = "gore_ellipsoid_apple",
    fps: int = 24,
    frame_count: int = 144,
    resolution: tuple[int, int] = (1280, 720),
) -> dict[str, Any]:
    effect_dir = Path(effect_dir)
    manifest = build_effect_assembly_video_manifest(
        effect_dir,
        object_id=object_id,
        algorithm_id=algorithm_id,
        fps=fps,
        frame_count=frame_count,
        resolution=resolution,
    )
    _write_json(effect_dir / DEFAULT_MANIFEST_NAME, manifest)
    return manifest


def update_effect_report_with_assembly_video(
    effect_dir: Path | str,
    manifest: dict[str, Any] | None = None,
    *,
    rendered: bool | None = None,
) -> dict[str, Any]:
    effect_dir = Path(effect_dir)
    report_path = effect_dir / "effect_report.json"
    report = _read_json(report_path)
    manifest = manifest or _read_json(effect_dir / DEFAULT_MANIFEST_NAME)
    video_path = effect_dir / manifest["outputs"]["video"]
    render_report_path = effect_dir / manifest["outputs"]["render_report"]
    rendered = bool(video_path.exists() and render_report_path.exists()) if rendered is None else bool(rendered)
    qa = dict(manifest.get("qa", {}))
    qa["can_claim_video_evidence"] = bool(rendered and qa.get("can_render_video_evidence"))
    report["assembly_video"] = {
        "manifest": DEFAULT_MANIFEST_NAME,
        "video": manifest["outputs"]["video"] if video_path.exists() else "",
        "expected_video": manifest["outputs"]["video"],
        "render_report": manifest["outputs"]["render_report"] if render_report_path.exists() else "",
        "available": rendered,
        "qa": qa,
    }
    artifacts = report.setdefault("artifacts", {})
    artifacts["assembly_video_manifest"] = DEFAULT_MANIFEST_NAME
    if render_report_path.exists():
        artifacts["assembly_video_report"] = manifest["outputs"]["render_report"]
    if video_path.exists():
        artifacts["assembly_video_mp4"] = manifest["outputs"]["video"]
    for key, rel in manifest.get("outputs", {}).get("key_frames", {}).items():
        if (effect_dir / rel).exists():
            artifacts[f"assembly_video_frame_{key}"] = rel
    _write_json(report_path, report)
    return report


def refresh_showcase_effect_paths(showcase_path: Path | str, algorithm_id: str, effect_report: dict[str, Any]) -> dict[str, Any]:
    showcase_path = Path(showcase_path)
    showcase = _read_json(showcase_path)
    artifacts = effect_report.get("artifacts", {})
    for effect in showcase.get("effects", []):
        if effect.get("algorithm_id") != algorithm_id:
            continue
        effect["paths"] = {key: f"apple_effects/{algorithm_id}/{value}" for key, value in artifacts.items()}
        effect["assembly_video"] = effect_report.get("assembly_video", {})
        break
    _write_json(showcase_path, showcase)
    return showcase


def _phase_timeline(frame_count: int) -> list[dict[str, Any]]:
    frame_count = max(96, int(frame_count))
    return [
        {"phase": "assembled_3d_hold", "frame_start": 1, "frame_end": max(18, frame_count // 6)},
        {"phase": "unfold_3d_to_2d", "frame_start": max(19, frame_count // 6 + 1), "frame_end": frame_count // 2},
        {"phase": "inspect_2d_layout", "frame_start": frame_count // 2 + 1, "frame_end": frame_count * 2 // 3},
        {"phase": "reverse_assembly_2d_to_3d", "frame_start": frame_count * 2 // 3 + 1, "frame_end": frame_count - frame_count // 8},
        {"phase": "final_assembled_with_labels", "frame_start": frame_count - frame_count // 8 + 1, "frame_end": frame_count},
    ]


def _final_closure_label(edge_mate_map: dict[str, Any]) -> str:
    for item in edge_mate_map.get("side_seams", []):
        if item.get("final_closure"):
            return str(item.get("label", ""))
    return ""


def _manifest_issues(panel_count: int, fold_ok: bool, edge_ok: bool, reverse_ok: bool) -> list[str]:
    issues = []
    if panel_count < 6:
        issues.append("insufficient_panel_count")
    if not fold_ok:
        issues.append("fold_map_not_ok")
    if not edge_ok:
        issues.append("edge_mate_map_not_ok")
    if not reverse_ok:
        issues.append("reverse_assembly_not_ok")
    return issues


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
