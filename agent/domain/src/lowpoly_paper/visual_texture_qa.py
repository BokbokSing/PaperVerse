from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parents[2]
SOURCE_VIEW_ORDER = ("front", "left", "back")
RENDER_VIEW_ORDER = ("front", "left", "back", "right", "top", "bottom")
VIEW_ORDER = SOURCE_VIEW_ORDER


def run_blender_visual_texture_qa(
    input_glb: Path | str,
    source_views: dict[str, Path | str],
    *,
    output_dir: Path | str,
    report_path: Path | str | None = None,
    blender_bin: Path | str | None = None,
    resolution: int = 512,
    camera_graph: Path | str | None = None,
    texture_bake_report: Path | str | dict[str, Any] | None = None,
) -> dict[str, Any]:
    input_glb = Path(input_glb)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(report_path) if report_path else output_dir / "blender_visual_texture_qa.json"
    blender = _resolve_blender(blender_bin)
    camera_payload = json.loads(Path(camera_graph).read_text(encoding="utf-8")) if camera_graph is not None and Path(camera_graph).is_file() else {}
    canonical_verified = bool(
        camera_payload.get("schema_version") == "v1.8"
        and camera_payload.get("claims", {}).get("can_claim_canonical_frame_unambiguous", False)
    )
    bake_payload = _load_report(texture_bake_report)
    if not blender:
        report = _failed_report("Blender CLI is unavailable; rendered visual texture QA cannot run")
        _write_json(report_path, report)
        return report
    script = ROOT / "scripts" / "blender_render_texture_qa.py"
    command = [
        blender,
        "-b",
        "--python",
        str(script),
        "--",
        "--input-glb",
        str(input_glb),
        "--output-dir",
        str(output_dir),
        "--resolution",
        str(resolution),
    ]
    if camera_graph is not None:
        command.extend(["--camera-graph", str(Path(camera_graph))])
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        report = _failed_report(
            f"Blender render failed with exit {completed.returncode}",
            stdout=completed.stdout[-3000:],
            stderr=completed.stderr[-3000:],
        )
        _write_json(report_path, report)
        return report

    view_reports: list[dict[str, Any]] = []
    contact_items: list[tuple[str, Image.Image | None, Image.Image]] = []
    render_complete: dict[str, bool] = {}
    for view_name in RENDER_VIEW_ORDER:
        source_value = source_views.get(view_name)
        source_path = Path(source_value) if source_value else Path("__missing_source_view__")
        render_path = output_dir / f"{view_name}.png"
        if not render_path.exists():
            render_complete[view_name] = False
            view_reports.append({"view": view_name, "status": "missing_render", "score": 0.0})
            continue
        rendered = Image.open(render_path).convert("RGBA")
        alpha_pixels = int(np.count_nonzero(np.asarray(rendered.getchannel("A"), dtype=np.uint8) >= 16))
        render_complete[view_name] = alpha_pixels >= 64
        if not source_path.exists():
            aligned_render = _subject_crop(rendered, 256)
            view_reports.append({
                "view": view_name,
                "status": "render_only",
                "render": _display_path(render_path),
                "foreground_pixel_count": alpha_pixels,
                "render_complete": render_complete[view_name],
            })
            contact_items.append((view_name, None, aligned_render))
            continue
        source = Image.open(source_path).convert("RGBA")
        metrics, aligned_source, aligned_render = compare_render_to_source(source, rendered)
        view_reports.append({
            "view": view_name,
            "status": "measured",
            "source": _display_path(source_path),
            "render": _display_path(render_path),
            "render_complete": render_complete[view_name],
            **metrics,
        })
        contact_items.append((view_name, aligned_source, aligned_render))
    contact_path = output_dir / "source_vs_render_contact_sheet.png"
    _write_contact_sheet(contact_items, contact_path)
    scores = [float(item.get("score", 0.0)) for item in view_reports if item.get("view") in SOURCE_VIEW_ORDER and item.get("status") == "measured"]
    average_score = float(np.mean(scores)) if scores else 0.0
    minimum_score = min(scores) if scores else 0.0
    front = next((item for item in view_reports if item.get("view") == "front"), {})
    front_feature_score = float(front.get("distinctive_feature_score", 0.0))
    visual_surface_coverage = float(
        bake_payload.get("metrics", {}).get("per_texel_visual_coverage", 0.0)
    )
    source_surface_coverage = float(
        bake_payload.get("metrics", {}).get("per_texel_source_coverage", 0.0)
    )
    full_surface_score = average_score * visual_surface_coverage
    hard_failures: list[str] = []
    if len(scores) != len(SOURCE_VIEW_ORDER):
        hard_failures.append("missing_rendered_qa_view")
    six_view_complete = all(render_complete.get(name, False) for name in RENDER_VIEW_ORDER)
    if not six_view_complete:
        hard_failures.append("six_view_render_incomplete")
    if not canonical_verified:
        hard_failures.append("canonical_frame_not_verified")
    if average_score < 0.66:
        hard_failures.append("rendered_multiview_source_fidelity_low")
    if minimum_score < 0.5:
        hard_failures.append("one_or_more_rendered_views_failed")
    if front_feature_score < 0.42:
        hard_failures.append("front_distinctive_features_not_retained")
    surface_coverage_passed = visual_surface_coverage >= 0.90
    if not surface_coverage_passed:
        hard_failures.append("six_view_texture_surface_coverage_low")
    passed = not hard_failures
    report = {
        "schema_version": "v1.8",
        "stage": "blender_visual_texture_qa",
        "algorithm": (
            "canonical_six_view_unlit_final_glb_source_view_comparison_v1_8"
            if camera_graph is not None
            else "orthographic_unlit_final_glb_source_view_comparison_v1"
        ),
        "status": "passed" if passed else "failed",
        "input_glb": _display_path(input_glb),
        "blender": blender,
        "views": view_reports,
        "metrics": {
            "average_rendered_source_fidelity_score": round(average_score, 4),
            "minimum_rendered_view_score": round(minimum_score, 4),
            "front_distinctive_feature_score": round(front_feature_score, 4),
            "six_view_render_count": sum(1 for value in render_complete.values() if value),
            "source_surface_coverage": round(source_surface_coverage, 5),
            "visual_surface_coverage": round(visual_surface_coverage, 5),
            "full_surface_texture_score": round(full_surface_score, 4),
            "visual_surface_coverage_threshold": 0.90,
        },
        "claims": {
            "can_claim_blender_rendered_visual_source_fidelity": passed,
            "can_claim_calibrated_blender_qa_camera": canonical_verified,
            "can_claim_canonical_frame_blender_qa": canonical_verified,
            "can_claim_six_view_render_complete": six_view_complete,
            "can_claim_six_view_texture_surface_coverage": surface_coverage_passed,
        },
        "hard_failures": hard_failures,
        "outputs": {
            "contact_sheet": _display_path(contact_path),
            "render_dir": _display_path(output_dir),
        },
        "blender_stdout_tail": completed.stdout[-1200:],
        "claim_boundary": (
            "The final exported GLB was re-imported and rendered by Blender with an unlit albedo material. "
            "Source-view similarity and full-surface texture coverage are separate conjunctive checks. This tests "
            "viewer-visible texture placement, not paper print color calibration."
        ),
    }
    _write_json(report_path, report)
    return report


def compare_render_to_source(source: Image.Image, rendered: Image.Image, *, size: int = 256) -> tuple[dict[str, Any], Image.Image, Image.Image]:
    source_aligned = _subject_crop(source, size)
    render_aligned = _subject_crop(rendered, size)
    source_arr = np.asarray(source_aligned, dtype=np.uint8)
    render_arr = np.asarray(render_aligned, dtype=np.uint8)
    source_mask = source_arr[:, :, 3] >= 16
    render_mask = render_arr[:, :, 3] >= 16
    union = source_mask | render_mask
    if not np.any(union):
        return {
            "score": 0.0,
            "color_histogram_score": 0.0,
            "structural_similarity_score": 0.0,
            "edge_alignment_score": 0.0,
            "distinctive_feature_score": 0.0,
            "silhouette_iou": 0.0,
        }, source_aligned, render_aligned
    source_rgb = _composite_neutral(source_arr)
    render_rgb = _composite_neutral(render_arr)
    color_score = _histogram_similarity(source_rgb[source_mask], render_rgb[render_mask])
    structural_score = _local_ssim(_gray(source_rgb), _gray(render_rgb), union)
    edge_score = _edge_alignment(_gray(source_rgb), _gray(render_rgb), source_mask, render_mask)
    feature_score = _distinctive_feature_score(source_rgb, render_rgb, source_mask, render_mask)
    silhouette_iou = float(np.count_nonzero(source_mask & render_mask) / max(np.count_nonzero(union), 1))
    score = (
        color_score * 0.20
        + structural_score * 0.30
        + edge_score * 0.15
        + feature_score * 0.20
        + silhouette_iou * 0.15
    )
    return {
        "score": round(float(np.clip(score, 0.0, 1.0)), 4),
        "color_histogram_score": round(color_score, 4),
        "structural_similarity_score": round(structural_score, 4),
        "edge_alignment_score": round(edge_score, 4),
        "distinctive_feature_score": round(feature_score, 4),
        "silhouette_iou": round(silhouette_iou, 4),
    }, source_aligned, render_aligned


def combine_visual_texture_gates(base_gate: dict[str, Any], rendered_gate: dict[str, Any]) -> dict[str, Any]:
    output = json.loads(json.dumps(base_gate))
    render_passed = bool(rendered_gate.get("claims", {}).get("can_claim_blender_rendered_visual_source_fidelity", False))
    output["rendered_visual_qa"] = rendered_gate
    output.setdefault("metrics", {}).update(rendered_gate.get("metrics", {}))
    failures = list(output.get("hard_failures", []))
    if not render_passed:
        failures.extend(item for item in rendered_gate.get("hard_failures", []) if item not in failures)
        if not rendered_gate.get("hard_failures"):
            failures.append("blender_rendered_visual_qa_failed")
    output["hard_failures"] = failures
    base_passed = bool(output.get("claims", {}).get("can_claim_complete_v1_6_visual_texture", False))
    output["claims"]["can_claim_blender_rendered_visual_source_fidelity"] = render_passed
    output["claims"]["can_claim_complete_v1_6_visual_texture"] = base_passed and render_passed
    output["status"] = "passed" if base_passed and render_passed else "failed"
    return output


def _subject_crop(image: Image.Image, size: int) -> Image.Image:
    rgba = image.convert("RGBA")
    alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
    foreground = alpha >= 16
    if not np.any(foreground):
        bbox = (0, 0, rgba.width, rgba.height)
    else:
        ys, xs = np.where(foreground)
        pad_x = max(2, round((xs.max() - xs.min() + 1) * 0.04))
        pad_y = max(2, round((ys.max() - ys.min() + 1) * 0.04))
        bbox = (
            max(0, int(xs.min()) - pad_x),
            max(0, int(ys.min()) - pad_y),
            min(rgba.width, int(xs.max()) + 1 + pad_x),
            min(rgba.height, int(ys.max()) + 1 + pad_y),
        )
    return rgba.crop(bbox).resize((size, size), Image.Resampling.LANCZOS)


def _composite_neutral(rgba: np.ndarray) -> np.ndarray:
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    return np.clip(rgba[:, :, :3].astype(np.float32) * alpha + 127.0 * (1.0 - alpha), 0, 255).astype(np.uint8)


def _histogram_similarity(left: np.ndarray, right: np.ndarray) -> float:
    if not len(left) or not len(right):
        return 0.0
    scores = []
    for channel in range(3):
        a, _ = np.histogram(left[:, channel], bins=16, range=(0, 256))
        b, _ = np.histogram(right[:, channel], bins=16, range=(0, 256))
        a = a.astype(np.float64) / max(a.sum(), 1.0)
        b = b.astype(np.float64) / max(b.sum(), 1.0)
        scores.append(float(np.sum(np.sqrt(a * b))))
    return float(np.mean(scores))


def _gray(rgb: np.ndarray) -> np.ndarray:
    return (rgb[:, :, 0] * 0.2126 + rgb[:, :, 1] * 0.7152 + rgb[:, :, 2] * 0.0722).astype(np.float32) / 255.0


def _local_ssim(left: np.ndarray, right: np.ndarray, mask: np.ndarray) -> float:
    try:
        import cv2

        mu_left = cv2.GaussianBlur(left, (11, 11), 1.5)
        mu_right = cv2.GaussianBlur(right, (11, 11), 1.5)
        sigma_left = cv2.GaussianBlur(left * left, (11, 11), 1.5) - mu_left * mu_left
        sigma_right = cv2.GaussianBlur(right * right, (11, 11), 1.5) - mu_right * mu_right
        sigma_cross = cv2.GaussianBlur(left * right, (11, 11), 1.5) - mu_left * mu_right
        c1, c2 = 0.01**2, 0.03**2
        score_map = ((2 * mu_left * mu_right + c1) * (2 * sigma_cross + c2)) / (
            (mu_left * mu_left + mu_right * mu_right + c1) * (sigma_left + sigma_right + c2) + 1e-8
        )
        return float(np.clip(np.mean(score_map[mask]), 0.0, 1.0))
    except ImportError:
        mae = float(np.mean(np.abs(left[mask] - right[mask])))
        return max(0.0, 1.0 - mae * 1.8)


def _edge_alignment(left: np.ndarray, right: np.ndarray, left_mask: np.ndarray, right_mask: np.ndarray) -> float:
    try:
        import cv2

        edge_left = cv2.Canny((left * 255).astype(np.uint8), 55, 130) > 0
        edge_right = cv2.Canny((right * 255).astype(np.uint8), 55, 130) > 0
        edge_left &= left_mask
        edge_right &= right_mask
        kernel = np.ones((5, 5), dtype=np.uint8)
        near_left = cv2.dilate(edge_left.astype(np.uint8), kernel) > 0
        near_right = cv2.dilate(edge_right.astype(np.uint8), kernel) > 0
        precision = np.count_nonzero(edge_right & near_left) / max(np.count_nonzero(edge_right), 1)
        recall = np.count_nonzero(edge_left & near_right) / max(np.count_nonzero(edge_left), 1)
        return float(2 * precision * recall / max(precision + recall, 1e-8))
    except ImportError:
        return 0.0


def _distinctive_feature_score(source: np.ndarray, rendered: np.ndarray, source_mask: np.ndarray, render_mask: np.ndarray) -> float:
    source_luma = _gray(source)
    render_luma = _gray(rendered)
    source_sat = (source.max(axis=2).astype(np.float32) - source.min(axis=2).astype(np.float32)) / 255.0
    render_sat = (rendered.max(axis=2).astype(np.float32) - rendered.min(axis=2).astype(np.float32)) / 255.0
    pairs = [
        ((source_luma < 0.22) & source_mask, (render_luma < 0.22) & render_mask),
        ((source_luma > 0.76) & (source_sat < 0.22) & source_mask, (render_luma > 0.76) & (render_sat < 0.22) & render_mask),
    ]
    scores = [_tolerant_mask_f1(left, right) for left, right in pairs if np.count_nonzero(left) >= 24]
    return float(np.mean(scores)) if scores else 0.0


def _tolerant_mask_f1(left: np.ndarray, right: np.ndarray) -> float:
    try:
        import cv2

        kernel = np.ones((9, 9), dtype=np.uint8)
        near_left = cv2.dilate(left.astype(np.uint8), kernel) > 0
        near_right = cv2.dilate(right.astype(np.uint8), kernel) > 0
    except ImportError:
        near_left, near_right = left, right
    precision = np.count_nonzero(right & near_left) / max(np.count_nonzero(right), 1)
    recall = np.count_nonzero(left & near_right) / max(np.count_nonzero(left), 1)
    return float(2 * precision * recall / max(precision + recall, 1e-8))


def _write_contact_sheet(items: list[tuple[str, Image.Image | None, Image.Image]], path: Path) -> None:
    tile = 256
    sheet = Image.new("RGB", (tile * 2, max(1, len(items)) * (tile + 28)), (245, 247, 248))
    draw = ImageDraw.Draw(sheet)
    for row, (name, source, rendered) in enumerate(items):
        y = row * (tile + 28)
        if source is not None:
            sheet.paste(_neutral_preview(source), (0, y))
        else:
            placeholder = Image.new("RGB", (tile, tile), (226, 229, 231))
            ImageDraw.Draw(placeholder).text((12, 12), "no source view", fill=(82, 92, 98))
            sheet.paste(placeholder, (0, y))
        sheet.paste(_neutral_preview(rendered), (tile, y))
        draw.text((8, y + tile + 6), f"{name}: {'source' if source is not None else 'render-only QA'}", fill=(20, 28, 32))
        draw.text((tile + 8, y + tile + 6), f"{name}: final GLB render", fill=(20, 28, 32))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def _neutral_preview(image: Image.Image) -> Image.Image:
    background = Image.new("RGBA", image.size, (127, 127, 127, 255))
    background.alpha_composite(image.convert("RGBA"))
    return background.convert("RGB")


def _resolve_blender(value: Path | str | None) -> str | None:
    if value:
        path = Path(value)
        return str(path) if path.exists() else None
    return shutil.which("blender") or ("/opt/homebrew/bin/blender" if Path("/opt/homebrew/bin/blender").exists() else None)


def _failed_report(reason: str, **details: Any) -> dict[str, Any]:
    return {
        "schema_version": "v1.6",
        "stage": "blender_visual_texture_qa",
        "status": "failed",
        "error": reason,
        "claims": {"can_claim_blender_rendered_visual_source_fidelity": False},
        "hard_failures": ["blender_rendered_visual_qa_unavailable"],
        **details,
    }


def _display_path(path: Path | str) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_report(value: Path | str | dict[str, Any] | None) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    path = Path(value)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
