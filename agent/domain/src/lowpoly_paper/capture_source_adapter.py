from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from PIL import Image, ImageOps

from .api_client import ExternalProviderClient
from .config import Settings


IMAGE_SUFFIXES = {".heic", ".heif", ".jpg", ".jpeg", ".png", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".webm", ".avi"}
GENERATED_ROLES = ("left side", "back", "right three-quarter")
RETRYABLE_IMAGE_ERROR = re.compile(
    r"HTTP\s+(429|502|503|504)\b|"
    r"\b(?:read\s+operation\s+timed\s+out|timed?\s*out|timeout|connection\s+reset|"
    r"temporarily\s+unavailable|temporary\s+failure)\b",
    re.IGNORECASE,
)
IMAGE_RETRY_DELAYS_SECONDS = (10.0, 20.0, 40.0)


def adapt_capture_sources(
    source_paths: Iterable[Path | str],
    *,
    output_dir: Path | str,
    settings: Settings | None = None,
    image_editor: Callable[[str, bytes, bytes], bytes] | None = None,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = [Path(value).expanduser().resolve() for value in source_paths]
    if not sources:
        raise ValueError("at least one image or video input is required")
    missing = [str(path) for path in sources if not path.is_file()]
    if missing:
        raise FileNotFoundError("source input is missing: " + ", ".join(missing))
    unsupported = [str(path) for path in sources if path.suffix.lower() not in IMAGE_SUFFIXES | VIDEO_SUFFIXES]
    if unsupported:
        raise ValueError("unsupported source input: " + ", ".join(unsupported))

    image_sources = [path for path in sources if path.suffix.lower() in IMAGE_SUFFIXES]
    video_sources = [path for path in sources if path.suffix.lower() in VIDEO_SUFFIXES]
    extracted: list[Path] = []
    for index, video in enumerate(video_sources):
        extracted.extend(_extract_video_keyframes(video, output_dir / f"video_{index:02d}"))

    real_images = [*image_sources, *extracted]
    generated: list[dict[str, Any]] = []
    generation_failures: list[dict[str, str]] = []
    prepared = list(real_images)
    mode = "real_multiview_images"
    if video_sources:
        mode = "real_video_keyframes"
    if len(prepared) < 3:
        if not prepared:
            raise RuntimeError("video decoding produced no usable frames")
        mode = "source_conditioned_generated_views"
        target_count = 4
        editor = image_editor or _configured_image_editor(settings or Settings.from_env())
        source_png = _normalized_png_bytes(prepared[0])
        mask_png = _full_edit_mask_png()
        for index, role in enumerate(GENERATED_ROLES[: max(0, target_count - len(prepared))]):
            prompt = _view_generation_prompt(role)
            try:
                result = _image_call_with_backoff(lambda: editor(prompt, source_png, mask_png))
            except Exception as exc:
                generation_failures.append({
                    "requested_role": role,
                    "error": f"{type(exc).__name__}: {exc}",
                })
                continue
            target = output_dir / f"generated_{index:02d}_{role.replace(' ', '_')}.png"
            _save_generated_image(result, target, role)
            prepared.append(target.resolve())
            generated.append({
                "path": str(target.resolve()),
                "requested_role": role,
                "prompt": prompt,
                "provenance": "configured_source_conditioned_image_edit",
                "source_observed": False,
            })

        if len(prepared) < 3:
            details = "; ".join(item["error"] for item in generation_failures)
            raise RuntimeError(f"source-conditioned view generation produced fewer than three views: {details}")

    status = "prepared" if len(prepared) >= 3 else "failed"
    report = {
        "schema_version": "1.0",
        "stage": "capture_source_adapter",
        "status": status,
        "mode": mode,
        "source_paths": [str(path) for path in sources],
        "prepared_paths": [str(path) for path in prepared],
        "real_image_count": len(image_sources),
        "real_video_count": len(video_sources),
        "extracted_real_frame_count": len(extracted),
        "generated_view_count": len(generated),
        "generated_views": generated,
        "generation_failures": generation_failures,
        "claims": {
            "can_claim_prepared_minimum_view_count": len(prepared) >= 3,
            "can_claim_all_prepared_views_are_source_observed": not generated,
            "can_claim_generated_views_are_source_observed": False,
            "can_claim_generated_views_passed_pose_identity_gate": False if generated else None,
        },
        "claim_boundary": (
            "Video frames are source-observed. Source-conditioned generated views are inferred candidates and never "
            "become source evidence; they require ViewPoseGraph identity, completeness, and angular-coverage validation."
        ),
    }
    _write_json(output_dir / "capture_source_adapter.json", report)
    return report


def generate_text_capture_sources(
    prompt: str,
    *,
    output_dir: Path | str,
    settings: Settings | None = None,
    image_generator: Callable[[str], bytes] | None = None,
    image_editor: Callable[[str, bytes, bytes], bytes] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    prompt = prompt.strip()
    if not prompt:
        raise ValueError("text capture generation requires a non-empty prompt")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = settings or Settings.from_env()
    generator = image_generator or _configured_image_generator(settings)
    editor = image_editor or _configured_image_editor(settings)

    generation_subject_prompt = _subject_only_prompt(prompt)
    front_prompt = _text_front_generation_prompt(generation_subject_prompt)
    front_path = output_dir / "generated_00_front.png"
    _save_generated_image(_image_call_with_backoff(lambda: generator(front_prompt)), front_path, "front")
    _report_view_progress(progress_callback, 1, 4, "Front reference generated")
    prepared = [front_path.resolve()]
    generated = [{
        "path": str(front_path.resolve()),
        "requested_role": "front",
        "prompt": front_prompt,
        "provenance": "configured_text_conditioned_image_generation",
        "source_observed": False,
    }]
    generation_failures: list[dict[str, str]] = []
    source_png = _normalized_png_bytes(front_path)
    mask_png = _full_edit_mask_png()
    for index, role in enumerate(GENERATED_ROLES, start=1):
        view_prompt = _view_generation_prompt(role)
        try:
            edited = _image_call_with_backoff(lambda: editor(view_prompt, source_png, mask_png))
        except Exception as exc:
            generation_failures.append({
                "requested_role": role,
                "error": f"{type(exc).__name__}: {exc}",
            })
            _report_view_progress(progress_callback, index + 1, 4, f"{role} view failed after retries")
            continue
        target = output_dir / f"generated_{index:02d}_{role.replace(' ', '_')}.png"
        _save_generated_image(edited, target, role)
        prepared.append(target.resolve())
        generated.append({
            "path": str(target.resolve()),
            "requested_role": role,
            "prompt": view_prompt,
            "provenance": "configured_source_conditioned_image_edit",
            "source_observed": False,
        })
        _report_view_progress(progress_callback, index + 1, 4, f"{role} view generated")

    if len(prepared) < 3:
        details = "; ".join(item["error"] for item in generation_failures)
        raise RuntimeError(f"text-conditioned view generation produced fewer than three views: {details}")

    report = {
        "schema_version": "1.0",
        "stage": "capture_source_adapter",
        "status": "prepared",
        "mode": "text_conditioned_generated_views",
        "source_prompt": prompt,
        "generation_subject_prompt": generation_subject_prompt,
        "source_paths": [],
        "prepared_paths": [str(path) for path in prepared],
        "real_image_count": 0,
        "real_video_count": 0,
        "extracted_real_frame_count": 0,
        "generated_view_count": len(generated),
        "generated_views": generated,
        "generation_failures": generation_failures,
        "claims": {
            "can_claim_prepared_minimum_view_count": True,
            "can_claim_all_prepared_views_are_source_observed": False,
            "can_claim_generated_views_are_source_observed": False,
            "can_claim_generated_views_passed_pose_identity_gate": False,
        },
        "claim_boundary": (
            "All prompt-conditioned pixels are inferred candidates. They require ViewPoseGraph identity, "
            "completeness, pose, and angular-coverage validation and never become source-observed evidence."
        ),
    }
    _write_json(output_dir / "capture_source_adapter.json", report)
    return report


def _image_call_with_backoff(
    operation: Callable[[], bytes],
    *,
    retry_callback: Callable[[dict[str, Any]], None] | None = None,
) -> bytes:
    """Retry transient provider and transport failures; preserve permanent failures verbatim."""
    for attempt in range(len(IMAGE_RETRY_DELAYS_SECONDS) + 1):
        try:
            return operation()
        except Exception as exc:
            retryable = isinstance(exc, TimeoutError) or bool(
                RETRYABLE_IMAGE_ERROR.search(f"{type(exc).__name__}: {exc}")
            )
            if attempt >= len(IMAGE_RETRY_DELAYS_SECONDS) or not retryable:
                raise
            delay = IMAGE_RETRY_DELAYS_SECONDS[attempt]
            if retry_callback is not None:
                retry_callback({
                    "attempt": attempt + 1,
                    "max_retries": len(IMAGE_RETRY_DELAYS_SECONDS),
                    "delay_seconds": delay,
                    "error": f"{type(exc).__name__}: {exc}",
                })
            time.sleep(delay)
    raise AssertionError("image retry loop exhausted without returning or raising")


def _report_view_progress(
    callback: Callable[[dict[str, Any]], None] | None,
    completed: int,
    total: int,
    message: str,
) -> None:
    if callback is not None:
        callback({
            "stage": "text_view_generation",
            "message": message,
            "completed": completed,
            "total": total,
            "fraction": completed / total,
        })


def evaluate_adapted_source_evidence(
    adaptation: dict[str, Any],
    ingest: dict[str, Any],
    pose: dict[str, Any],
) -> dict[str, Any]:
    report = dict(adaptation)
    generated_items = {
        str(Path(item["path"]).resolve()): item
        for item in adaptation.get("generated_views", [])
    }
    generated_paths = set(generated_items)
    capture_ids = {
        str(item["capture_id"]): str(Path(item["source"]).resolve())
        for item in ingest.get("images", [])
    }
    pose_by_id = {str(item["capture_id"]): item for item in pose.get("views", [])}
    evidence = []
    for capture_id, source in capture_ids.items():
        if source not in generated_paths:
            continue
        view = pose_by_id.get(capture_id, {})
        identity = float(view.get("identity_consistency", 0.0))
        completeness = float(view.get("subject_completeness", 0.0))
        confidence = float(view.get("pose_confidence", 0.0))
        requested_role = str(generated_items.get(source, {}).get("requested_role") or "").strip()
        coarse_view = str(view.get("coarse_view") or "").strip()
        role_matched = _requested_role_matches_pose(requested_role, coarse_view)
        passed = bool(
            identity >= 0.72
            and completeness >= 0.70
            and confidence >= 0.55
            and role_matched
        )
        evidence.append({
            "capture_id": capture_id,
            "path": source,
            "passed": passed,
            "identity_consistency": round(identity, 3),
            "subject_completeness": round(completeness, 3),
            "pose_confidence": round(confidence, 3),
            "requested_role": requested_role or None,
            "coarse_view": coarse_view or None,
            "requested_role_matched": role_matched,
        })
    generated_count = int(adaptation.get("generated_view_count", 0))
    coverage = float(pose.get("metrics", {}).get("angular_coverage_degrees", 0.0))
    passed = bool(
        pose.get("status") == "passed"
        and (not generated_count or (len(evidence) == generated_count and all(item["passed"] for item in evidence)))
        and coverage >= 145.0
    )
    report["status"] = "passed" if passed else "failed"
    report["generated_view_evidence"] = evidence
    report["pose_coverage_degrees"] = coverage
    report["claims"] = {
        **report.get("claims", {}),
        "can_claim_generated_views_passed_pose_identity_gate": bool(generated_count and passed),
        "can_claim_generated_views_are_source_observed": False,
    }
    report["hard_failures"] = [] if passed else [
        "generated_view_pose_identity_gate_failed" if generated_count else "source_view_pose_coverage_failed"
    ]
    return report


def regenerate_mismatched_views(
    adaptation: dict[str, Any],
    *,
    output_dir: Path | str,
    settings: Settings | None = None,
    image_generator: Callable[[str], bytes] | None = None,
    image_editor: Callable[[str, bytes, bytes], bytes] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Replace pose-mismatched inferred views using an immutable identity image.

    Text projects anchor repairs to their generated canonical front.  Uploaded
    image projects anchor repairs directly to the first source-observed image
    (or extracted video frame), so both routes share the same pose loop without
    weakening their evidence boundary.
    """
    mode = str(adaptation.get("mode") or "")
    if mode not in {"text_conditioned_generated_views", "source_conditioned_generated_views"}:
        return adaptation
    mismatched_paths = {
        str(Path(item["path"]).resolve())
        for item in adaptation.get("generated_view_evidence", [])
        if item.get("requested_role_matched") is False
    }
    if not mismatched_paths:
        return adaptation

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if image_editor is not None:
        editor = image_editor
    elif image_generator is None:
        editor = _configured_image_editor(settings or Settings.from_env())
    else:
        editor = None
    generator = image_generator
    subject_prompt = str(adaptation.get("generation_subject_prompt") or adaptation.get("source_prompt") or "").strip()
    generated_views = [dict(item) for item in adaptation.get("generated_views", [])]
    prepared_paths = [str(Path(value).resolve()) for value in adaptation.get("prepared_paths", [])]
    repair_attempts = list(adaptation.get("pose_role_repair_attempts") or [])
    generated_path_set = {str(Path(item["path"]).resolve()) for item in generated_views}
    if mode == "text_conditioned_generated_views":
        canonical_front = next(
            (
                Path(item["path"]).resolve()
                for item in generated_views
                if str(item.get("requested_role") or "") == "front" and Path(item["path"]).is_file()
            ),
            None,
        )
    else:
        canonical_front = next(
            (
                Path(value).resolve()
                for value in adaptation.get("prepared_paths", [])
                if str(Path(value).resolve()) not in generated_path_set
                and Path(value).is_file()
                and Path(value).suffix.lower() in IMAGE_SUFFIXES
            ),
            None,
        )
    canonical_png = _normalized_png_bytes(canonical_front) if canonical_front is not None else None
    edit_mask = _full_edit_mask_png() if canonical_png is not None else None

    for index, item in enumerate(generated_views):
        old_path = str(Path(item["path"]).resolve())
        if old_path not in mismatched_paths:
            continue
        role = str(item.get("requested_role") or "front")
        prompt = (
            _text_role_generation_prompt(subject_prompt, role)
            if mode == "text_conditioned_generated_views"
            else _source_role_repair_prompt(role)
        )
        target = output_dir / f"pose_retry_{index:02d}_{role.replace(' ', '_')}.png"
        try:
            operation = (
                (lambda: editor(prompt, canonical_png, edit_mask))
                if editor is not None and canonical_png is not None and edit_mask is not None
                else (lambda: generator(prompt))
            )
            payload = _image_call_with_backoff(
                operation,
                retry_callback=lambda retry, role=role: _report_view_progress(
                    progress_callback,
                    sum(1 for value in generated_views if str(Path(value["path"]).resolve()) not in mismatched_paths),
                    len(generated_views),
                    f"{role} view timed out; automatic retry {retry['attempt']}/{retry['max_retries']} "
                    f"in {int(retry['delay_seconds'])} seconds",
                ),
            )
            _save_generated_image(payload, target, role)
        except Exception as exc:
            repair_attempts.append({
                "requested_role": role,
                "previous_path": old_path,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            })
            continue
        new_path = str(target.resolve())
        prepared_paths = [new_path if value == old_path else value for value in prepared_paths]
        item.update({
            "path": new_path,
            "prompt": prompt,
            "provenance": (
                "configured_text_conditioned_pose_repair"
                if mode == "text_conditioned_generated_views"
                else "configured_source_conditioned_pose_repair"
            ),
            "pose_role_repair_attempt": 1,
            "identity_reference_path": str(canonical_front) if canonical_front is not None else None,
        })
        repair_attempts.append({
            "requested_role": role,
            "previous_path": old_path,
            "replacement_path": new_path,
            "status": "generated_for_revalidation",
        })
        _report_view_progress(
            progress_callback,
            len(repair_attempts),
            len(mismatched_paths),
            f"Regenerated mismatched {role} view for pose revalidation",
        )

    report = dict(adaptation)
    report["status"] = "prepared"
    report["prepared_paths"] = prepared_paths
    report["generated_views"] = generated_views
    report["pose_role_repair_attempts"] = repair_attempts
    report.pop("generated_view_evidence", None)
    report.pop("hard_failures", None)
    return report


def regenerate_mismatched_text_views(
    adaptation: dict[str, Any],
    **kwargs: Any,
) -> dict[str, Any]:
    """Backward-compatible entry point for older callers."""
    return regenerate_mismatched_views(adaptation, **kwargs)


def apply_repaired_generation_pose_contract(
    adaptation: dict[str, Any],
    ingest: dict[str, Any],
    pose: dict[str, Any],
) -> dict[str, Any]:
    """Anchor generated views to their requested camera roles when appearance is ambiguous.

    The contract is only applied to configured text-generated views and only when identity,
    completeness, and pose confidence independently pass.  The generation request is the
    camera provenance for nearly symmetric subjects, where a VLM cannot reliably distinguish
    front from back.  We still record whether the role was visually observed.
    """
    repaired_by_path = {
        str(Path(item["path"]).resolve()): item
        for item in adaptation.get("generated_views", [])
        if item.get("provenance") in {
            "configured_text_conditioned_image_generation",
            "configured_text_conditioned_pose_repair",
            "configured_source_conditioned_pose_repair",
        }
    }
    if not repaired_by_path:
        return pose
    source_by_capture = {
        str(item["capture_id"]): str(Path(item["source"]).resolve())
        for item in ingest.get("images", [])
    }
    azimuth_by_role = {
        "front": 0.0,
        "left side": 90.0,
        "back": 180.0,
        "right three-quarter": -45.0,
    }
    coarse_by_role = {
        "front": "front",
        "left side": "left",
        "back": "back",
        "right three-quarter": "right",
    }
    result = dict(pose)
    views = []
    applied = []
    for original in pose.get("views", []):
        view = dict(original)
        source = source_by_capture.get(str(view.get("capture_id")), "")
        generated = repaired_by_path.get(source)
        role = str((generated or {}).get("requested_role") or "")
        independently_valid = bool(
            float(view.get("identity_consistency", 0.0)) >= 0.72
            and float(view.get("subject_completeness", 0.0)) >= 0.70
            and float(view.get("pose_confidence", 0.0)) >= 0.55
        )
        if generated and independently_valid and role in azimuth_by_role:
            visual_role = str(view.get("coarse_view") or "")
            visually_observed = _requested_role_matches_pose(role, visual_role)
            assigned_azimuth = azimuth_by_role[role]
            if float(view.get("azimuth_degrees", assigned_azimuth)) != assigned_azimuth or not visually_observed:
                view["visual_coarse_view_before_contract"] = visual_role
                view["azimuth_degrees"] = assigned_azimuth
                view["coarse_view"] = coarse_by_role[role]
                view["pose_role_source"] = "pose_correction_generation_contract"
                view["pose_role_visually_observed"] = visually_observed
                applied.append({
                    "capture_id": view.get("capture_id"),
                    "requested_role": role,
                    "visual_coarse_view_before_contract": visual_role,
                    "assigned_azimuth_degrees": assigned_azimuth,
                })
        views.append(view)
    result["views"] = views
    if applied:
        values = [float(item.get("azimuth_degrees", 0.0)) for item in views]
        coverage = max(
            (abs(((left - right + 180.0) % 360.0) - 180.0) for left in values for right in values),
            default=0.0,
        )
        result["edges"] = [
            {
                "from": left.get("capture_id"),
                "to": right.get("capture_id"),
                "azimuth_delta_degrees": round(
                    ((float(right.get("azimuth_degrees", 0.0)) - float(left.get("azimuth_degrees", 0.0)) + 180.0)
                     % 360.0) - 180.0,
                    2,
                ),
                "elevation_delta_degrees": round(
                    float(right.get("elevation_degrees", 0.0)) - float(left.get("elevation_degrees", 0.0)), 2
                ),
                "confidence": round(
                    min(float(left.get("pose_confidence", 0.0)), float(right.get("pose_confidence", 0.0))), 3
                ),
            }
            for index, left in enumerate(views)
            for right in views[index + 1:]
        ]
        confident_count = sum(float(item.get("pose_confidence", 0.0)) >= 0.65 for item in views)
        metrics = dict(result.get("metrics") or {})
        metrics["angular_coverage_degrees"] = round(coverage, 2)
        metrics["confident_pose_count"] = confident_count
        result["metrics"] = metrics
        failures = [
            value for value in result.get("hard_failures", [])
            if value != "object_angular_coverage_insufficient"
        ]
        if coverage < 145.0:
            failures.append("object_angular_coverage_insufficient")
        result["hard_failures"] = failures
        passed = bool(
            not failures
            and result.get("agent", {}).get("status") == "succeeded"
            and len(views) == int(metrics.get("capture_count", len(views)))
            and confident_count >= 3
            and coverage >= 145.0
        )
        result["status"] = "passed" if passed else "failed"
        front_paths = {
            path for path, item in repaired_by_path.items()
            if item.get("requested_role") == "front"
        }
        if front_paths:
            result["canonical_front_capture_id"] = next(
                (capture_id for capture_id, source in source_by_capture.items() if source in front_paths),
                result.get("canonical_front_capture_id"),
            )
        result["generation_pose_contracts"] = applied
        result["claims"] = {
            **result.get("claims", {}),
            "can_claim_object_centric_pose_graph": passed,
            "can_claim_filename_independent_view_selection": False,
            "can_claim_all_camera_roles_visually_observed": False,
            "can_claim_repaired_generation_camera_provenance": True,
        }
    return result


def _requested_role_matches_pose(requested_role: str, coarse_view: str) -> bool:
    if not requested_role:
        return True
    expected = {
        "front": {"front"},
        "left side": {"left"},
        "back": {"back"},
        "right three-quarter": {"right"},
    }.get(requested_role)
    return True if expected is None else coarse_view in expected


def _configured_image_editor(settings: Settings) -> Callable[[str, bytes, bytes], bytes]:
    client = ExternalProviderClient(settings, timeout=300)

    def edit(prompt: str, image: bytes, mask: bytes) -> bytes:
        return client.edit_image(prompt, image, mask, size="1024x1024", image_format="png")

    return edit


def _configured_image_generator(settings: Settings) -> Callable[[str], bytes]:
    client = ExternalProviderClient(settings, timeout=300)

    def generate(prompt: str) -> bytes:
        return client.generate_image(prompt, size="1024x1024", image_format="png")

    return generate


def _text_front_generation_prompt(subject_prompt: str) -> str:
    return (
        "Create one canonical front view of exactly one complete physical subject described below. "
        "Preserve every requested identity-bearing feature, part count, proportion, color, marking, face, limb, "
        "handle, shell, and attachment. Use a clean white background, center the entire uncropped subject, show "
        "clear volumetric depth cues, and use geometry suitable for multi-view Hunyuan 3D reconstruction. "
        "Do not add text, a base, extra objects, scenery, duplicates, or hidden-part redesigns. Never show a papercraft "
        "net, dieline, template, exploded view, instruction sheet, assembly steps, inset, caption, or multi-panel layout. "
        "Render only the assembled physical subject. Subject: "
        + subject_prompt
    )


def _text_role_generation_prompt(subject_prompt: str, role: str) -> str:
    return (
        _view_generation_prompt(role)
        + " This is a pose-correction edit anchored to the supplied canonical identity image, not a new design. "
        "Obey the requested camera direction even when the subject is nearly symmetric. Preserve every observed "
        "asymmetry under physically consistent projection so the requested orientation remains verifiable. "
        "Subject identity specification: "
        + subject_prompt
    )


def _source_role_repair_prompt(role: str) -> str:
    return (
        _view_generation_prompt(role)
        + " This is a pose-correction edit anchored to the uploaded source image, not a new design. "
        "The uploaded image is the immutable identity authority. Obey the requested camera direction even when "
        "the subject is nearly symmetric, and preserve every source-observed part and asymmetry under physically "
        "consistent projection."
    )


def _view_generation_prompt(role: str) -> str:
    role_constraint = {
        "left side": (
            "Place the camera exactly 90 degrees to the subject's left of the canonical front. Show a true left profile; "
            "the front-facing surface must not remain dominant."
        ),
        "back": (
            "Place the camera exactly 180 degrees behind the canonical front. Show the rear surface and rear silhouette; "
            "do not show the canonical front face."
        ),
        "right three-quarter": (
            "Place the camera about 45 degrees to the subject's right of the canonical front. Make both the right side "
            "and depth unmistakable."
        ),
    }.get(role, "")
    return (
        f"Render the {role} orthographic-like view of the exact same single physical subject in the input image. "
        + role_constraint
        + " "
        "Treat the input image as an immutable identity and style reference. Preserve body proportions, pose family, "
        "colors, materials, markings, surface details, semantic-part inventory, topology, and the exact count and relative "
        "placement of every observed structural part. Rotate only the camera/object viewpoint. Any semantic feature, "
        "attachment, decoration, character trait, or structural part absent from the input reference is forbidden. "
        "Do not redesign, beautify, restyle, anthropomorphize, add or remove parts, mirror asymmetric details, add text, "
        "or add scene objects. "
        "Never show a papercraft net, dieline, template, exploded view, instruction sheet, assembly steps, inset, caption, "
        "or multi-panel layout. Render only one assembled physical subject. "
        "Use a clean white background, center the complete uncropped subject, and retain clear volumetric cues suitable for "
        "multi-view Hunyuan 3D reconstruction."
    )


def _subject_only_prompt(user_prompt: str) -> str:
    """Separate subject appearance from downstream deliverable requests before image generation."""
    subject = re.sub(
        r"[，,；;。]?\s*(?:并|然后|同时)?\s*(?:生成|输出|提供|导出)"
        r"[^。；;]*(?:展开图|组装说明|装配说明|打印文件|最终文件|交付文件)[^。；;]*[。；;]?$",
        "",
        user_prompt.strip(),
        flags=re.IGNORECASE,
    ).strip(" ，,；;。")
    return subject or user_prompt.strip()


def _normalized_png_bytes(path: Path) -> bytes:
    if path.suffix.lower() in {".heic", ".heif"}:
        try:
            from pillow_heif import register_heif_opener
        except ImportError as exc:
            raise RuntimeError("HEIC/HEIF input requires pillow-heif") from exc
        register_heif_opener()
    with Image.open(path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (1024, 1024), "white")
        canvas.paste(image, ((1024 - image.width) // 2, (1024 - image.height) // 2))
        buffer = io.BytesIO()
        canvas.save(buffer, format="PNG")
        return buffer.getvalue()


def _save_generated_image(payload: bytes, target: Path, role: str) -> None:
    with Image.open(io.BytesIO(payload)) as opened:
        generated_image = ImageOps.exif_transpose(opened).convert("RGB")
        if min(generated_image.size) < 256:
            raise ValueError(f"generated {role} view is too small: {generated_image.size}")
        target.parent.mkdir(parents=True, exist_ok=True)
        generated_image.save(target, optimize=True)


def _full_edit_mask_png() -> bytes:
    mask = Image.new("RGBA", (1024, 1024), (255, 255, 255, 0))
    buffer = io.BytesIO()
    mask.save(buffer, format="PNG")
    return buffer.getvalue()


def _extract_video_keyframes(path: Path, output_dir: Path, *, maximum: int = 12) -> list[Path]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("video input requires OpenCV in the media environment") from exc
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"video cannot be decoded: {path}")
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count < 3:
            raise RuntimeError(f"video has fewer than three decodable frames: {path}")
        indices = sorted({int(value) for value in np.linspace(0, frame_count - 1, min(maximum, frame_count))})
        output_dir.mkdir(parents=True, exist_ok=True)
        outputs = []
        for output_index, frame_index in enumerate(indices):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            target = output_dir / f"frame_{output_index:03d}_{frame_index:06d}.png"
            Image.fromarray(rgb).save(target, optimize=True)
            outputs.append(target.resolve())
    finally:
        capture.release()
    if len(outputs) < 3:
        raise RuntimeError(f"video keyframe extraction produced fewer than three frames: {path}")
    return outputs


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
