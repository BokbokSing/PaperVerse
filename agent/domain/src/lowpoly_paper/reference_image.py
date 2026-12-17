from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from .api_client import ExternalProviderClient
from .config import Settings


class ReferenceImageError(RuntimeError):
    pass


def build_controlled_reference_prompt(
    user_prompt: str,
    recipe_name: str = "",
    source_profile: dict[str, Any] | None = None,
) -> str:
    subject = recipe_name or user_prompt or "single object"
    profile_text = ""
    if source_profile:
        profile_text = (
            f" Source preservation profile: aspect ratio {source_profile.get('subject_aspect_ratio')}; "
            f"dominant colors {', '.join(source_profile.get('dominant_colors', []))}; "
            f"visible bbox {source_profile.get('output_subject_bbox')}."
        )
    return (
        "Create or validate a source-locked low-poly reference for image-to-3D papercraft. "
        "The original subject identity is binding: preserve the original silhouette, actual physical body shape, "
        "proportions, pose, main colors, markings, and source-visible distinctive details such as stems, leaves, faces, "
        "labels, appendages, dents, holes, stripes, spots, highlights, shadows, or surface landmarks. Do not invent a different object, do not "
        "turn the subject into an icon, cube, logo, package, toy, different fruit, different animal species, or "
        "different product type. Allowed transformations only: center the same complete single subject, use a clean "
        "white background, remove scene clutter, simplify tiny photographic noise, and express the same shape as "
        "large low-poly planar facets and papercraft-friendly color regions while keeping protected visual features. No text, no hands, no extra objects, "
        "no cropped subject, no dramatic relighting. "
        f"Subject label: {subject}.{profile_text}"
    )


def generate_controlled_reference(
    settings: Settings,
    job_dir: Path,
    prompt: str,
    *,
    retry_attempt: int = 0,
    depth_cue_strength: float = 1.0,
    depth_profile: str = "balanced_volume",
) -> Path:
    reports = job_dir / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    variant = "base" if retry_attempt <= 0 else f"depth_retry_{retry_attempt}"
    output = reports / "controlled_reference_image.png" if retry_attempt <= 0 else reports / f"controlled_reference_{variant}.png"
    profile_path = (
        reports / "controlled_reference_source_profile.json"
        if retry_attempt <= 0
        else reports / f"controlled_reference_{variant}_source_profile.json"
    )
    prompt_path = (
        reports / "controlled_reference_prompt.md"
        if retry_attempt <= 0
        else reports / f"controlled_reference_{variant}_prompt.md"
    )
    strategy_path = (
        reports / "controlled_reference_strategy.json"
        if retry_attempt <= 0
        else reports / f"controlled_reference_{variant}_strategy.json"
    )
    cutout = reports / "source_subject_cutout.png"
    if cutout.exists():
        profile = _normalize_source_cutout(
            settings,
            cutout,
            output,
            profile_path,
            depth_cue_strength=depth_cue_strength,
            depth_profile=depth_profile,
            variant=variant,
        )
        reference_prompt = build_controlled_reference_prompt(prompt, source_profile=profile)
        prompt_path.write_text(reference_prompt, encoding="utf-8")
        _write_strategy(
            strategy_path,
            method="source_preserving_lowpoly_papercraft_normalization",
            ai_generation_used=False,
            retry_attempt=retry_attempt,
            depth_cue_strength=depth_cue_strength,
            depth_profile=depth_profile,
            note=(
                "Image input uses the segmented source subject as the shape-locked controlled reference. "
                "The configured External provider /images/generations endpoint is text-only in this project; "
                "using it here would re-draw the subject and can change the original shape/details. "
                "The local normalizer applies deterministic low-poly papercraft facets while preserving the source silhouette."
            ),
        )
        return output

    reference_prompt = build_controlled_reference_prompt(prompt)
    prompt_path.write_text(reference_prompt, encoding="utf-8")
    image_bytes = ExternalProviderClient(settings).generate_image(reference_prompt)
    output.write_bytes(image_bytes)
    _write_strategy(
        strategy_path,
        method="text_to_image_controlled_reference",
        ai_generation_used=True,
        retry_attempt=retry_attempt,
        depth_cue_strength=depth_cue_strength,
        depth_profile=depth_profile,
        note="No source cutout is available, so the reference is generated from text.",
    )
    return output


def _normalize_source_cutout(
    settings: Settings,
    cutout: Path,
    output: Path,
    report: Path,
    *,
    depth_cue_strength: float,
    depth_profile: str,
    variant: str,
) -> dict[str, Any]:
    python_bin = Path(".venv-sf3d/bin/python")
    if not python_bin.exists():
        raise ReferenceImageError(
            "controlled reference normalization requires .venv-sf3d/bin/python with Pillow; "
            "refusing to copy the source cutout as a fake low-poly reference"
        )
    script = Path(__file__).resolve().parents[2] / "scripts" / "normalize_controlled_reference.py"
    cmd = [
        str(python_bin),
        str(script),
        "--cutout",
        str(cutout),
        "--output",
        str(output),
        "--report",
        str(report),
        "--depth-cue-strength",
        str(depth_cue_strength),
        "--depth-profile",
        depth_profile,
        "--variant",
        variant,
    ]
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=120)
    if proc.returncode != 0:
        raise ReferenceImageError(
            "source-preserving controlled reference normalization failed\n"
            f"command: {' '.join(cmd)}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        )
    return json.loads(report.read_text(encoding="utf-8"))


def _write_strategy(
    path: Path,
    *,
    method: str,
    ai_generation_used: bool,
    retry_attempt: int,
    depth_cue_strength: float,
    depth_profile: str,
    note: str,
) -> None:
    payload = {
        "stage": "controlled_reference",
        "method": method,
        "ai_generation_used": ai_generation_used,
        "retry_attempt": retry_attempt,
        "depth_cue_strength": depth_cue_strength,
        "depth_profile": depth_profile,
        "source_preservation_required": True,
        "shape_preservation_required": True,
        "feature_preservation_required": True,
        "sf3d_readiness_required": True,
        "low_poly_style_required": True,
        "image_to_3d_shape_goal": "preserve actual subject body volume, silhouette, proportions, and distinctive details before 3D generation",
        "drift_policy": "reject reference if silhouette, proportions, physical body shape, main colors, category, or distinctive features differ from source subject",
        "note": note,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
