from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[2]
SUPPORTED_SUFFIXES = {".heic", ".heif", ".jpg", ".jpeg", ".png", ".webp"}


def ingest_multiview_capture(
    source_paths: Iterable[Path | str],
    *,
    output_dir: Path | str,
    max_edge: int = 1536,
    report_path: Path | str | None = None,
) -> dict[str, Any]:
    """Decode user captures into deterministic, orientation-corrected RGB PNGs."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [Path(value).expanduser() for value in source_paths]
    if len(paths) < 3:
        raise ValueError("multiview capture requires at least three images")
    _register_heif_if_needed(paths)

    images: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    seen_hashes: set[str] = set()
    for index, source in enumerate(paths):
        if not source.is_file():
            failures.append({"source": str(source), "error": "source_missing"})
            continue
        if source.suffix.lower() not in SUPPORTED_SUFFIXES:
            failures.append({"source": str(source), "error": "unsupported_image_format"})
            continue
        try:
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            if digest in seen_hashes:
                failures.append({"source": str(source), "error": "duplicate_capture"})
                continue
            seen_hashes.add(digest)
            with Image.open(source) as opened:
                exif = opened.getexif()
                oriented = ImageOps.exif_transpose(opened).convert("RGB")
                original_size = oriented.size
                oriented.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
                capture_id = f"capture_{index:03d}_{digest[:10]}"
                output = output_dir / f"{capture_id}.png"
                oriented.save(output, optimize=True)
                metrics = measure_capture_quality(oriented)
                images.append({
                    "capture_id": capture_id,
                    "source": str(source.resolve()),
                    "source_name": source.name,
                    "source_sha256": digest,
                    "normalized_path": _display_path(output),
                    "original_size": list(original_size),
                    "normalized_size": list(oriented.size),
                    "exif": {
                        "orientation": exif.get(274),
                        "focal_length": str(exif.get(37386, "")),
                        "capture_time": str(exif.get(36867, "")),
                    },
                    "quality": metrics,
                })
        except Exception as exc:
            failures.append({"source": str(source), "error": f"{type(exc).__name__}: {exc}"})

    usable = len(images) >= 3
    report = {
        "schema_version": "v1.9",
        "stage": "multiview_capture_ingest",
        "status": "passed" if usable else "failed",
        "algorithm": "exif_oriented_heif_rgb_capture_ingest_v1",
        "images": images,
        "failures": failures,
        "metrics": {
            "requested_image_count": len(paths),
            "usable_image_count": len(images),
            "duplicate_or_failed_count": len(failures),
        },
        "claims": {
            "can_claim_real_user_capture_decode": usable,
            "can_claim_manual_view_labels": False,
        },
        "claim_boundary": (
            "This stage decodes and measures images only. Filenames, input order, and EXIF do not define object-centric views."
        ),
    }
    if report_path:
        _write_json(Path(report_path), report)
    return report


def measure_capture_quality(image: Image.Image) -> dict[str, float]:
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    gray = rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
    gx = np.diff(gray, axis=1)
    gy = np.diff(gray, axis=0)
    sharpness_raw = float(np.var(gx) + np.var(gy))
    sharpness = float(np.clip(sharpness_raw / 0.018, 0.0, 1.0))
    luminance = float(np.mean(gray))
    clipped = float(np.mean((gray <= 0.02) | (gray >= 0.98)))
    exposure = float(np.clip(1.0 - abs(luminance - 0.52) / 0.52 - clipped * 0.7, 0.0, 1.0))
    return {
        "sharpness_score": round(sharpness, 4),
        "exposure_score": round(exposure, 4),
        "mean_luminance": round(luminance, 4),
        "clipped_pixel_ratio": round(clipped, 4),
    }


def _register_heif_if_needed(paths: list[Path]) -> None:
    if not any(path.suffix.lower() in {".heic", ".heif"} for path in paths):
        return
    try:
        from pillow_heif import register_heif_opener
    except ImportError as exc:
        raise RuntimeError(
            "HEIC/HEIF input requires pillow-heif. Install the capture optional dependency."
        ) from exc
    register_heif_opener()


def _display_path(path: Path | str) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
