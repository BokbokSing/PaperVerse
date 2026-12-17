#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
while str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.multiview_capture_ingest import ingest_multiview_capture
from src.lowpoly_paper.capture_source_adapter import (
    adapt_capture_sources,
    evaluate_adapted_source_evidence,
    generate_text_capture_sources,
    apply_repaired_generation_pose_contract,
    regenerate_mismatched_views,
)
from src.lowpoly_paper.subject_mask_fusion import run_subject_mask_fusion
from src.lowpoly_paper.subject_completeness_graph import build_subject_completeness_graph
from src.lowpoly_paper.view_pose_graph import build_view_pose_graph
from src.lowpoly_paper.view_subset_optimizer import optimize_hunyuan_view_subset
from src.lowpoly_paper.hunyuan_input_quality_gate import evaluate_hunyuan_input_quality
from src.lowpoly_paper.cross_view_subject_completion import build_cross_view_completion_controls
from src.lowpoly_paper.cross_view_mask_consistency import evaluate_cross_view_mask_consistency
from src.lowpoly_paper.generative_subject_completion import generate_subject_completion_candidates
from src.lowpoly_paper.config import Settings


DEFAULT_ASSET_ROOT = ROOT / "assets" / "hunyuan_mv_inputs"
DEFAULT_ARTIFACT_ROOT = ROOT / "artifacts" / "hunyuan3d_2mv"
DEFAULT_MANIFEST = DEFAULT_ASSET_ROOT / "hunyuan_mv_input_manifest.json"


class ProgressReporter:
    def __init__(self) -> None:
        value = os.environ.get("LOWPOLY_PROGRESS_PATH", "").strip()
        self.path = Path(value) if value else None

    def report(self, progress: float, stage: str, message: str, **details: Any) -> None:
        if self.path is None:
            return
        payload = {
            "progress": round(min(0.99, max(0.01, progress)), 4),
            "stage": stage,
            "message": message,
            **details,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temporary.replace(self.path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare audited Hunyuan front/left/back inputs from text, images, or video."
    )
    parser.add_argument("--object-id", required=True)
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--input",
        action="extend",
        nargs="+",
        type=Path,
        dest="inputs",
        help="One or more capture paths; the option may be repeated.",
    )
    source_group.add_argument(
        "--prompt",
        help="Text description used to generate an explicitly inferred four-view candidate set.",
    )
    parser.add_argument("--preferred-device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--asset-root", type=Path, default=DEFAULT_ASSET_ROOT)
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args(argv)
    progress = ProgressReporter()

    if not _valid_object_id(args.object_id):
        parser.error("object-id must contain only letters, digits, hyphen, underscore, or dot")
    asset_dir = args.asset_root / args.object_id
    report_dir = args.artifact_root / args.object_id / "reports" / "capture"
    normalized_dir = asset_dir / "normalized"
    fusion_dir = asset_dir / "automatic_subject_fusion"
    report_dir.mkdir(parents=True, exist_ok=True)

    gate_path = report_dir / "capture_preparation_quality_gate.json"
    adaptation_report_path = report_dir / "capture_source_adapter.json"
    try:
        progress.report(0.03, "capture_source_adaptation", "Adapting source inputs")
        settings = Settings.from_env()
        if args.prompt:
            def text_view_progress(event: dict[str, Any]) -> None:
                progress.report(
                    0.03 + 0.08 * float(event.get("fraction") or 0.0),
                    str(event.get("stage") or "text_view_generation"),
                    str(event.get("message") or "Generating text-conditioned views"),
                    completed=event.get("completed"),
                    total=event.get("total"),
                )

            adaptation = generate_text_capture_sources(
                args.prompt,
                output_dir=asset_dir / "source_adaptation",
                settings=settings,
                progress_callback=text_view_progress,
            )
        else:
            adaptation = adapt_capture_sources(
                args.inputs or [],
                output_dir=asset_dir / "source_adaptation",
                settings=settings,
            )
        _write_json(adaptation_report_path, adaptation)
        prepared_paths = [Path(value) for value in adaptation.get("prepared_paths") or []]
        if not prepared_paths:
            raise RuntimeError("CaptureSourceAdapter produced no usable source files")

        progress.report(0.12, "capture_ingest", f"Normalizing {len(prepared_paths)} source view(s)")
        ingest = ingest_multiview_capture(
            prepared_paths,
            output_dir=normalized_dir,
            report_path=report_dir / "capture_ingest_report.json",
        )

        progress.report(0.22, "view_pose_graph", "Estimating view poses and semantic anchors")
        pose = build_view_pose_graph(ingest, output_dir=report_dir)
        adaptation = evaluate_adapted_source_evidence(adaptation, ingest, pose)
        mismatched_roles = [
            item
            for item in adaptation.get("generated_view_evidence", [])
            if item.get("requested_role_matched") is False
        ]
        if mismatched_roles:
            progress.report(
                0.25,
                "view_pose_repair",
                f"Regenerating {len(mismatched_roles)} view(s) that missed their requested camera role",
            )

            def pose_repair_progress(event: dict[str, Any]) -> None:
                progress.report(
                    0.25 + 0.04 * float(event.get("fraction") or 0.0),
                    "view_pose_repair",
                    str(event.get("message") or "Regenerating mismatched view"),
                    completed=event.get("completed"),
                    total=event.get("total"),
                )

            adaptation = regenerate_mismatched_views(
                adaptation,
                output_dir=asset_dir / "source_adaptation",
                settings=settings,
                progress_callback=pose_repair_progress,
            )
            _write_json(adaptation_report_path, adaptation)
            prepared_paths = [Path(value) for value in adaptation.get("prepared_paths") or []]
            progress.report(0.30, "capture_ingest", "Re-normalizing pose-corrected source views")
            ingest = ingest_multiview_capture(
                prepared_paths,
                output_dir=normalized_dir,
                report_path=report_dir / "capture_ingest_report.json",
            )
            progress.report(0.32, "view_pose_graph", "Revalidating corrected camera roles")
            pose = build_view_pose_graph(ingest, output_dir=report_dir)
            pose = apply_repaired_generation_pose_contract(adaptation, ingest, pose)
            _write_json(report_dir / "view_pose_graph.json", pose)
            adaptation = evaluate_adapted_source_evidence(adaptation, ingest, pose)
        _write_json(adaptation_report_path, adaptation)

        progress.report(0.34, "subject_mask_fusion", "Loading SAM2 for foreground masks")

        def mask_progress(event: dict[str, Any]) -> None:
            fraction = float(event.get("fraction") or 0.0)
            base, span = (0.36, 0.13) if event.get("stage") == "subject_mask_prediction" else (0.49, 0.10)
            progress.report(
                base + span * fraction,
                str(event.get("stage") or "subject_mask_fusion"),
                str(event.get("message") or "Processing subject masks"),
                completed=event.get("completed"),
                total=event.get("total"),
            )

        masks = run_subject_mask_fusion(
            pose,
            output_dir=fusion_dir,
            preferred_device=args.preferred_device,
            progress_callback=mask_progress,
        )
        mask_report_path = report_dir / "subject_mask_fusion_report.json"
        _write_json(mask_report_path, masks)

        completeness_report_path = report_dir / "subject_completeness_graph.json"
        progress.report(0.62, "subject_completeness", "Evaluating cross-view subject completeness")
        completeness = build_subject_completeness_graph(
            pose,
            masks,
            report_path=completeness_report_path,
        )
        cross_view_report_path = report_dir / "cross_view_subject_completion.json"
        build_cross_view_completion_controls(
            pose,
            completeness,
            output_dir=asset_dir / "cross_view_completion",
            report_path=cross_view_report_path,
        )
        generative_report_path = report_dir / "generative_subject_completion.json"
        if int(completeness["metrics"]["clean_complete_view_count"]) < 3:
            generate_subject_completion_candidates(
                settings,
                pose,
                completeness,
                output_dir=asset_dir / "generative_completion",
                report_path=generative_report_path,
            )
        else:
            _write_json(generative_report_path, {
                "schema_version": "v1.11",
                "stage": "generative_subject_completion",
                "status": "not_required",
                "reason": "at_least_three_clean_complete_real_views_available",
                "claims": {"can_claim_generated_pixels_are_source_evidence": False},
            })

        progress.report(0.76, "view_subset", "Selecting the best front/left/back views")
        subset = optimize_hunyuan_view_subset(
            pose,
            masks,
            completeness_graph=completeness,
            report_path=report_dir / "view_subset_optimizer.json",
        )
        if not _has_usable_selected_triplet(subset):
            raise RuntimeError("ViewSubsetOptimizer produced no usable front/left/back triplet")

        cross_view_mask_report_path = report_dir / "cross_view_mask_consistency.json"
        progress.report(0.84, "cross_view_mask_consistency", "Checking masks across selected views")
        cross_view_masks = evaluate_cross_view_mask_consistency(
            pose,
            subset,
            masks,
            output_dir=asset_dir / "cross_view_mask_consistency",
            report_path=cross_view_mask_report_path,
        )

        progress.report(0.91, "canonical_views", "Writing canonical Hunyuan inputs")
        selected_paths = _write_canonical_inputs(asset_dir, subset, cross_view_masks)
        input_gate_path = report_dir / "hunyuan_input_quality_gate.json"
        progress.report(0.96, "capture_quality_gate", "Evaluating Hunyuan input quality")
        input_gate = evaluate_hunyuan_input_quality(
            selected_paths,
            subset,
            masks,
            completeness,
            cross_view_masks,
            report_path=input_gate_path,
        )
        capture_manifest = _write_capture_manifest(
            object_id=args.object_id,
            output_path=asset_dir / "capture_manifest.json",
            ingest=ingest,
            pose=pose,
            masks=masks,
            subset=subset,
            cross_view_masks=cross_view_masks,
            input_gate=input_gate,
            selected_paths=selected_paths,
            pose_report_path=report_dir / "view_pose_graph.json",
            mask_report_path=mask_report_path,
            subset_report_path=report_dir / "view_subset_optimizer.json",
            completeness_report_path=completeness_report_path,
            cross_view_report_path=cross_view_report_path,
            generative_report_path=generative_report_path,
            cross_view_mask_report_path=cross_view_mask_report_path,
            input_gate_path=input_gate_path,
            adaptation=adaptation,
            adaptation_report_path=adaptation_report_path,
        )
        _upsert_hunyuan_manifest(args.manifest, capture_manifest)
        gate = _quality_gate(
            args.object_id,
            adaptation,
            ingest,
            pose,
            masks,
            completeness,
            subset,
            cross_view_masks,
            input_gate,
            selected_paths,
        )
        _write_json(gate_path, gate)
        print(json.dumps(gate, ensure_ascii=False, indent=2))
        return 0 if gate.get("status") == "passed" else 2
    except Exception as exc:
        gate = {
            "schema_version": "v1.9",
            "stage": "capture_preparation_quality_gate",
            "object_id": args.object_id,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "claims": {
                "can_claim_unlabeled_capture_to_hunyuan_inputs": False,
                "can_claim_manual_view_mapping": False,
            },
        }
        _write_json(gate_path, gate)
        print(json.dumps(gate, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2


def _write_canonical_inputs(
    asset_dir: Path,
    subset: dict[str, Any],
    cross_view_masks: dict[str, Any],
) -> dict[str, str]:
    paths = {}
    for role in ("front", "left", "back"):
        refined = cross_view_masks.get("refined_views", {}).get(role, {})
        source = _resolve_path(refined.get("rgba_path") or subset["selected_views"][role]["rgba_path"])
        target = asset_dir / f"{role}.png"
        _canonicalize_rgba_input(source, target)
        paths[role] = _display_path(target)
    return paths


def _canonicalize_rgba_input(source: Path, target: Path, canvas_size: int = 768) -> None:
    image = Image.open(source).convert("RGBA")
    alpha = image.getchannel("A")
    clean_rgb = Image.composite(image.convert("RGB"), Image.new("RGB", image.size, "white"), alpha)
    image = clean_rgb.convert("RGBA")
    image.putalpha(alpha)
    bbox = alpha.getbbox()
    if bbox is None:
        raise ValueError(f"selected subject alpha is empty: {source}")
    cropped = image.crop(bbox)
    max_content = round(canvas_size * 0.76)
    scale = max_content / max(cropped.width, cropped.height)
    cropped = cropped.resize(
        (max(1, round(cropped.width * scale)), max(1, round(cropped.height * scale))),
        Image.Resampling.LANCZOS,
    )
    canvas = Image.new("RGBA", (canvas_size, canvas_size), (255, 255, 255, 0))
    offset = ((canvas_size - cropped.width) // 2, (canvas_size - cropped.height) // 2)
    canvas.alpha_composite(cropped, offset)
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target, optimize=True)


def _write_capture_manifest(
    *,
    object_id: str,
    output_path: Path,
    ingest: dict[str, Any],
    pose: dict[str, Any],
    masks: dict[str, Any],
    subset: dict[str, Any],
    cross_view_masks: dict[str, Any],
    input_gate: dict[str, Any],
    selected_paths: dict[str, str],
    pose_report_path: Path,
    mask_report_path: Path,
    subset_report_path: Path,
    completeness_report_path: Path,
    cross_view_report_path: Path,
    generative_report_path: Path,
    cross_view_mask_report_path: Path,
    input_gate_path: Path,
    adaptation: dict[str, Any],
    adaptation_report_path: Path,
) -> dict[str, Any]:
    payload = {
        "schema_version": "v1.9",
        "object_id": object_id,
        "views": selected_paths,
        "selected_views": subset["selected_views"],
        "auxiliary_views": subset["held_out_views"],
        "claim_level": "development" if all(
            report.get("status") == "passed" for report in (subset, cross_view_masks, input_gate)
        ) else "diagnostic",
        "diagnostic_only": not all(
            report.get("status") == "passed" for report in (subset, cross_view_masks, input_gate)
        ),
        "capture_evidence": {
            "capture_source_adapter": _display_path(adaptation_report_path),
            "source_adaptation_mode": adaptation["mode"],
            "source_observed_input_count": (
                int(adaptation["real_image_count"]) + int(adaptation["extracted_real_frame_count"])
            ),
            "generated_candidate_view_count": int(adaptation["generated_view_count"]),
            "generated_views_are_source_observed": False,
            "input_count": ingest["metrics"]["usable_image_count"],
            "view_pose_graph": _display_path(pose_report_path),
            "subject_mask_fusion": _display_path(mask_report_path),
            "subject_completeness_graph": _display_path(completeness_report_path),
            "cross_view_subject_completion": _display_path(cross_view_report_path),
            "generative_subject_completion": _display_path(generative_report_path),
            "view_subset_optimizer": _display_path(subset_report_path),
            "cross_view_mask_consistency": _display_path(cross_view_mask_report_path),
            "hunyuan_input_quality_gate": _display_path(input_gate_path),
            "pose_coverage_degrees": pose["metrics"]["angular_coverage_degrees"],
            "mask_mean_fusion_score": masks["metrics"]["mean_fusion_score"],
            "subset_score": subset["selected"]["score"],
            "quality_gate_statuses": {
                "view_subset_optimizer": subset.get("status", "failed"),
                "cross_view_mask_consistency": cross_view_masks.get("status", "failed"),
                "hunyuan_input_quality_gate": input_gate.get("status", "failed"),
            },
            "manual_view_mapping": False,
            "manual_bbox": False,
        },
    }
    _write_json(output_path, payload)
    return payload


def _upsert_hunyuan_manifest(path: Path, capture_manifest: dict[str, Any]) -> None:
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = {"schema_version": 1, "generator": "prepare_hunyuan_multiview_capture", "objects": []}
    objects = list(payload.get("objects", []))
    entry = {
        "object_id": capture_manifest["object_id"],
        "views": capture_manifest["views"],
        "auxiliary_views": capture_manifest["auxiliary_views"],
        "capture_evidence": capture_manifest["capture_evidence"],
        "claim_level": capture_manifest.get("claim_level", "diagnostic"),
        "diagnostic_only": bool(capture_manifest.get("diagnostic_only", True)),
        "notes": [
            "Automatically selected from unlabeled captures; failed quality gates remain diagnostic evidence and do not become product claims."
        ],
    }
    objects = [item for item in objects if item.get("object_id") != entry["object_id"]]
    objects.append(entry)
    payload["objects"] = objects
    _write_json(path, payload)


def _quality_gate(
    object_id: str,
    adaptation: dict[str, Any],
    ingest: dict[str, Any],
    pose: dict[str, Any],
    masks: dict[str, Any],
    completeness: dict[str, Any],
    subset: dict[str, Any],
    cross_view_masks: dict[str, Any],
    input_gate: dict[str, Any],
    selected_paths: dict[str, str],
) -> dict[str, Any]:
    adaptation_gate = _selected_adaptation_gate(adaptation, subset)
    reports = (adaptation_gate, ingest, pose, masks, subset, cross_view_masks, input_gate)
    passed = all(
        report.get("status") == "passed"
        for report in reports
    )
    return {
        "schema_version": "v1.9",
        "stage": "capture_preparation_quality_gate",
        "object_id": object_id,
        "status": "passed" if passed else "failed",
        "execution_disposition": "stop" if not passed else "continue",
        "failed_gate_stages": [
            str(report.get("stage") or "unknown")
            for report in reports
            if report.get("status") != "passed"
        ],
        "quality_warnings": list(adaptation_gate.get("quality_warnings") or []),
        "selected_views": selected_paths,
        "held_out_view_count": len(subset.get("held_out_views", [])),
        "metrics": {
            "source_observed_input_count": (
                int(adaptation["real_image_count"]) + int(adaptation["extracted_real_frame_count"])
            ),
            "generated_candidate_view_count": int(adaptation["generated_view_count"]),
            "capture_count": ingest["metrics"]["usable_image_count"],
            "angular_coverage_degrees": pose["metrics"]["angular_coverage_degrees"],
            "mean_mask_fusion_score": masks["metrics"]["mean_fusion_score"],
            "clean_complete_view_count": completeness["metrics"]["clean_complete_view_count"],
            "view_subset_score": subset["selected"]["score"],
            "cross_view_mask_passing_view_count": cross_view_masks["metrics"]["passing_view_count"],
            "hunyuan_input_passing_view_count": input_gate["metrics"]["passing_view_count"],
        },
        "claims": {
            "can_claim_unlabeled_capture_to_hunyuan_inputs": passed,
            "can_claim_three_clean_hunyuan_inputs": bool(
                input_gate.get("claims", {}).get("can_claim_three_clean_hunyuan_inputs", False)
            ),
            "can_claim_cross_view_mask_consistency": bool(
                cross_view_masks.get("claims", {}).get("can_claim_cross_view_mask_consistency", False)
            ),
            "can_claim_manual_view_mapping": False,
            "can_claim_manual_bbox": False,
            "can_claim_generated_views_are_source_observed": False,
            "can_claim_generated_views_passed_pose_identity_gate": bool(
                adaptation_gate.get("claims", {}).get("can_claim_generated_views_passed_pose_identity_gate", False)
            ),
            "can_claim_metric_camera_calibration": False,
        },
        "claim_boundary": (
            "This gate validates source adaptation, automatic view selection, and subject masks. Generated view "
            "candidates remain inferred and never become source-observed evidence. It does not claim metric camera "
            "poses, successful 3D reconstruction, or manufacturable papercraft."
        ),
    }


def _selected_adaptation_gate(
    adaptation: dict[str, Any],
    subset: dict[str, Any],
) -> dict[str, Any]:
    """Do not let a rejected held-out candidate invalidate a clean selected triplet."""
    if adaptation.get("status") == "passed":
        return adaptation
    failures = {str(value) for value in adaptation.get("hard_failures") or [] if str(value)}
    if failures != {"generated_view_pose_identity_gate_failed"}:
        return adaptation
    selected_ids = {
        str(item.get("capture_id") or "")
        for item in (subset.get("selected_views") or {}).values()
        if isinstance(item, dict) and item.get("capture_id")
    }
    evidence = [item for item in adaptation.get("generated_view_evidence") or [] if isinstance(item, dict)]
    failed_selected = [
        item for item in evidence
        if str(item.get("capture_id") or "") in selected_ids and not bool(item.get("passed"))
    ]
    if failed_selected:
        return adaptation
    held_out_failures = [
        item for item in evidence
        if str(item.get("capture_id") or "") not in selected_ids and not bool(item.get("passed"))
    ]
    result = dict(adaptation)
    result["status"] = "passed"
    result["hard_failures"] = []
    result["quality_warnings"] = [
        f"{len(held_out_failures)} held-out generated view(s) failed pose validation and were excluded"
    ] if held_out_failures else []
    result["claims"] = {
        **dict(adaptation.get("claims") or {}),
        "can_claim_generated_views_passed_pose_identity_gate": True,
        "can_claim_all_generated_candidates_passed_pose_identity_gate": not held_out_failures,
    }
    return result


def _has_usable_selected_triplet(subset: dict[str, Any]) -> bool:
    selected = subset.get("selected_views") or {}
    for role in ("front", "left", "back"):
        view = selected.get(role) or {}
        if not str(view.get("capture_id") or "").strip():
            return False
        rgba_path = str(view.get("rgba_path") or "").strip()
        if not rgba_path or not _resolve_path(rgba_path).is_file():
            return False
    return True


def _valid_object_id(value: str) -> bool:
    return bool(value) and all(character.isalnum() or character in "-_." for character in value)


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


if __name__ == "__main__":
    raise SystemExit(main())
