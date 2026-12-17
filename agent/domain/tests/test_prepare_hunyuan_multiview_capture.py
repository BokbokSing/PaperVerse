from __future__ import annotations

import os
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import prepare_hunyuan_multiview_capture as capture_cli


def test_capture_cli_promotes_agent_domain_over_legacy_root_package() -> None:
    project_root = Path(__file__).resolve().parents[3]
    script = project_root / "agent/domain/scripts/prepare_hunyuan_multiview_capture.py"
    command = (
        "import inspect, runpy; "
        f"ns=runpy.run_path({str(script)!r}); "
        "print(inspect.getfile(ns['run_subject_mask_fusion']))"
    )
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(project_root / "agent/domain")

    result = subprocess.run(
        [sys.executable, "-c", command],
        cwd=project_root,
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )

    assert "/agent/domain/src/lowpoly_paper/subject_mask_fusion.py" in result.stdout


@pytest.mark.parametrize(
    "input_args",
    [
        ["--input", "front.png", "side.png", "back.png"],
        ["--input", "front.png", "side.png", "--input", "back.png"],
    ],
)
def test_capture_cli_flattens_single_or_repeated_input_groups(
    input_args: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    received: list[Path] = []

    def stop_after_parse(paths: list[Path], **_: object) -> dict[str, object]:
        received.extend(paths)
        raise RuntimeError("stop after parser contract check")

    def preserve_inputs(paths: list[Path], **_: object) -> dict[str, object]:
        return {
            "status": "prepared",
            "prepared_paths": [str(path) for path in paths],
            "mode": "real_multiview_images",
        }

    monkeypatch.setattr(capture_cli, "adapt_capture_sources", preserve_inputs)
    monkeypatch.setattr(capture_cli, "ingest_multiview_capture", stop_after_parse)
    result = capture_cli.main([
        "--object-id", "parser-contract",
        *input_args,
        "--asset-root", str(tmp_path / "assets"),
        "--artifact-root", str(tmp_path / "reports"),
        "--manifest", str(tmp_path / "manifest.json"),
    ])

    assert result == 2
    assert received == [Path("front.png"), Path("side.png"), Path("back.png")]


def test_capture_cli_routes_text_through_inferred_source_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generated = [tmp_path / f"generated-{index}.png" for index in range(4)]
    received: list[Path] = []

    def generate(prompt: str, **_: object) -> dict[str, object]:
        assert prompt == "one red apple with one stem and one leaf"
        return {
            "status": "prepared",
            "prepared_paths": [str(path) for path in generated],
            "mode": "text_conditioned_generated_views",
        }

    def stop_after_adaptation(paths: list[Path], **_: object) -> dict[str, object]:
        received.extend(paths)
        raise RuntimeError("stop after text source adapter check")

    monkeypatch.setattr(capture_cli, "generate_text_capture_sources", generate)
    monkeypatch.setattr(capture_cli, "ingest_multiview_capture", stop_after_adaptation)

    result = capture_cli.main([
        "--object-id", "text-contract",
        "--prompt", "one red apple with one stem and one leaf",
        "--asset-root", str(tmp_path / "assets"),
        "--artifact-root", str(tmp_path / "reports"),
        "--manifest", str(tmp_path / "manifest.json"),
    ])

    assert result == 2
    assert received == generated


def test_capture_cli_fails_closed_after_publishing_diagnostic_manifest_when_triplet_gates_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected_views = {}
    for index, role in enumerate(("front", "left", "back")):
        rgba_path = tmp_path / f"{role}.png"
        rgba_path.write_bytes(b"real-view-evidence")
        selected_views[role] = {
            "capture_id": f"capture_{index}",
            "rgba_path": str(rgba_path),
            "mask_path": str(rgba_path),
        }

    adaptation = {
        "status": "prepared",
        "prepared_paths": [str(path) for path in (tmp_path / "a.png", tmp_path / "b.png", tmp_path / "c.png")],
        "mode": "real_multiview_images",
        "real_image_count": 3,
        "extracted_real_frame_count": 0,
        "generated_view_count": 0,
        "claims": {},
    }
    ingest = {"status": "passed", "metrics": {"usable_image_count": 3}}
    pose = {"status": "passed", "metrics": {"angular_coverage_degrees": 180.0}}
    masks = {
        "status": "failed",
        "metrics": {"mean_fusion_score": 0.9368},
        "hard_failures": ["fewer_than_three_quality_passing_subject_masks"],
    }
    completeness = {"status": "passed", "metrics": {"clean_complete_view_count": 3}}
    subset = {
        "stage": "view_subset_optimizer",
        "status": "failed",
        "selected": {"score": 0.81},
        "selected_views": selected_views,
        "held_out_views": [],
    }
    cross_view = {
        "stage": "cross_view_mask_consistency",
        "status": "failed",
        "refined_views": {},
        "metrics": {"passing_view_count": 2},
        "claims": {},
    }
    input_gate = {
        "stage": "hunyuan_input_quality_gate",
        "status": "failed",
        "metrics": {"passing_view_count": 2},
        "claims": {},
    }

    monkeypatch.setattr(capture_cli, "adapt_capture_sources", lambda *args, **kwargs: adaptation)
    monkeypatch.setattr(capture_cli, "ingest_multiview_capture", lambda *args, **kwargs: ingest)
    monkeypatch.setattr(capture_cli, "build_view_pose_graph", lambda *args, **kwargs: pose)
    monkeypatch.setattr(capture_cli, "evaluate_adapted_source_evidence", lambda *args, **kwargs: {**adaptation, "status": "passed"})
    monkeypatch.setattr(capture_cli, "run_subject_mask_fusion", lambda *args, **kwargs: masks)
    monkeypatch.setattr(capture_cli, "build_subject_completeness_graph", lambda *args, **kwargs: completeness)
    monkeypatch.setattr(capture_cli, "build_cross_view_completion_controls", lambda *args, **kwargs: {})
    monkeypatch.setattr(capture_cli, "optimize_hunyuan_view_subset", lambda *args, **kwargs: subset)
    monkeypatch.setattr(capture_cli, "evaluate_cross_view_mask_consistency", lambda *args, **kwargs: cross_view)
    monkeypatch.setattr(capture_cli, "evaluate_hunyuan_input_quality", lambda *args, **kwargs: input_gate)

    def write_inputs(asset_dir: Path, *_: object) -> dict[str, str]:
        result = {}
        for role in ("front", "left", "back"):
            target = asset_dir / f"{role}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"canonical-real-input")
            result[role] = str(target)
        return result

    monkeypatch.setattr(capture_cli, "_write_canonical_inputs", write_inputs)
    manifest_path = tmp_path / "manifest.json"
    result = capture_cli.main([
        "--object-id", "diagnostic-triplet",
        "--input", str(tmp_path / "a.png"), str(tmp_path / "b.png"), str(tmp_path / "c.png"),
        "--asset-root", str(tmp_path / "assets"),
        "--artifact-root", str(tmp_path / "reports"),
        "--manifest", str(manifest_path),
    ])

    assert result == 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = manifest["objects"][0]
    assert entry["diagnostic_only"] is True
    assert entry["claim_level"] == "diagnostic"
    assert entry["capture_evidence"]["quality_gate_statuses"] == {
        "view_subset_optimizer": "failed",
        "cross_view_mask_consistency": "failed",
        "hunyuan_input_quality_gate": "failed",
    }
    assert entry["capture_evidence"]["mask_mean_fusion_score"] == 0.9368
    gate = json.loads(
        (tmp_path / "reports" / "diagnostic-triplet" / "reports" / "capture" / "capture_preparation_quality_gate.json").read_text(encoding="utf-8")
    )
    assert gate["status"] == "failed"
    assert gate["execution_disposition"] == "stop"


def test_quality_gate_allows_failed_held_out_pose_candidate_when_selected_triplet_passes() -> None:
    selected = {
        role: {"capture_id": capture_id}
        for role, capture_id in (("front", "real-front"), ("left", "generated-left"), ("back", "generated-back"))
    }
    adaptation = {
        "stage": "capture_source_adapter",
        "status": "failed",
        "hard_failures": ["generated_view_pose_identity_gate_failed"],
        "real_image_count": 1,
        "extracted_real_frame_count": 0,
        "generated_view_count": 3,
        "claims": {"can_claim_generated_views_passed_pose_identity_gate": False},
        "generated_view_evidence": [
            {"capture_id": "generated-left", "passed": True},
            {"capture_id": "generated-back", "passed": True},
            {"capture_id": "generated-right", "passed": False},
        ],
    }
    ingest = {"stage": "ingest", "status": "passed", "metrics": {"usable_image_count": 4}}
    pose = {"stage": "pose", "status": "passed", "metrics": {"angular_coverage_degrees": 180.0}}
    masks = {"stage": "masks", "status": "passed", "metrics": {"mean_fusion_score": 0.91}}
    completeness = {"metrics": {"clean_complete_view_count": 4}}
    subset = {
        "stage": "view_subset_optimizer", "status": "passed", "selected": {"score": 0.94},
        "selected_views": selected, "held_out_views": [{"capture_id": "generated-right"}],
    }
    cross_view = {
        "stage": "cross_view_mask_consistency", "status": "passed",
        "metrics": {"passing_view_count": 3}, "claims": {"can_claim_cross_view_mask_consistency": True},
    }
    input_gate = {
        "stage": "hunyuan_input_quality_gate", "status": "passed",
        "metrics": {"passing_view_count": 3}, "claims": {"can_claim_three_clean_hunyuan_inputs": True},
    }

    gate = capture_cli._quality_gate(
        "upload-run", adaptation, ingest, pose, masks, completeness, subset, cross_view, input_gate,
        {"front": "front.png", "left": "left.png", "back": "back.png"},
    )

    assert gate["status"] == "passed"
    assert gate["failed_gate_stages"] == []
    assert gate["claims"]["can_claim_generated_views_passed_pose_identity_gate"] is True
    assert gate["quality_warnings"] == [
        "1 held-out generated view(s) failed pose validation and were excluded"
    ]
