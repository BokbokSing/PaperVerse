from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_real_product_acceptance.py"
SPEC = importlib.util.spec_from_file_location("real_product_acceptance", SCRIPT)
assert SPEC and SPEC.loader
acceptance = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(acceptance)


@pytest.mark.parametrize(
    "payload",
    [
        {"fixture": True},
        {"provenance": {"mock": "agent"}},
        {"algorithm": "fallback_mesh"},
        {"artifact": "sample_artifact"},
        {"source": "copied_processed_obj"},
    ],
)
def test_non_product_evidence_is_rejected(payload) -> None:
    with pytest.raises(acceptance.AcceptanceError):
        acceptance._assert_real("evidence", payload)


def test_real_provider_evidence_is_accepted() -> None:
    acceptance._assert_real(
        "evidence",
        {
            "provider_id": "hunyuan_shape",
            "job_id": "job_real1234",
            "sha256": "a" * 64,
            "status": "succeeded",
        },
    )


def test_zero_byte_artifact_is_validated_without_treating_zero_as_missing() -> None:
    artifact = {
        "artifact_id": "artifact_empty1234",
        "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "size_bytes": 0,
    }

    assert acceptance._verify_artifact_content(artifact, b"") == artifact["sha256"]


def test_product_output_verifier_uses_artifact_names_and_requires_package() -> None:
    run = {
        "external_agent_run_id": "nemohermes_real1234",
        "final_claim_level": "fabrication_ready",
        "quality_gates": [{"status": "passed", "required": True}],
    }
    report = {
        "jobs": [{"job_id": "tooljob_real1234"}],
        "checks": {},
        "artifacts": [
            {"name": "shape.glb", "media_type": "model/gltf-binary"},
            {"name": "paint_textured.glb", "media_type": "model/gltf-binary"},
            {"name": "part_segments.json", "media_type": "application/json"},
            {"name": "model/abstract_mesh.glb", "media_type": "model/gltf-binary"},
            {"name": "paper/layout.pdf", "media_type": "application/pdf"},
            {"name": "reports/assembly_plan.json", "media_type": "application/json"},
            {"name": "reports/quality_report.json", "media_type": "application/json"},
            {"name": "package/product_papercraft_product.zip", "media_type": "application/zip"},
        ],
    }

    acceptance._verify_product_outputs(run, report)

    assert all(report["checks"]["product_outputs"].values())


@pytest.mark.parametrize("status", ["awaiting_approval", "awaiting_human_review"])
def test_product_review_states_are_auto_approvable(status: str) -> None:
    assert acceptance._is_approval_status(status)


def test_human_review_rerun_includes_review_id_and_reuse_instruction() -> None:
    decision = acceptance._automatic_decision(
        {
            "status": "awaiting_human_review",
            "current_stage": "confirm_subject",
            "review_tasks": [
                {
                    "review_id": "review_real1234",
                    "status": "open",
                    "allowed_actions": ["cancel", "rerun"],
                }
            ],
        }
    )

    assert decision["action"] == "rerun"
    assert decision["review_id"] == "review_real1234"
    assert "reuse" in decision["note"]


def test_completed_human_review_is_not_reused_as_active() -> None:
    with pytest.raises(acceptance.AcceptanceError, match="no active review"):
        acceptance._automatic_decision(
            {
                "status": "awaiting_human_review",
                "current_stage": "confirm_subject",
                "review_tasks": [
                    {
                        "review_id": "review_resolved1234",
                        "status": "resolved",
                        "allowed_actions": ["rerun"],
                    }
                ],
            }
        )


def test_authorized_failed_attempt_with_later_success_is_retained_as_history() -> None:
    jobs = [
        {"job_id": "tooljob_failed", "tool": "quality.review", "status": "failed", "error": {"code": "bad_input"}},
        {"job_id": "tooljob_succeeded", "tool": "quality.review", "status": "succeeded"},
    ]
    run = {"review_tasks": [{"status": "resolved", "resolution": "rerun_requested"}]}

    history = acceptance._validate_job_attempts(run, jobs)

    assert history == [{
        "job_id": "tooljob_failed",
        "tool": "quality.review",
        "status": "failed",
        "replacement_job_id": "tooljob_succeeded",
        "error": {"code": "bad_input"},
    }]


def test_agentic_plan_patch_authorizes_failed_attempt_replacement() -> None:
    run = {
        "run_id": "run_real",
        "review_tasks": [],
        "agentic_loop": {
            "history": [{
                "patch": {"patch_id": "run_real:plan-patch:1"},
                "compiled_plan_sha256": "a" * 64,
                "rerun_nodes": ["texture", "quality", "package"],
            }],
        },
    }
    jobs = [
        {"job_id": "tooljob_failed", "tool": "texture.hunyuan3d_paint", "status": "failed"},
        {"job_id": "tooljob_succeeded", "tool": "texture.hunyuan3d_paint", "status": "succeeded"},
    ]

    history = acceptance._validate_job_attempts(run, jobs)

    assert history[0]["replacement_job_id"] == "tooljob_succeeded"


def test_failed_attempt_without_later_success_is_rejected() -> None:
    with pytest.raises(acceptance.AcceptanceError, match="no later succeeded replacement"):
        acceptance._validate_job_attempts(
            {"review_tasks": [{"resolution": "rerun_requested"}]},
            [{"job_id": "tooljob_failed", "tool": "quality.review", "status": "failed"}],
        )


def test_retry_without_persisted_human_authorization_is_rejected() -> None:
    with pytest.raises(acceptance.AcceptanceError, match="not authorized"):
        acceptance._validate_job_attempts(
            {"review_tasks": []},
            [
                {"job_id": "tooljob_failed", "tool": "quality.review", "status": "failed"},
                {"job_id": "tooljob_succeeded", "tool": "quality.review", "status": "succeeded"},
            ],
        )


def test_text_acceptance_is_prompt_only() -> None:
    acceptance._validate_input_mode("text", [])

    with pytest.raises(acceptance.AcceptanceError):
        acceptance._validate_input_mode("text", [Path("source.png")])


def test_image_and_video_acceptance_require_real_inputs() -> None:
    acceptance._validate_input_mode("images", [Path("front.png")])
    acceptance._validate_input_mode("video", [Path("turntable.mp4")])

    with pytest.raises(acceptance.AcceptanceError):
        acceptance._validate_input_mode("images", [])
    with pytest.raises(acceptance.AcceptanceError):
        acceptance._validate_input_mode("video", [])
    with pytest.raises(acceptance.AcceptanceError):
        acceptance._validate_input_mode(
            "video", [Path("first.mp4"), Path("second.mp4")]
        )
