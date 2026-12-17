from __future__ import annotations

import json

import pytest

from lowpoly_agent.hermes_native import (
    HermesNativeError,
    compile_hermes_continuation_request,
    compile_hermes_mcp_probe_request,
    compile_hermes_run_request,
    parse_hermes_mcp_probe_result,
    parse_hermes_run_result,
    project_native_event,
)


def _command() -> dict:
    return {
        "schema_version": "1.0",
        "project_id": "project_real1234",
        "run_id": "run_real1234",
        "stage": "provide_object",
        "execution_profile": "mac_local",
        "mode": "images",
        "intent": "make a papercraft model",
        "sources": [
            {
                "artifact_id": "source_real1234",
                "filename": "capture.jpg",
                "media_type": "image/jpeg",
                "sha256": "a" * 64,
                "gateway_path": "/allowed/capture.jpg",
            }
        ],
        "permitted_tool_specs": [{"name": "media.prepare_views", "version": "1.0.0"}],
        "capability_snapshot": {"toolset_sha256": "b" * 64, "gateway_profile": "mac_local"},
        "execution_policy": {
            "automatic_stage_attempt_limit": 1,
            "automatic_repair_enabled": False,
            "failed_gate_action": "continue_diagnostic",
        },
        "idempotency_key": "run_real1234:agent:1",
    }


def test_compile_native_run_contains_real_source_and_tool_snapshot() -> None:
    request = compile_hermes_run_request(_command())
    assert set(request) == {"input", "instructions", "session_id"}
    assert request["session_id"] == "run_real1234"
    assert "/allowed/capture.jpg" in request["input"]
    assert '"mode": "images"' in request["input"]
    assert "media.prepare_views" in request["input"]
    assert "Never invoke it for uploaded user images" in request["instructions"]
    assert "Pass both the exact capture-manifest ArtifactRef.uri" in request["instructions"]
    assert "prioritize the core product dependency chain" in request["instructions"]
    assert "Run texture.hunyuan3d_paint after those core" in request["instructions"]
    assert "wait_seconds=40" in request["instructions"]
    assert "always pass the MCP wrapper `job_id`" in request["instructions"]
    assert "`remote_job_id` is internal trace metadata only" in request["instructions"]
    assert "regardless of how many long-poll deadlines occur" in request["instructions"]
    assert "Never fabricate" in request["instructions"]
    assert "one JSON object" in request["instructions"]
    assert '"client_request_id":"<unique id>"' in request["instructions"]
    assert "never omit schema_version" in request["instructions"]
    assert "obey its live input_schema and parameter_schema" in request["instructions"]
    assert "media.prepare_text_views" in request["instructions"]
    assert "Never invoke an undeclared image generator" in request["instructions"]
    assert "Do not repair, regenerate, resubmit" in request["instructions"]
    assert "continue the remaining shape, segmentation, texture" in request["instructions"]
    assert "Quality-gate failures are telemetry only" in request["instructions"]
    assert "must not stop independent stages" in request["instructions"]
    assert "segment.p3sam first, then call abstract.plan" in request["instructions"]
    assert "Never pass part_segments.json directly as a primitive_graph" in request["instructions"]
    assert "never put RUN_CONTEXT.execution_profile" in request["instructions"]
    assert "Omit source_profile when no such artifact exists" in request["instructions"]
    assert "only one MCP proxy terminal call per assistant turn" in request["instructions"]
    assert "After a complete diagnostic chain" in request["instructions"]
    assert '"automatic_repair_enabled": false' in request["input"]
    assert '"failed_gate_action": "continue_diagnostic"' in request["input"]


def test_compile_native_continuation_keeps_product_run_session() -> None:
    request = compile_hermes_continuation_request(
        {
            "project_id": "project_real1234",
            "run_id": "run_real1234",
            "external_agent_run_id": "run_native1234",
            "stage": "inspect_3d",
            "execution_profile": "mac_local",
            "decision": {"action": "rerun", "stage": "reconstruct_3d"},
            "continuation_context": {
                "intent": "make a papercraft model",
                "sources": [{"artifact_id": "source_real1234", "gateway_path": "/allowed/capture.jpg"}],
                "permitted_tool_specs": [{"name": "shape.hunyuan3d_2mv", "version": "1.0.0"}],
                "capability_snapshot": {"toolset_sha256": "b" * 64},
                "execution_policy": {"failed_gate_action": "continue_diagnostic"},
                "evidence_snapshot": {
                    "current_stage": "inspect_3d",
                    "claim_level": "diagnostic",
                    "gateway_job_ids": ["job_shape1234"],
                    "artifacts": [{"artifact_id": "artifact_shape1234", "uri": "shape.glb"}],
                    "quality_gates": [{"gate_id": "geometry", "status": "failed"}],
                    "review_tasks": [{"review_id": "review_real1234", "status": "resolved"}],
                },
            },
            "idempotency_key": "decision-1",
        }
    )
    assert request["session_id"] == "run_real1234"
    assert '"action": "rerun"' in request["input"]
    assert '"job_shape1234"' in request["input"]
    assert '"artifact_shape1234"' in request["input"]
    assert "human remediation evidence" in request["instructions"]
    assert "Product run_id" in request["instructions"]
    assert "blocked is not a valid status" in request["instructions"]
    assert "Failed quality gates are diagnostic log evidence" in request["instructions"]
    assert "run abstract.plan" in request["instructions"]
    assert "never pass execution_profile, dgx_cuda, mac_local" in request["instructions"]
    assert "inputs.segments must be a real segmentation artifact" in request["instructions"]
    assert "exactly the required contract keys" in request["instructions"]
    assert "never replace it with new_tooljobs" in request["instructions"]


def test_compile_native_continuation_requires_reconciled_evidence() -> None:
    with pytest.raises(HermesNativeError, match="continuation_context"):
        compile_hermes_continuation_request(
            {
                "run_id": "run_real1234",
                "external_agent_run_id": "run_native1234",
                "decision": {"action": "continue_diagnostic", "stage": "inspect_3d"},
            }
        )


def test_parse_terminal_result_rejects_prose_and_false_ready_claim() -> None:
    with pytest.raises(HermesNativeError, match="one JSON object"):
        parse_hermes_run_result("Done: {}", expected_run_id="run_real1234")
    invalid = {
        "schema_version": "1.0",
        "project_id": "project_real1234",
        "run_id": "run_real1234",
        "status": "completed",
        "summary": "done",
        "gateway_job_ids": [],
        "quality_gate_passed": False,
        "claim_level": "fabrication_ready",
        "diagnostics": [],
    }
    with pytest.raises(HermesNativeError, match="requires"):
        parse_hermes_run_result(json.dumps(invalid), expected_run_id="run_real1234")


def test_planning_result_hands_off_without_product_claims() -> None:
    result = parse_hermes_run_result(
        json.dumps({
            "schema_version": "1.0",
            "project_id": "project_real1234",
            "run_id": "run_real1234",
            "status": "planned",
            "summary": "four roles completed",
            "gateway_job_ids": [],
            "quality_gate_passed": False,
            "claim_level": "diagnostic",
            "diagnostics": [],
            "execution_plan": {"schema_version": "1.0"},
        }),
        expected_run_id="run_real1234",
    )
    assert result["status"] == "planned"
    assert result["execution_plan"] == {"schema_version": "1.0"}


def test_planning_result_requires_structured_execution_plan() -> None:
    with pytest.raises(HermesNativeError, match="execution_plan"):
        parse_hermes_run_result(
            json.dumps({
                "schema_version": "1.0",
                "project_id": "project_real1234",
                "run_id": "run_real1234",
                "status": "planned",
                "summary": "four roles completed",
                "gateway_job_ids": [],
                "quality_gate_passed": False,
                "claim_level": "diagnostic",
                "diagnostics": [],
            }),
            expected_run_id="run_real1234",
        )


def test_patch_proposal_requires_structured_plan_patch_without_product_claims() -> None:
    payload = {
        "schema_version": "1.0", "project_id": "project_real1234", "run_id": "run_real1234",
        "status": "patch_proposed", "summary": "repair proposed", "gateway_job_ids": [],
        "quality_gate_passed": False, "claim_level": "diagnostic", "diagnostics": [],
        "plan_patch": {"schema_version": "1.0"},
    }
    parsed = parse_hermes_run_result(json.dumps(payload), expected_run_id="run_real1234")
    assert parsed["status"] == "patch_proposed"
    payload.pop("plan_patch")
    with pytest.raises(HermesNativeError, match="plan_patch"):
        parse_hermes_run_result(json.dumps(payload), expected_run_id="run_real1234")


def test_native_event_projection_hides_raw_reasoning() -> None:
    projected = project_native_event(
        {"event": "reasoning.available", "text": "private detailed reasoning"},
        run_id="run_real1234",
        stage="reconstruct_3d",
    )
    assert projected is not None
    assert projected["event_type"] == "observation"
    assert "private detailed reasoning" not in json.dumps(projected)


def test_native_diagnostic_projection_exposes_only_progress_counters() -> None:
    projected = project_native_event(
        {
            "event": "run.diagnostic",
            "run_id": "nemoclaw-live",
            "diagnostic": {
                "kind": "stall_detected",
                "elapsed_seconds": 210,
                "no_progress_seconds": 180,
                "message_count": 0,
                "tool_call_count": 0,
                "api_call_count": 12,
                "input_tokens": 9000,
                "output_tokens": 400,
            },
        },
        run_id="run_real1234",
        stage="confirm_subject",
    )

    assert projected is not None
    assert projected["event_type"] == "diagnostic"
    assert projected["payload"]["diagnostic_kind"] == "stall_detected"
    assert projected["payload"]["no_progress_seconds"] == 180


def test_mcp_runtime_probe_contract_requires_all_control_tools_and_gateway_job() -> None:
    request = compile_hermes_mcp_probe_request("lowpoly_papercraft")
    assert "papercraft_list_tools" in request["input"]
    assert "papercraft_preflight" in request["input"]
    result = parse_hermes_mcp_probe_result(
        json.dumps({
            "probe": "lowpoly_mcp_runtime",
            "mcp_server": "lowpoly_papercraft",
            "mcp_control_tools": [
                "papercraft_list_tools", "papercraft_preflight", "papercraft_submit_job",
                "papercraft_get_job", "papercraft_cancel_job", "papercraft_inspect_artifact",
            ],
            "preflight_status": "succeeded",
            "gateway_job_id": "gateway-real-1",
        }),
        mcp_server="lowpoly_papercraft",
    )
    assert result["gateway_job_id"] == "gateway-real-1"


def test_mcp_runtime_probe_rejects_missing_control_tool() -> None:
    with pytest.raises(HermesNativeError, match="missing control tools"):
        parse_hermes_mcp_probe_result(
            json.dumps({
                "probe": "lowpoly_mcp_runtime",
                "mcp_server": "lowpoly_papercraft",
                "mcp_control_tools": ["papercraft_list_tools"],
                "preflight_status": "succeeded",
                "gateway_job_id": "gateway-real-1",
            }),
            mcp_server="lowpoly_papercraft",
        )
