from __future__ import annotations

import json
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from conftest import FakeGatewayHandler
from lowpoly_agent.contracts import ContractError
from lowpoly_agent.execution_plan import CORE_TOOLS, PLANNING_ROLES, execution_plan_sha256, execution_plan_template
from lowpoly_agent.hermes_native import HermesNativeError
from lowpoly_agent.project_store import ProjectStore
from lowpoly_agent.server import create_server
from lowpoly_agent.service import (
    AgentWorkbenchService,
    REQUIRED_PRODUCT_CHAIN_TOOLS,
    _furthest_artifact_stage,
    _supersede_replaced_artifacts,
    _texture_artifact_contract,
)


@pytest.mark.parametrize("orphaned_status", ["preparing", "running"])
def test_startup_converges_orphaned_agent_to_human_review(settings, monkeypatch, orphaned_status) -> None:
    store = ProjectStore(settings.state_root)
    project = store.create_project(mode="text", prompt="apple", sources=[])
    run = store.create_run(project["project_id"], execution_profile="dgx_cuda")
    store.update_run(
        run["run_id"],
        {
            "status": orphaned_status,
            "external_agent_run_id": "nemoclaw-orphaned1234",
        },
    )

    class InterruptedAdapter:
        available = True

        def run_status(self, external_run_id):
            assert external_run_id == "nemoclaw-orphaned1234"
            return {"run_id": external_run_id, "status": "running"}

        def submit_decision(self, external_run_id, command):
            assert external_run_id == "nemoclaw-orphaned1234"
            assert command["decision"]["action"] == "stop"
            return {"run_id": external_run_id, "status": "cancelled"}

    monkeypatch.setattr("lowpoly_agent.service.build_agent_adapter", lambda *args, **kwargs: InterruptedAdapter())

    service = AgentWorkbenchService(settings)
    recovered = service.projects.get_run(run["run_id"])

    assert recovered["status"] == "awaiting_human_review"
    assert recovered["error"]["code"] == "orphaned_agent_run"
    assert recovered["review_tasks"][-1]["title"] == "协调进程已中断"
    assert recovered["review_tasks"][-1]["allowed_actions"] == [
        "continue_diagnostic",
        "edit",
        "select",
        "rerun",
        "return",
        "stop",
    ]


def test_uploaded_sources_can_use_shared_gateway_root(settings, tmp_path) -> None:
    source_root = tmp_path / "shared-inputs"
    service = AgentWorkbenchService(replace(settings, source_root=source_root))

    project = service.create_project(
        mode="images",
        prompt="paper object",
        files=[{"filename": "front.png", "media_type": "image/png", "data": b"real-image-bytes"}],
    )

    source = project["sources"][0]
    assert source["path"].startswith(str(source_root))
    path, resolved = service.source_path(project["project_id"], source["artifact_id"])
    assert path.read_bytes() == b"real-image-bytes"
    assert resolved == source


def test_project_persists_crossview_delivery_selection(settings) -> None:
    service = AgentWorkbenchService(settings)
    project = service.create_project(
        mode="text",
        prompt="paper banana",
        files=[],
        manufacturing_route="vsa_layer_a",
        include_cross_view_cartoon=True,
    )
    assert project["manufacturing_route"] == "vsa_layer_a"
    assert project["include_cross_view_cartoon"] is True

    with pytest.raises(ContractError, match="not supported for house_v22"):
        service.create_project(
            mode="text",
            prompt="paper house",
            files=[],
            manufacturing_route="house_v22",
            include_cross_view_cartoon=True,
        )


def _request(base, method, path, payload=None, token=""):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with urlopen(Request(base + path, data=data, headers=headers, method=method), timeout=5) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


def _request_bytes(base, path):
    with urlopen(base + path, timeout=5) as response:
        return response.status, response.read(), dict(response.headers.items())


def _planned_result(run_id: str) -> dict:
    specs = [
        {"name": tool, "version": "1.0.0"}
        for tool in ("media.prepare_text_views", *CORE_TOOLS)
    ]
    plan = execution_plan_template(
        run_id=run_id,
        mode="text",
        permitted_tool_specs=specs,
    )
    plan["planning_reports"] = {
        role: {
            "summary": f"{role} complete",
            "decisions": [],
            "risks": [],
            "parameter_changes": {},
        }
        for role in PLANNING_ROLES
    }
    return {
        "schema_version": "1.0",
        "project_id": "project_planning",
        "run_id": run_id,
        "status": "planned",
        "summary": "four local Qwen roles completed",
        "gateway_job_ids": [],
        "quality_gate_passed": False,
        "claim_level": "diagnostic",
        "diagnostics": [],
        "execution_plan": plan,
    }


def test_planned_agent_result_is_validated_hashed_and_handed_to_domain_compiler(settings) -> None:
    service = AgentWorkbenchService(settings)
    project = service.projects.create_project(mode="text", prompt="apple", sources=[])
    run = service.projects.create_run(project["project_id"], execution_profile="dgx_cuda")
    result = _planned_result(run["run_id"])
    result["project_id"] = project["project_id"]
    service.projects.update_run(run["run_id"], {
        "agent_context": {
            "permitted_tool_specs": [
                {"name": tool, "version": "1.0.0"}
                for tool in ("media.prepare_text_views", *CORE_TOOLS)
            ]
        }
    })
    started: list[str] = []
    service._start_domain_dag = lambda run_id: started.append(run_id) or service.projects.get_run(run_id)

    service._handle_agent_terminal(
        run["run_id"],
        "nemohermes-planner",
        {"status": "completed", "output": json.dumps(result)},
    )

    persisted = service.projects.get_run(run["run_id"])
    assert started == [run["run_id"]]
    assert persisted["agent_execution_plan"]["plan_id"].startswith(run["run_id"])
    assert persisted["agent_execution_plan_sha256"] == execution_plan_sha256(persisted["agent_execution_plan"])
    planning_event = [event for event in service.events.list(run["run_id"]) if event["event_type"] == "handoff"][-1]
    assert planning_event["payload"]["plan_sha256"] == persisted["agent_execution_plan_sha256"]
    assert len(planning_event["payload"]["planned_nodes"]) == 12


def test_agent_plan_patch_is_compiled_and_handed_to_incremental_agentd_revision(settings) -> None:
    service = AgentWorkbenchService(settings)
    project = service.projects.create_project(mode="text", prompt="apple", sources=[])
    run = service.projects.create_run(project["project_id"], execution_profile="dgx_cuda")
    result = _planned_result(run["run_id"])
    result["project_id"] = project["project_id"]
    specs = [{"name": tool, "version": "1.0.0"} for tool in ("media.prepare_text_views", *CORE_TOOLS)]
    service.projects.update_run(run["run_id"], {"agent_context": {"permitted_tool_specs": specs}})
    service._start_domain_dag = lambda *_args, **_kwargs: service.projects.get_run(run["run_id"])
    service._handle_agent_terminal(
        run["run_id"], "nemohermes-planner", {"status": "completed", "output": json.dumps(result)},
    )
    planned = service.projects.get_run(run["run_id"])
    base_sha = planned["agent_execution_plan_sha256"]
    service.projects.update_run(run["run_id"], {
        "agentic_loop": {"round": 1, "max_rounds": 2, "status": "planning", "history": [{"round": 1}]},
    })
    calls = []
    service._start_domain_dag = lambda *args, **kwargs: calls.append((args, kwargs)) or service.projects.get_run(run["run_id"])
    patch_result = {
        "schema_version": "1.0", "project_id": project["project_id"], "run_id": run["run_id"],
        "status": "patch_proposed", "summary": "increase shape detail", "gateway_job_ids": [],
        "quality_gate_passed": False, "claim_level": "diagnostic", "diagnostics": [],
        "plan_patch": {
            "schema_version": "1.0", "patch_id": f"{run['run_id']}:plan-patch:1", "run_id": run["run_id"],
            "base_plan_sha256": base_sha, "reason": "quality report found coarse geometry",
            "observations": ["shape detail was below threshold"],
            "operations": [{
                "op": "replace_parameters", "node_id": "shape",
                "parameters": {"steps": 8, "octree_resolution": 384, "seed": 42},
            }],
            "retry_nodes": [],
        },
    }
    service._handle_agent_terminal(
        run["run_id"], "nemohermes-repair", {"status": "completed", "output": json.dumps(patch_result)},
    )
    updated = service.projects.get_run(run["run_id"])
    assert updated["agent_execution_plan_sha256"] != base_sha
    assert updated["agentic_loop"]["status"] == "executing"
    assert calls[0][1]["revision"] == 2
    assert "shape" in calls[0][1]["rerun_nodes"]
    assert "package" in calls[0][1]["rerun_nodes"]


def test_stop_decision_cancels_running_domain_tooljobs(settings, monkeypatch) -> None:
    service = AgentWorkbenchService(settings)
    project = service.projects.create_project(mode="text", prompt="apple", sources=[])
    run = service.projects.create_run(project["project_id"], execution_profile="dgx_cuda")
    service.projects.update_run(
        run["run_id"],
        {
            "status": "running",
            "execution_dag": {
                "status": "running",
                "nodes": [
                    {
                        "id": "capture",
                        "tool": "media.prepare_text_views",
                        "status": "running",
                        "job_id": "tooljob_capture",
                    }
                ],
            },
        },
    )
    cancelled: list[str] = []
    monkeypatch.setattr(
        service.gateway,
        "cancel_dag",
        lambda dag_id: cancelled.append(dag_id) or {
            "dag_id": dag_id,
            "status": "cancelled",
            "execution_authority": "agentd",
            "nodes": [{"node_id": "capture", "tool": "media.prepare_text_views", "status": "cancelled", "job_id": "tooljob_capture"}],
        },
    )

    updated = service.apply_decision(
        run["run_id"],
        {"action": "stop", "stage": "confirm_subject", "note": "stop test"},
    )

    assert updated["status"] == "cancelled"
    assert cancelled == [run["run_id"]]
    persisted = service.projects.get_run(run["run_id"])
    assert persisted["execution_dag"]["nodes"][0]["status"] == "cancelled"
    assert persisted["execution_dag"]["execution_authority"] == "agentd"


def test_rerun_recovers_completed_planning_evidence_after_compiler_fix(settings, monkeypatch) -> None:
    service = AgentWorkbenchService(settings)
    project = service.projects.create_project(mode="text", prompt="pear", sources=[])
    run = service.projects.create_run(project["project_id"], execution_profile="dgx_cuda")
    result = _planned_result(run["run_id"])
    result["project_id"] = project["project_id"]
    result["execution_plan"]["planning_reports"]["reconstruction_specialist"]["parameter_changes"] = {
        "abstract.plan": {
            "parameters": {"complexity_budget": "low"},
            "reason": "The intent asks for a simple low-poly object.",
        }
    }
    specs = [{"name": tool, "version": "1.0.0"} for tool in ("media.prepare_text_views", *CORE_TOOLS)]
    service.projects.update_run(
        run["run_id"],
        {
            "status": "failed",
            "external_agent_run_id": "nemohermes-completed-plan",
            "agent_context": {"permitted_tool_specs": specs},
        },
    )
    monkeypatch.setattr(
        service.agent,
        "run_status",
        lambda _run_id: {"status": "cancelled", "output": json.dumps(result)},
    )
    started: list[str] = []
    monkeypatch.setattr(
        service,
        "_start_domain_dag",
        lambda target, **_kwargs: started.append(target) or service.projects.get_run(target),
    )

    recovered = service.apply_decision(
        run["run_id"], {"action": "rerun", "note": "Retry after compiler normalization fix."}
    )

    assert started == [run["run_id"]]
    assert recovered["compiled_execution_plan"]["planning_parameter_rejections"][0]["action"] == "server_defaults_retained"


def test_product_bff_rejects_agent_plan_with_provider_control_parameter(settings) -> None:
    service = AgentWorkbenchService(settings)
    project = service.projects.create_project(mode="text", prompt="apple", sources=[])
    run = service.projects.create_run(project["project_id"], execution_profile="dgx_cuda")
    result = _planned_result(run["run_id"])
    result["project_id"] = project["project_id"]
    result["execution_plan"]["nodes"][1]["parameters"]["device"] = "cuda"
    service.projects.update_run(run["run_id"], {
        "agent_context": {
            "permitted_tool_specs": [
                {"name": tool, "version": "1.0.0"}
                for tool in ("media.prepare_text_views", *CORE_TOOLS)
            ]
        }
    })

    with pytest.raises(HermesNativeError, match="ExecutionPlan rejected"):
        service._handle_agent_terminal(
            run["run_id"],
            "nemohermes-planner",
            {"status": "completed", "output": json.dumps(result)},
        )


def test_domain_compiler_submits_immutable_plan_to_agentd_with_server_owned_parameters(settings, monkeypatch) -> None:
    service = AgentWorkbenchService(settings)
    project = service.projects.create_project(mode="text", prompt="apple", sources=[])
    run = service.projects.create_run(project["project_id"], execution_profile="dgx_cuda")
    plan = {
        "schema_version": "1.0",
        "plan_id": f"{run['run_id']}:compiler-test",
        "run_id": run["run_id"],
        "nodes": [{
            "id": "capture_from_plan",
            "tool": "media.prepare_text_views",
            "tool_version": "1.0.0",
            "depends_on": [],
            "inputs": {
                "object_id": {"context": "run_id"},
                "prompt": {"context": "prompt"},
            },
            "parameters": {},
        }],
    }
    plan_sha = execution_plan_sha256(plan)
    service.projects.update_run(run["run_id"], {
        "status": "running",
        "agent_execution_plan": plan,
        "agent_execution_plan_sha256": plan_sha,
        "execution_dag": {
            "schema_version": "1.0",
            "status": "running",
            "attempt": 1,
            "nodes": [{"id": "capture_from_plan", "tool": "media.prepare_text_views", "status": "pending"}],
        },
    })

    class CompilingGateway:
        def __init__(self):
            self.requests = []
            self.jobs = []

        def list_run_jobs(self, run_id, *, limit):
            return {"jobs": list(self.jobs)}

        def submit_dag(self, request):
            self.requests.append(request)
            return {
                "dag_id": request["dag_id"],
                "plan_id": request["plan"]["plan_id"],
                "plan_sha256": request["plan_sha256"],
                "execution_authority": "agentd",
                "status": "queued",
                "attempt": 1,
                "nodes": [{
                    "node_id": "capture_from_plan", "tool": "media.prepare_text_views",
                    "tool_version": "1.0.0", "status": "pending", "job_id": None,
                }],
            }

    gateway = CompilingGateway()
    service.gateway = gateway
    monkeypatch.setattr(threading.Thread, "start", lambda _self: None)

    service._start_domain_dag(run["run_id"])

    request = gateway.requests[0]
    assert request["dag_id"] == run["run_id"]
    assert request["plan"] == plan
    assert request["plan_sha256"] == plan_sha
    assert request["context"] == {
        "run_id": run["run_id"], "prompt": "apple", "source_paths": [], "primary_source_path": None,
    }
    assert request["parameter_overlays"] == {"capture_from_plan": {"device": "cuda"}}
    assert service.projects.get_run(run["run_id"])["execution_coordinator"] == "agentd"


def test_http_project_run_and_event_ingress(settings) -> None:
    server = create_server(settings, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert _request(base, "GET", "/healthz")[1]["gateway"]["status"] == "available"
        status, attestation = _request(base, "POST", "/api/v2/system/agent-attestation", {})
        assert status == 202 and attestation["status"] == "not_configured"
        _, project = _request(base, "POST", "/api/v2/projects", {"mode": "text", "prompt": "paper box"})
        status, run = _request(base, "POST", f"/api/v2/projects/{project['project_id']}/runs", {"execution_profile": "mac_local"})
        assert status == 202
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            _, run = _request(base, "GET", f"/api/v2/runs/{run['run_id']}")
            if run["status"] != "preparing":
                break
            time.sleep(0.05)
        assert run["status"] == "awaiting_agent"
        _, run_index = _request(base, "GET", "/api/v2/runs?view=summary")
        summary = next(item for item in run_index["runs"] if item["run_id"] == run["run_id"])
        assert summary["project_id"] == project["project_id"]
        assert "execution_dag" not in summary
        _, events = _request(base, "GET", f"/api/v2/runs/{run['run_id']}/events")
        assert any(item["event_type"] == "gate_result" for item in events["events"])
        status, record = _request(
            base,
            "POST",
            f"/api/v2/internal/runs/{run['run_id']}/agent-events",
            {"event_type": "observation", "agent_role": "input_curator", "stage": "provide_object", "payload": {"summary": "source is readable"}},
            token="event-secret",
        )
        assert status == 202 and record["agent_role"] == "input_curator"
        status, _ = _request(
            base,
            "POST",
            f"/api/v2/internal/runs/{run['run_id']}/agent-events",
            {
                "event_type": "gate_result",
                "agent_role": "quality_reviewer",
                "stage": "inspect_3d",
                "payload": {
                    "gate_id": "geometry",
                    "status": "passed",
                    "required": True,
                    "gateway_job_id": "job_artifact1234",
                },
            },
            token="event-secret",
        )
        assert status == 202
        _, manifest = _request(base, "GET", f"/api/v2/runs/{run['run_id']}/viewer-manifest")
        assert manifest["run_id"] == run["run_id"]
        assert any(item["asset_id"] == "artifact_model1234" and item["viewer"] == "model3d" for item in manifest["assets"])
        assert next(item for item in manifest["assets"] if item["asset_id"] == "artifact_model1234")["stage"] == "inspect_3d"
        _, updated_run = _request(base, "GET", f"/api/v2/runs/{run['run_id']}")
        assert updated_run["quality_gates"][-1]["gate_id"] == "geometry"
        status, _ = _request(
            base,
            "POST",
            f"/api/v2/internal/runs/{run['run_id']}/agent-events",
            {
                "event_type": "gate_result",
                "agent_role": "quality_reviewer",
                "stage": "inspect_3d",
                "payload": {
                    "gate_id": "texture-quality",
                    "title": "Texture requires review",
                    "summary": "Feature preservation did not pass.",
                    "status": "failed",
                    "required": True,
                    "diagnostics": ["eye feature shifted"],
                    "gateway_job_id": "job_artifact1234",
                },
            },
            token="event-secret",
        )
        assert status == 202
        _, reviewed_run = _request(base, "GET", f"/api/v2/runs/{run['run_id']}")
        assert reviewed_run["status"] != "awaiting_human_review"
        assert reviewed_run["review_tasks"] == []
        assert reviewed_run["quality_gates"][-1]["gate_id"] == "texture-quality"
        assert reviewed_run["quality_gates"][-1]["status"] == "failed"
        _, reviewed_manifest = _request(base, "GET", f"/api/v2/runs/{run['run_id']}/viewer-manifest")
        assert reviewed_manifest["human_review"]["active"] is None
        assert next(
            item for item in reviewed_manifest["assets"] if item["asset_id"] == "artifact_model1234"
        )["review_relevant"] is False
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_agent_event_ingress_rejects_missing_token(settings) -> None:
    server = create_server(settings, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        _, project = _request(base, "POST", "/api/v2/projects", {"mode": "text", "prompt": "paper box"})
        _, run = _request(base, "POST", f"/api/v2/projects/{project['project_id']}/runs", {})
        with pytest.raises(HTTPError) as error:
            _request(base, "POST", f"/api/v2/internal/runs/{run['run_id']}/agent-events", {"event_type": "observation", "payload": {}})
        assert error.value.code == 401
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_user_continuation_delivers_reconciled_evidence_snapshot(settings) -> None:
    class RecordingAgent:
        available = True

        def __init__(self) -> None:
            self.command = None

        def submit_decision(self, external_run_id, command):
            assert external_run_id == "run_native1234"
            self.command = command
            return {"run_id": external_run_id}

    service = AgentWorkbenchService(settings)
    project = service.projects.create_project(mode="text", prompt="real dog papercraft", sources=[])
    run = service.projects.create_run(project["project_id"], execution_profile="mac_local")
    service.projects.update_run(
        run["run_id"],
        {
            "external_agent_run_id": "run_native1234",
            "gateway_jobs": ["job_artifact1234"],
            "artifacts": [
                {
                    "artifact_id": "artifact_model1234",
                    "name": "model.glb",
                    "uri": "evidence.glb",
                    "media_type": "model/gltf-binary",
                    "producer": {"tool": "shape.hunyuan3d_2mv", "job_id": "job_artifact1234"},
                }
            ],
            "quality_gates": [
                {"gate_id": "geometry", "stage": "inspect_3d", "status": "failed", "required": True}
            ],
            "agent_context": {
                "intent": "real dog papercraft",
                "sources": [{"artifact_id": "source_real1234", "gateway_path": "/allowed/dog.jpg"}],
                "permitted_tool_specs": [{"name": "shape.hunyuan3d_2mv", "version": "1.0.0"}],
                "capability_snapshot": {"toolset_sha256": "a" * 64, "gateway_profile": "mac_local"},
            },
        },
    )
    reviewed = service.orchestrator.open_human_review(
        run["run_id"],
        stage="inspect_3d",
        gate_ids=["geometry"],
        artifact_ids=["artifact_model1234"],
    )
    review = reviewed["review_tasks"][-1]
    recorder = RecordingAgent()
    service.agent = recorder
    service.apply_decision(
        run["run_id"],
        {
            "action": "continue_diagnostic",
            "stage": "inspect_3d",
            "review_id": review["review_id"],
            "note": "continue remaining product stages",
        },
    )

    assert recorder.command is not None
    context = recorder.command["continuation_context"]
    evidence = context["evidence_snapshot"]
    assert recorder.command["project_id"] == project["project_id"]
    assert recorder.command["stage"] == "design_papercraft"
    assert evidence["gateway_job_ids"] == ["job_artifact1234"]
    assert evidence["artifacts"][0]["artifact_id"] == "artifact_model1234"
    assert evidence["quality_gates"][0]["status"] == "failed"
    assert evidence["review_tasks"][0]["resolution"] == "continued_diagnostic"
    assert "run_native1234" not in evidence["gateway_job_ids"]
    assert review["review_id"] not in evidence["gateway_job_ids"]


def test_continuation_snapshot_keeps_reusable_artifacts_and_omits_capture_bulk(settings) -> None:
    service = AgentWorkbenchService(settings)
    project = service.projects.create_project(mode="video", prompt="apple", sources=[])
    run = service.projects.create_run(project["project_id"], execution_profile="dgx_cuda")
    service.projects.update_run(
        run["run_id"],
        {
            "artifacts": [
                {"artifact_id": "capture", "name": "normalized/frame_001.png", "kind": "image", "uri": "frame"},
                {"artifact_id": "log", "name": "command.log", "kind": "log", "uri": "log"},
                {"artifact_id": "manifest", "name": "hunyuan_mv_input_manifest.json", "kind": "report", "uri": "manifest"},
                {"artifact_id": "mesh", "name": "model/abstract_mesh.glb", "kind": "model", "uri": "mesh"},
                {"artifact_id": "layout", "name": "paper/layout.pdf", "kind": "manual", "uri": "layout"},
            ]
        },
    )

    from lowpoly_agent.service import _continuation_evidence_snapshot

    evidence = _continuation_evidence_snapshot(service.projects.get_run(run["run_id"]))

    assert [item["artifact_id"] for item in evidence["artifacts"]] == ["manifest", "mesh", "layout"]


def test_terminal_stage_uses_furthest_persisted_artifact() -> None:
    assert _furthest_artifact_stage(
        [{"name": "primitive_graph_assembled.json", "producer": {"tool": "abstract.plan"}}]
    ) == "design_papercraft"
    assert _furthest_artifact_stage(
        [
            {
                "artifact_id": "shape_test1234",
                "name": "shape.glb",
                "producer": {"tool": "shape.hunyuan3d_2mv"},
            },
            {
                "artifact_id": "manual_test1234",
                "name": "assembly_plan.json",
                "producer": {"tool": "manual.compile"},
            },
        ]
    ) == "print_assemble"


def test_failed_post_approval_agent_ack_does_not_downgrade_completed_run(settings) -> None:
    service = AgentWorkbenchService(settings)
    project = service.projects.create_project(mode="text", prompt="paper box", sources=[])
    run = service.projects.create_run(project["project_id"], execution_profile="mac_local")
    service.projects.update_run(
        run["run_id"],
        {"status": "completed", "final_claim_level": "fabrication_ready"},
    )

    service._handle_agent_terminal(
        run["run_id"],
        "nemohermes-decision-ack",
        {"status": "failed", "event": "run.failed", "error": "ack transport failed"},
    )

    assert service.get_run(run["run_id"])["status"] == "completed"


def test_failed_agentic_repair_run_opens_human_review(settings) -> None:
    service = AgentWorkbenchService(settings)
    project = service.projects.create_project(mode="text", prompt="paper apple", sources=[])
    run = service.projects.create_run(project["project_id"], execution_profile="dgx_cuda")
    service.projects.update_run(
        run["run_id"],
        {
            "status": "running",
            "agentic_loop": {
                "round": 1,
                "max_rounds": 2,
                "status": "planning",
                "history": [{"round": 1, "status": "planning"}],
            },
        },
    )

    service._handle_agent_terminal(
        run["run_id"],
        "nemohermes-repair-failed",
        {"status": "failed", "event": "run.failed", "error": "repair planner sandbox failed"},
    )

    persisted = service.projects.get_run(run["run_id"])
    assert persisted["status"] == "awaiting_human_review"
    assert persisted["agentic_loop"]["status"] == "human_review"
    assert persisted["agentic_loop"]["history"][-1]["status"] == "rejected"


def test_failed_repair_execution_can_start_remaining_round(settings, monkeypatch) -> None:
    service = AgentWorkbenchService(settings)
    project = service.projects.create_project(mode="text", prompt="paper apple", sources=[])
    run = service.projects.create_run(project["project_id"], execution_profile="dgx_cuda")
    base_plan = {"schema_version": "1.0", "run_id": run["run_id"], "nodes": []}
    service.projects.update_run(
        run["run_id"],
        {
            "status": "running",
            "external_agent_run_id": "nemoclaw-round1",
            "compiled_execution_plan": base_plan,
            "agent_execution_plan_sha256": "base-sha",
            "agent_context": {"intent": "paper apple"},
            "execution_policy": {"automatic_repair_enabled": True, "max_agentic_repair_rounds": 2},
            "agentic_loop": {
                "round": 1,
                "max_rounds": 2,
                "status": "executing",
                "history": [{"round": 1, "status": "executing"}],
            },
        },
    )
    service.agent = SimpleNamespace(
        available=True,
        submit_decision=lambda _run_id, _command: {"run_id": "nemoclaw-round2"},
    )
    monkeypatch.setattr(service, "_watch_agent_run", lambda *_args: None)

    assert service._request_agentic_repair(
        run["run_id"], trigger="tool_failure", diagnostics=["shape failed"],
    ) is True

    persisted = service.projects.get_run(run["run_id"])
    assert persisted["agentic_loop"]["round"] == 2
    assert persisted["agentic_loop"]["status"] == "planning"
    assert persisted["agentic_loop"]["history"][-2]["status"] == "failed"
    assert persisted["agentic_loop"]["history"][-1]["status"] == "planning"


def test_late_successful_agent_terminal_does_not_reopen_completed_run(settings) -> None:
    service = AgentWorkbenchService(settings)
    project = service.projects.create_project(mode="text", prompt="paper box", sources=[])
    run = service.projects.create_run(project["project_id"], execution_profile="mac_local")
    service.projects.update_run(
        run["run_id"],
        {"status": "completed", "final_claim_level": "fabrication_ready"},
    )

    service._handle_agent_terminal(
        run["run_id"],
        "nemohermes-late-terminal",
        {
            "status": "completed",
            "event": "run.completed",
            "output": json.dumps(
                {
                    "run_id": run["run_id"],
                    "status": "awaiting_approval",
                    "summary": "late duplicate terminal",
                    "gateway_job_ids": [],
                    "quality_gate_passed": True,
                    "claim_level": "fabrication_ready",
                    "diagnostics": [],
                }
            ),
        },
    )

    persisted = service.get_run(run["run_id"])
    assert persisted["status"] == "completed"
    assert persisted["final_claim_level"] == "fabrication_ready"


def test_late_failed_agent_terminal_does_not_reopen_cancelled_run(settings) -> None:
    service = AgentWorkbenchService(settings)
    project = service.projects.create_project(mode="text", prompt="paper box", sources=[])
    run = service.projects.create_run(project["project_id"], execution_profile="dgx_cuda")
    service.projects.update_run(
        run["run_id"],
        {
            "status": "cancelled",
            "agentic_loop": {
                "round": 1,
                "max_rounds": 2,
                "status": "planning",
                "history": [{"round": 1, "status": "planning"}],
            },
        },
    )

    service._handle_agent_terminal(
        run["run_id"],
        "nemohermes-late-failed",
        {"status": "failed", "event": "run.failed", "error": "late cancellation race"},
    )

    persisted = service.get_run(run["run_id"])
    assert persisted["status"] == "cancelled"
    assert persisted["agentic_loop"]["status"] == "planning"


def test_failed_agent_final_response_recovers_complete_server_gated_chain(settings) -> None:
    service = AgentWorkbenchService(settings)
    project = service.projects.create_project(mode="text", prompt="real apple", sources=[])
    run = service.projects.create_run(project["project_id"], execution_profile="dgx_cuda")
    required = ["media.prepare_text_views", *sorted(REQUIRED_PRODUCT_CHAIN_TOOLS)]
    jobs = []
    for index, tool in enumerate(required):
        artifact = {
            "artifact_id": f"artifact_{index:02d}real",
            "name": f"{tool.replace('.', '_')}.json",
            "media_type": "application/json",
            "producer": {"tool": tool, "job_id": f"tooljob_{index:02d}real"},
        }
        if tool == "quality.review":
            artifact["name"] = "reports/quality_report.json"
        if tool == "product.package":
            artifact["name"] = "package/product.zip"
            artifact["media_type"] = "application/zip"
        jobs.append(
            {
                "job_id": f"tooljob_{index:02d}real",
                "tool": tool,
                "status": "succeeded",
                "created_at": f"2026-07-18T00:00:{index:02d}+00:00",
                "artifacts": [artifact],
            }
        )

    class CompleteGateway:
        def list_run_jobs(self, run_id, *, limit):
            assert run_id == run["run_id"] and limit == 200
            return {"jobs": jobs}

        def get_job(self, job_id):
            return next(job for job in jobs if job["job_id"] == job_id)

        def artifact_content(self, artifact_id, *, max_bytes=None):
            quality_id = next(
                job["artifacts"][0]["artifact_id"]
                for job in jobs
                if job["tool"] == "quality.review"
            )
            assert artifact_id == quality_id
            return json.dumps(
                {"score": 82.0, "passes_70_target": True, "hard_failures": []}
            ).encode(), "application/json", False

    service.gateway = CompleteGateway()
    service._handle_agent_terminal(
        run["run_id"],
        "nemohermes-final-transport-failed",
        {"status": "failed", "event": "run.failed", "error": "final JSON transport failed"},
    )

    recovered = service.projects.get_run(run["run_id"])
    assert recovered["status"] == "awaiting_approval"
    assert recovered["final_claim_level"] == "fabrication_ready"
    assert recovered["quality_gates"][-1]["status"] == "passed"

    assert service._recover_completed_gateway_chain(run["run_id"], "server-dag") is True
    completion = [
        event for event in service.events.list(run["run_id"])
        if event["event_type"] == "completion"
    ][-1]
    assert completion["payload"]["title"] == "服务端确定性 DAG 完成全部必需 ToolJob"
    assert completion["payload"]["summary"] == "服务端确定性 DAG 完成全部必需 ToolJob"
    assert "NemoHermes" not in json.dumps(completion["payload"], ensure_ascii=False)


def test_malformed_terminal_json_recovers_diagnostic_chain_to_human_review(settings) -> None:
    service = AgentWorkbenchService(settings)
    project = service.projects.create_project(mode="video", prompt="real apple", sources=[])
    run = service.projects.create_run(project["project_id"], execution_profile="dgx_cuda")
    required = ["media.prepare_views", *sorted(REQUIRED_PRODUCT_CHAIN_TOOLS)]
    jobs = []
    for index, tool in enumerate(required):
        artifact = {
            "artifact_id": f"artifact_diag_{index:02d}",
            "name": f"{tool.replace('.', '_')}.json",
            "media_type": "application/json",
            "producer": {"tool": tool, "job_id": f"tooljob_diag_{index:02d}"},
        }
        if tool == "quality.review":
            artifact["name"] = "reports/quality_report.json"
        if tool == "product.package":
            artifact["name"] = "package/product.zip"
            artifact["media_type"] = "application/zip"
        jobs.append({
            "job_id": f"tooljob_diag_{index:02d}",
            "tool": tool,
            "status": "succeeded",
            "artifacts": [artifact],
        })
    service.projects.update_run(run["run_id"], {"gateway_jobs": [job["job_id"] for job in jobs]})

    class DiagnosticGateway:
        def list_run_jobs(self, run_id, *, limit):
            return {"jobs": jobs[:-2]}

        def get_job(self, job_id):
            return next(job for job in jobs if job["job_id"] == job_id)

        def artifact_content(self, artifact_id, *, max_bytes=None):
            quality = next(job for job in jobs if job["tool"] == "quality.review")
            assert artifact_id == quality["artifacts"][0]["artifact_id"]
            return json.dumps({
                "score": 77.0,
                "passes_70_target": False,
                "hard_failures": [],
            }).encode(), "application/json", False

    service.gateway = DiagnosticGateway()
    malformed = {
        "schema_version": "1.0",
        "project_id": project["project_id"],
        "run_id": run["run_id"],
        "status": "completed",
        "summary": "packaged",
        "gateway_job_ids": [job["job_id"] for job in jobs],
        "quality_gate_passed": False,
        "claim_level": "diagnostic",
        "diagnostics": {"quality_score": 77},
    }

    service._handle_agent_terminal(
        run["run_id"],
        "nemohermes-malformed-diagnostic",
        {"status": "completed", "output": json.dumps(malformed)},
    )
    service._handle_agent_terminal(
        run["run_id"],
        "nemohermes-malformed-diagnostic",
        {"status": "completed", "output": json.dumps(malformed)},
    )

    recovered = service.projects.get_run(run["run_id"])
    assert recovered["status"] == "awaiting_human_review"
    assert recovered["final_claim_level"] == "diagnostic"
    assert recovered["quality_gates"][-1]["status"] == "failed"
    assert recovered["review_tasks"][-1]["status"] == "open"
    assert len([gate for gate in recovered["quality_gates"] if gate["gate_id"].startswith("quality.review:")]) == 1


def test_final_approval_is_server_owned_and_does_not_dispatch_agent(settings) -> None:
    class NoDispatchAgent:
        available = True

        def submit_decision(self, *_args, **_kwargs):
            raise AssertionError("final approval must not dispatch another Agent run")

    service = AgentWorkbenchService(settings)
    project = service.projects.create_project(mode="text", prompt="apple", sources=[])
    run = service.projects.create_run(project["project_id"], execution_profile="dgx_cuda")
    service.projects.update_run(run["run_id"], {
        "status": "awaiting_approval",
        "current_stage": "print_assemble",
        "external_agent_run_id": "nemohermes-complete",
        "quality_gates": [{
            "gate_id": "quality.review:tooljob_complete",
            "stage": "print_assemble",
            "status": "passed",
            "required": True,
        }],
    })
    service.agent = NoDispatchAgent()

    approved = service.apply_decision(run["run_id"], {"action": "approve", "stage": "print_assemble"})

    assert approved["status"] == "completed"
    assert approved["final_claim_level"] == "fabrication_ready"


def test_quality_review_evidence_overrides_tool_execution_success(settings) -> None:
    service = AgentWorkbenchService(settings)

    class QualityGateway:
        def get_job(self, job_id):
            return {
                "job_id": job_id,
                "tool": "quality.review",
                "status": "succeeded",
                "artifacts": [{"artifact_id": "quality_report1234", "name": "reports/quality_report.json"}],
            }

        def artifact_content(self, artifact_id, *, max_bytes=None):
            assert artifact_id == "quality_report1234"
            return json.dumps({
                "score": 56.5,
                "passes_70_target": False,
                "hard_failures": ["semantic_degraded_single_segment"],
            }).encode(), "application/json", False

    service.gateway = QualityGateway()
    evidence = service._quality_review_evidence(["quality_job1234"])

    assert evidence["status"] == "failed"
    assert evidence["score"] == 56.5
    assert evidence["diagnostics"] == ["semantic_degraded_single_segment"]


def test_new_tool_job_supersedes_only_older_output_from_same_tool() -> None:
    existing = [
        {
            "artifact_id": "texture_old1234",
            "producer": {"tool": "texture.hunyuan3d_paint", "job_id": "job_old1234"},
        },
        {
            "artifact_id": "shape_kept1234",
            "producer": {"tool": "shape.hunyuan3d_2mv", "job_id": "job_shape1234"},
        },
    ]
    reconciled_jobs = [
        {
            "job_id": "job_new1234",
            "artifacts": [
                {
                    "artifact_id": "texture_new1234",
                    "producer": {"tool": "texture.hunyuan3d_paint", "job_id": "job_new1234"},
                }
            ],
        }
    ]

    updated = _supersede_replaced_artifacts(existing, reconciled_jobs)

    assert len(updated) == 2
    assert updated[0]["superseded_by_job_id"] == "job_new1234"
    assert "superseded_by_job_id" not in updated[1]


def test_run_gateway_job_query_recovers_texture_triplet(settings) -> None:
    service = AgentWorkbenchService(settings)
    project = service.projects.create_project(mode="text", prompt="recover paint", sources=[])
    run = service.projects.create_run(project["project_id"], execution_profile="mac_local")
    service.projects.update_run(run["run_id"], {"status": "awaiting_human_review"})
    created = "2026-07-15T05:49:37+00:00"
    shape_artifact = {
        "artifact_id": "artifact_shape_base1234",
        "name": "shape.glb",
        "uri": "file:///fixture/shape.glb",
        "media_type": "model/gltf-binary",
        "size_bytes": 1024,
        "sha256": "shape",
        "producer": {"tool": "shape.hunyuan3d_2mv", "job_id": "job_shape_recovered1234"},
    }
    paint_artifacts = [
        {
            "artifact_id": "artifact_texture_map1234",
            "name": "paint_texture_atlas.png",
            "uri": "file:///fixture/paint_texture_atlas.png",
            "media_type": "image/png",
            "size_bytes": 2048,
            "sha256": "atlas",
            "producer": {"tool": "texture.hunyuan3d_paint", "job_id": "job_paint_recovered1234"},
        },
        {
            "artifact_id": "artifact_texture_glb1234",
            "name": "paint_textured.glb",
            "uri": "file:///fixture/paint_textured.glb",
            "media_type": "model/gltf-binary",
            "size_bytes": 4096,
            "sha256": "textured",
            "producer": {"tool": "texture.hunyuan3d_paint", "job_id": "job_paint_recovered1234"},
        },
    ]
    FakeGatewayHandler.run_jobs = [
        {
            "job_id": "job_shape_recovered1234", "tool": "shape.hunyuan3d_2mv", "tool_version": "1.0.0",
            "profile": "mac_local", "status": "succeeded", "created_at": created, "progress": 1.0,
            "artifacts": [shape_artifact], "diagnostics": [], "error": None,
            "provenance": {"client_request_id": f"{run['run_id']}:shape:1"},
        },
        {
            "job_id": "job_paint_recovered1234", "tool": "texture.hunyuan3d_paint", "tool_version": "1.0.0",
            "profile": "mac_local", "status": "succeeded", "created_at": created, "progress": 1.0,
            "artifacts": paint_artifacts, "diagnostics": [], "error": None,
            "provenance": {"client_request_id": f"{run['run_id']}:texture:1"},
        },
    ]
    server = create_server(settings, host="127.0.0.1", port=0, service=service)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        _, ledger = _request(base, "GET", f"/api/v2/runs/{run['run_id']}/gateway-jobs")
        assert ledger["count"] == 2
        assert ledger["texture_artifact_contract"]["association_status"] == "passed"
        _, manifest = _request(base, "GET", f"/api/v2/runs/{run['run_id']}/viewer-manifest")
        roles = {asset["artifact_role"] for asset in manifest["assets"]}
        assert {"base_geometry", "texture_map", "textured_geometry"} <= roles
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_texture_contract_associates_final_textured_mesh_with_final_abstract_geometry() -> None:
    artifacts = [
        {
            "artifact_id": "artifact_shape_base1234",
            "name": "shape.glb",
            "media_type": "model/gltf-binary",
            "producer": {"tool": "shape.hunyuan3d_2mv"},
        },
        {
            "artifact_id": "artifact_final_abstract1234",
            "name": "model/abstract_mesh.glb",
            "media_type": "model/gltf-binary",
            "producer": {"tool": "abstract.build"},
        },
        {
            "artifact_id": "artifact_texture_map1234",
            "name": "paint_texture_atlas.png",
            "media_type": "image/png",
            "producer": {"tool": "texture.hunyuan3d_paint"},
        },
        {
            "artifact_id": "artifact_final_textured1234",
            "name": "model/textured_abstract_mesh.glb",
            "media_type": "model/gltf-binary",
            "producer": {"tool": "texture.hunyuan3d_paint"},
        },
    ]

    contract = _texture_artifact_contract(artifacts)

    assert contract["association_status"] == "passed"
    assert contract["base_geometry_artifact_ids"] == ["artifact_final_abstract1234"]
    assert contract["input_geometry_role"] == "final_papercraft_abstract_geometry"


def test_long_text_view_is_truncated_but_download_is_complete(settings) -> None:
    server = create_server(settings, host="127.0.0.1", port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        _, preview, headers = _request_bytes(base, "/api/v2/gateway-artifacts/artifact_longtext1234/view")
        _, download, download_headers = _request_bytes(base, "/api/v2/gateway-artifacts/artifact_longtext1234/download")
        assert headers["X-Content-Truncated"] == "true"
        assert int(headers["X-Preview-Limit"]) == settings.text_preview_max_bytes
        assert len(preview) < len(FakeGatewayHandler.long_text)
        assert b"Preview truncated" in preview
        assert download_headers["X-Content-Truncated"] == "false"
        assert download_headers["X-Artifact-Sha256"] == "fixture-long-report"
        assert download == FakeGatewayHandler.long_text
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_run_chat_is_read_only_and_bound_to_current_run(settings) -> None:
    service = AgentWorkbenchService(settings)
    project = service.create_project(mode="text", prompt="paper fox", files=[])
    run = service.projects.create_run(project["project_id"], execution_profile="dgx_cuda")
    service.projects.update_run(run["run_id"], {"status": "running", "current_stage": "inspect_3d"})
    captured = {}

    class ReadOnlyHermes:
        available = True

        def converse(self, prompt, *, expected_run_id):
            captured["prompt"] = prompt
            captured["run_id"] = expected_run_id
            return {
                "schema_version": "1.0",
                "run_id": expected_run_id,
                "intent": "progress",
                "reply": "当前处于 3D 检查阶段，原制作流程仍在运行。",
                "ui_action": "open_progress",
                "read_only": True,
            }

    service.agent = ReadOnlyHermes()
    before = json.dumps(service.projects.get_run(run["run_id"]), sort_keys=True)
    server = create_server(settings, host="127.0.0.1", port=0, service=service)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        status, response = _request(
            base,
            "POST",
            f"/api/v2/runs/{run['run_id']}/chat",
            {"message": "现在做到哪里了？"},
        )
        assert status == 200
        assert response["intent"] == "progress"
        assert response["ui_action"] == "open_progress"
        assert captured["run_id"] == run["run_id"]
        assert '"status":"running"' in captured["prompt"]
        assert json.dumps(service.projects.get_run(run["run_id"]), sort_keys=True) == before
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
