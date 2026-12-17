from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from lowpoly_agent.agent_adapter import AgentAdapterError, NemoHermesDagAdapter, _extract_terminal_json
from lowpoly_agent.nemohermes_dag import (
    MULTIAGENT_ROLES,
    compile_nemohermes_continuation_prompt,
    compile_nemohermes_run_prompt,
)
from test_hermes_native import _command


def test_prompt_requires_privacy_routed_hybrid_agentd_dag() -> None:
    prompt = compile_nemohermes_run_prompt(_command())
    assert "MANDATORY MULTIAGENT DAG" in prompt
    assert "agentd_dag_create" in prompt
    assert "agentd_dag_execute" in prompt
    assert "agentd_dag_status" in prompt
    assert "qwen-local" in prompt
    assert "stepfun" in prompt
    assert "PRIVACY-FIRST HYBRID INFERENCE CONTRACT" in prompt
    assert "--arguments-file /tmp/lowpoly_dag_create.json" in prompt
    assert "status=planned" in prompt
    assert "EXECUTION_PLAN_TEMPLATE" in prompt
    assert '"planning_reports"' in prompt
    assert "execution_plan=<the completed ExecutionPlan object>" in prompt
    assert "media.prepare_text_views for a text-mode project" in prompt
    assert "Never propose papercraft.pipeline" in prompt
    assert "at most 1200 characters" in prompt
    assert "Do not call terminal" in prompt
    assert "Product BFF owns the persistent ToolJob DAG" in prompt
    assert "Do not execute Shape, segmentation, texture" in prompt
    for role in MULTIAGENT_ROLES:
        assert role["id"] in prompt
        assert role["agent"] in prompt
    assert '"reconstruction_evidence"' in prompt
    assert '"model":"stepfun"' in prompt
    assert '"privacy_scope":"sanitized"' in prompt
    assert '"fabrication_engineer"' in prompt
    assert prompt.count('"depends_on":["reconstruction_evidence"]') == 3
    assert '"depends_on":["reconstruction_specialist","fabrication_engineer","quality_private_reviewer"]' in prompt
    assert "fork-join team" in prompt
    assert '"output_schema"' in prompt
    tasks = prompt.split("\nDAG_CREATE_ARGUMENTS\n", 1)[1].split("\n\nPRODUCT_REQUEST", 1)[0]
    payload = __import__("json").loads(tasks)
    assert all(task["max_turns"] == 4 for task in payload["tasks"])
    assert "Once is_running=false, never poll the DAG again" in prompt
    external = [task for task in payload["tasks"] if task["model"] == "stepfun"]
    assert {task["id"] for task in external} == {"reconstruction_specialist", "quality_reviewer"}
    assert all("PRIVATE_PRODUCT_REQUEST" not in task["description"] for task in external)
    assert all(task["metadata"]["privacy_scope"] == "sanitized" for task in external)
    assert all(task["agent"] == "opencode" for task in external)
    assert all(task["metadata"]["fallback_agent"] == "claude-code" for task in external)
    assert all(
        task["metadata"]["fallback_on"] == ["execution_error", "schema_error", "timeout"]
        for task in external
    )
    task_by_id = {task["id"]: task for task in payload["tasks"]}
    assert task_by_id["reconstruction_evidence"]["depends_on"] == []
    assert {
        task_id for task_id, task in task_by_id.items()
        if task["depends_on"] == ["reconstruction_evidence"]
    } == {"reconstruction_specialist", "fabrication_engineer", "quality_private_reviewer"}
    assert task_by_id["quality_reviewer"]["depends_on"] == [
        "reconstruction_specialist", "fabrication_engineer", "quality_private_reviewer"
    ]
    assert {
        task_by_id[task_id]["agent"]
        for task_id in ("reconstruction_specialist", "fabrication_engineer", "quality_private_reviewer")
    } == {"opencode", "codex", "claude-code"}


def test_prompt_rejects_nonlocal_model() -> None:
    with pytest.raises(ValueError, match="qwen-local"):
        compile_nemohermes_run_prompt(_command(), model="cloud-model")


def test_continuation_reuses_completed_dag_and_exposes_only_domain_controls() -> None:
    command = {
        **_command(),
        "external_agent_run_id": "nemohermes_existing1234",
        "decision": {"action": "rerun", "review_id": "review_real1234"},
        "continuation_context": {
            "permitted_tool_specs": [{"name": "shape.hunyuan3d_2mv", "version": "1.0.0"}],
            "evidence_snapshot": {
                "gateway_job_ids": ["tooljob_capture1234"],
                "artifacts": [
                    {
                        "artifact_id": "artifact_manifest1234",
                        "name": "hunyuan_mv_input_manifest.json",
                        "uri": "http://gateway/v1/artifacts/artifact_manifest1234/content",
                    }
                ],
            },
        },
    }

    prompt = compile_nemohermes_continuation_prompt(command)

    assert prompt.startswith("NEMOHERMES_CONTINUATION\n")
    assert "do not create or execute another DAG" in prompt
    assert "DAG_CREATE_ARGUMENTS" not in prompt
    assert "agentd_dag_create" not in prompt
    assert "papercraft_submit_job" in prompt
    assert "artifact_manifest1234" in prompt


def test_agentic_repair_continuation_creates_private_diagnose_step_advice_and_local_patch() -> None:
    command = {
        **_command(),
        "external_agent_run_id": "nemohermes_existing1234",
        "decision": {"action": "agentic_repair"},
        "continuation_context": {
            "permitted_tool_specs": [{"name": "shape.hunyuan3d_2mv", "version": "1.0.0"}],
            "evidence_snapshot": {"gateway_job_ids": ["tooljob_quality"], "artifacts": []},
            "base_execution_plan": {"schema_version": "1.0", "run_id": "run_real1234", "nodes": []},
            "base_plan_sha256": "a" * 64,
            "repair_round": 1,
        },
    }
    prompt = compile_nemohermes_continuation_prompt(command)
    assert prompt.startswith("NEMOHERMES_AGENTIC_REPAIR\n")
    assert "evidence_diagnostician" in prompt
    assert "repair_advisor" in prompt
    assert "repair_planner" in prompt
    assert prompt.count('"agent":"opencode"') == 2
    assert prompt.count('"agent":"claude-code"') == 0
    assert prompt.count('"agent":"codex"') == 1
    assert prompt.count('"depends_on":[]') == 1
    assert '"depends_on":["evidence_diagnostician"]' in prompt
    assert '"depends_on":["evidence_diagnostician","repair_advisor"]' in prompt
    assert "qwen-local" in prompt
    assert "stepfun" in prompt
    assert "Do not call any domain tool" in prompt
    assert "Retry capture only when the authoritative failed DAG node is capture" in prompt
    assert "never replace capture parameters" in prompt
    assert "status=patch_proposed" in prompt
    assert "DAG_CREATE_ARGUMENTS" in prompt
    assert "MANDATORY LOCAL MCP CALLS" in prompt
    assert "agentd --call agentd_dag_create --arguments-file /tmp/lowpoly_dag_create.json" in prompt
    assert 'agentd --call agentd_dag_execute --arguments-json \'{"dag_id":"lowpoly-run_real1234-repair-1"}\'' in prompt
    assert 'agentd --call agentd_dag_status --arguments-json \'{"dag_id":"lowpoly-run_real1234-repair-1"}\'' in prompt
    assert prompt.count('"max_turns":5') == 3
    assert prompt.count('"max_retries":0') == 3
    assert "never poll the repair DAG again" in prompt
    repair_tasks = __import__("json").loads(
        prompt.split("\nDAG_CREATE_ARGUMENTS\n", 1)[1].split("\n\nPRODUCT_REQUEST", 1)[0]
    )["tasks"]
    advisor = next(task for task in repair_tasks if task["id"] == "repair_advisor")
    assert advisor["agent"] == "opencode"
    assert advisor["metadata"]["fallback_agent"] == "claude-code"
    assert advisor["metadata"]["capability_class"] == "sanitized_failure_recovery_planning"


def test_agentic_repair_prompt_bounds_artifact_evidence() -> None:
    command = {
        **_command(),
        "external_agent_run_id": "nemohermes_existing1234",
        "decision": {"action": "agentic_repair"},
        "continuation_context": {
            "evidence_snapshot": {
                "diagnostics": ["tool_failed"],
                "gateway_job_ids": ["tooljob_failed"],
                "artifacts": [
                    {
                        "artifact_id": f"artifact_{index}",
                        "name": f"bulk_{index}.glb",
                        "uri": "http://internal/large/path",
                        "sha256": str(index).zfill(64),
                    }
                    for index in range(40)
                ],
            },
            "base_execution_plan": {"schema_version": "1.0", "run_id": "run_real1234", "nodes": []},
            "base_plan_sha256": "a" * 64,
            "repair_round": 1,
        },
    }

    prompt = compile_nemohermes_continuation_prompt(command)
    assert "http://internal/large/path" not in prompt
    assert sum(f"artifact_{index}" in prompt for index in range(40)) == 16


def test_terminal_json_is_extracted_from_cli_output() -> None:
    output = 'progress\n{"schema_version":"1.0","run_id":"run-1","status":"failed"}\n'
    assert _extract_terminal_json(output) == '{"schema_version":"1.0","run_id":"run-1","status":"failed"}'
    with pytest.raises(AgentAdapterError, match="HermesRunResult"):
        _extract_terminal_json("plain prose")


def test_adapter_health_and_mcp_probe_are_local(monkeypatch, tmp_path: Path) -> None:
    script = tmp_path / "nemohermes.js"
    script.write_text("// test", encoding="utf-8")
    adapter = NemoHermesDagAdapter(
        script,
        sandbox="hermes-agentd",
        state_root=tmp_path / "state",
        node_binary="python3",
    )

    def fake_cli(args: list[str], *, timeout: float):
        del timeout
        if args[-2:] == ["hermes-agentd", "status"]:
            return subprocess.CompletedProcess(args, 0, "Model: nvidia/Qwen3.6\nPhase: Ready\nInference: healthy\nHermes Agent: running\n", "")
        return subprocess.CompletedProcess(
            args,
            0,
            '{"jsonrpc":"2.0","id":1,"result":{"tools":[{"name":"agentd_dag_create"},{"name":"agentd_dag_execute"},{"name":"agentd_dag_status"}]}}\n',
            "",
        )

    monkeypatch.setattr(adapter, "_run_cli", fake_cli)
    assert adapter.health()["ok"] is True
    result = adapter.probe_mcp_runtime("agentd", ("agentd_dag_create", "agentd_dag_execute", "agentd_dag_status"))
    assert result["connected"] is True
    assert result["local_model"] == "qwen-local"


def test_adapter_health_ignores_nemohermes_ansi_formatting(monkeypatch, tmp_path: Path) -> None:
    script = tmp_path / "nemohermes.js"
    script.write_text("// test", encoding="utf-8")
    adapter = NemoHermesDagAdapter(
        script,
        sandbox="hermes-agentd",
        state_root=tmp_path / "state",
        node_binary="python3",
    )

    def fake_cli(args: list[str], *, timeout: float):
        del timeout
        return subprocess.CompletedProcess(
            args,
            0,
            "\x1b[2mModel:\x1b[0m nvidia/Qwen3.6\n"
            "\x1b[2mPhase:\x1b[0m Ready\n"
            "Inference: healthy\nHermes Agent: running\n",
            "",
        )

    monkeypatch.setattr(adapter, "_run_cli", fake_cli)
    assert adapter.health()["status"] == "available"
