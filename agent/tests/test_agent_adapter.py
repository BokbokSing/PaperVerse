from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from lowpoly_agent.agent_adapter import (
    AgentAdapterError,
    NemoHermesDagAdapter,
    UnconfiguredAgentAdapter,
    _extract_conversation_json,
    _extract_terminal_json,
)


def test_unconfigured_agent_fails_explicitly() -> None:
    adapter = UnconfiguredAgentAdapter()
    assert adapter.available is False
    with pytest.raises(AgentAdapterError):
        adapter.dispatch({"run_id": "run_test1234"})
    with pytest.raises(AgentAdapterError):
        adapter.submit_decision("external_test1234", {"run_id": "run_test1234"})
    assert adapter.health()["status"] == "not_configured"
    assert adapter.capabilities()["tools"] == []


def test_runner_diagnostics_stream_into_native_events(tmp_path: Path, monkeypatch) -> None:
    fake_cli = tmp_path / "fake_nemohermes.py"
    fake_cli.write_text(
        "import json, sys\n"
        "sys.stdin.read()\n"
        "print('LOWPOLY_DIAGNOSTIC ' + json.dumps({"
        "'kind':'stall_detected','created_at':'2026-07-19T02:00:00+00:00',"
        "'elapsed_seconds':180,'no_progress_seconds':180,'message_count':0,"
        "'tool_call_count':0,'api_call_count':9,'input_tokens':8000,'output_tokens':300}), "
        "file=sys.stderr, flush=True)\n"
        "print(json.dumps({'schema_version':'1.0','project_id':'project_test1234',"
        "'run_id':'run_test1234','status':'failed','summary':'test',"
        "'gateway_job_ids':['tooljob_test1234'],'quality_gate_passed':False,"
        "'claim_level':'diagnostic','diagnostics':[]}))\n",
        encoding="utf-8",
    )
    adapter = NemoHermesDagAdapter(
        fake_cli,
        sandbox="test-sandbox",
        state_root=tmp_path / "state",
        node_binary=sys.executable,
    )
    monkeypatch.setattr(adapter, "_sync_runtime_scripts", lambda: None)

    run = adapter._start("test prompt", product_run_id="run_test1234")
    deadline = time.monotonic() + 5
    while adapter.run_status(run["run_id"])["status"] not in {"completed", "failed"}:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    events = list(adapter.stream_events(run["run_id"]))

    diagnostic = next(event for event in events if event["event"] == "run.diagnostic")
    assert diagnostic["created_at"]
    assert diagnostic["diagnostic"]["kind"] == "stall_detected"
    assert diagnostic["diagnostic"]["api_call_count"] == 9
    assert adapter.run_status(run["run_id"])["diagnostic"]["no_progress_seconds"] == 180


def test_terminal_json_extraction_does_not_select_nested_execution_plan() -> None:
    result = {
        "schema_version": "1.0",
        "project_id": "project_real",
        "run_id": "run_real",
        "status": "planned",
        "gateway_job_ids": [],
        "quality_gate_passed": False,
        "claim_level": "diagnostic",
        "execution_plan": {
            "schema_version": "1.0",
            "run_id": "run_real",
            "plan_id": "run_real:execution-plan:1",
        },
    }

    extracted = json.loads(_extract_terminal_json(json.dumps(result)))

    assert extracted["status"] == "planned"
    assert extracted["project_id"] == "project_real"
    assert extracted["execution_plan"]["plan_id"] == "run_real:execution-plan:1"


def test_read_only_conversation_response_is_bound_to_expected_run() -> None:
    output = "diagnostic\n" + json.dumps({
        "schema_version": "1.0",
        "run_id": "run_real",
        "intent": "progress",
        "reply": "当前正在生成展开图。",
        "ui_action": "open_progress",
    })

    response = _extract_conversation_json(output, expected_run_id="run_real")

    assert response["run_id"] == "run_real"
    assert response["read_only"] is True
    assert response["ui_action"] == "open_progress"

    with pytest.raises(AgentAdapterError, match="valid read-only conversation"):
        _extract_conversation_json(output, expected_run_id="run_other")


def test_runtime_scripts_are_uploaded_before_a_new_run(monkeypatch, tmp_path: Path) -> None:
    cli = tmp_path / "nemohermes.js"
    cli.write_text("// test", encoding="utf-8")
    agent_root = tmp_path / "agent"
    scripts = agent_root / "scripts"
    scripts.mkdir(parents=True)
    for name in ("nemohermes_mcp_stdio_proxy.py", "run_nemohermes_until_terminal.py"):
        (scripts / name).write_text("# runtime", encoding="utf-8")
    monkeypatch.setenv("LOWPOLY_AGENT_ROOT", str(agent_root))
    adapter = NemoHermesDagAdapter(
        cli, sandbox="hermes-agentd", state_root=tmp_path / "state", node_binary="node",
    )
    calls: list[list[str]] = []
    monkeypatch.setattr(
        adapter, "_run_docker",
        lambda args, **_kwargs: calls.append(args) or __import__("subprocess").CompletedProcess(
            args, 0, "sandbox-container\n" if args[1] == "ps" else "", "",
        ),
    )
    monkeypatch.setattr(adapter, "_execute", lambda *_args: None)

    adapter._start("prompt", product_run_id="run_test")

    uploads = [args for args in calls if "cp" in args]
    assert len(uploads) == 2
    assert uploads[0][-1] == "sandbox-container:/sandbox/nemohermes_mcp_stdio_proxy.py"
    assert uploads[1][-1] == "sandbox-container:/sandbox/run_nemohermes_until_terminal.py"
