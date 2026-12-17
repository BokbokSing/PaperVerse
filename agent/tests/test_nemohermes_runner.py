from __future__ import annotations

import importlib.util
import json
import sqlite3
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_nemohermes_until_terminal.py"
SPEC = importlib.util.spec_from_file_location("run_nemohermes_until_terminal", SCRIPT)
assert SPEC and SPEC.loader
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def _result(job_ids: list[str]) -> str:
    return runner.terminal_result(
        '{"schema_version":"1.0","project_id":"project_1","run_id":"run_1",'
        '"status":"awaiting_approval","gateway_job_ids":'
        + __import__("json").dumps(job_ids)
        + "}"
    )


def test_nonterminal_gateway_jobs_rejects_a_running_tooljob(monkeypatch) -> None:
    monkeypatch.setattr(runner, "gateway_job_status", lambda _job_id: "running")
    assert runner.nonterminal_gateway_jobs(_result(["tooljob_1"])) == ["tooljob_1"]


def test_nonterminal_gateway_jobs_accepts_only_terminal_tooljobs(monkeypatch) -> None:
    statuses = {"tooljob_1": "succeeded", "tooljob_2": "failed"}
    monkeypatch.setattr(runner, "gateway_job_status", statuses.__getitem__)
    assert runner.nonterminal_gateway_jobs(_result(list(statuses))) == []


def test_planning_result_needs_no_gateway_job() -> None:
    result = '{"status":"planned","gateway_job_ids":[]}'
    assert runner.nonterminal_gateway_jobs(result) == []


def test_agentic_repair_failure_may_be_diagnostic_without_domain_tooljobs() -> None:
    result = '{"status":"failed","gateway_job_ids":[]}'
    with __import__("pytest").raises(RuntimeError, match="at least one ToolJob"):
        runner.nonterminal_gateway_jobs(result)
    assert runner.nonterminal_gateway_jobs(
        result, allow_empty_diagnostic_failure=True,
    ) == []


def test_runner_starts_only_an_untouched_pending_planning_dag(monkeypatch) -> None:
    statuses = iter([
        {
            "is_running": False,
            "nodes": {
                "role_a": {"status": "pending", "attempts": 0},
                "role_b": {"status": "pending", "attempts": 0},
            },
        },
        {"is_running": True, "nodes": {"role_a": {"status": "running"}}},
    ])
    calls = []
    monkeypatch.setattr(runner, "agentd_dag_status", lambda _dag_id: next(statuses))
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda command, **_kwargs: calls.append(command)
        or runner.subprocess.CompletedProcess(command, 0, "{}", ""),
    )

    status = runner.ensure_agentd_dag_progress("lowpoly-run_real-repair-1")

    assert status["is_running"] is True
    assert len(calls) == 1
    assert "agentd_dag_execute" in calls[0]


def test_runner_creates_missing_staged_dag_then_starts_it(monkeypatch) -> None:
    statuses = iter([
        None,
        {"is_running": False, "nodes": {"role_a": {"status": "pending", "attempts": 0}}},
        {"is_running": True, "nodes": {"role_a": {"status": "running", "attempts": 1}}},
    ])
    calls = []
    monkeypatch.setattr(runner, "agentd_dag_status", lambda _dag_id: next(statuses))
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda command, **_kwargs: calls.append(command)
        or runner.subprocess.CompletedProcess(command, 0, "{}", ""),
    )

    status = runner.ensure_agentd_dag_progress("lowpoly-run_real-run")

    assert status["is_running"] is True
    assert len(calls) == 2
    assert "agentd_dag_create" in calls[0]
    assert "/tmp/lowpoly_dag_create.json" in calls[0]
    assert "agentd_dag_execute" in calls[1]


def test_runner_does_not_restart_a_touched_or_running_dag(monkeypatch) -> None:
    monkeypatch.setattr(
        runner,
        "agentd_dag_status",
        lambda _dag_id: {
            "is_running": False,
            "nodes": {"role_a": {"status": "pending", "attempts": 1}},
        },
    )
    monkeypatch.setattr(
        runner.subprocess,
        "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("must not execute")),
    )

    assert runner.ensure_agentd_dag_progress("lowpoly-run_real-repair-1")["is_running"] is False


def test_large_prompt_uses_argv_safe_file_transport(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(runner, "MAX_INLINE_PROMPT_BYTES", 8)
    monkeypatch.setattr(runner, "Path", lambda value: tmp_path / Path(value).name)
    prompt = "DAG_CREATE_ARGUMENTS\n" + "x" * 100

    envelope = runner.prompt_for_cli(prompt)

    assert prompt not in envelope
    staged = next(tmp_path.glob("lowpoly_hermes_prompt_*.txt"))
    assert staged.read_text(encoding="utf-8") == prompt
    assert oct(staged.stat().st_mode & 0o777) == "0o600"


def test_continuation_does_not_stage_or_require_a_new_dag(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(runner, "Path", lambda value: tmp_path / Path(value).name)

    runner.stage_dag_create_arguments("NEMOHERMES_CONTINUATION\nreuse exact artifacts")

    assert not (tmp_path / "lowpoly_dag_create.json").exists()


def test_realistic_continuation_stays_inline_for_policy_authorization(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    prompt = "NEMOHERMES_CONTINUATION\n" + ("evidence" * 8_300)

    assert len(prompt.encode("utf-8")) > 64 * 1024
    assert runner.prompt_for_cli(prompt) == prompt


def test_planning_cli_prompt_is_compact_and_uses_staged_dag() -> None:
    prompt = (
        'NEMOHERMES_RUN\nPRODUCT_REQUEST\n{"project_id":"project_real","run_id":"run_real"}'
        '\nDAG_CREATE_ARGUMENTS\n{"dag_id":"lowpoly-run_real-run","tasks":['
        + '{"description":"' + ('large evidence ' * 500) + '"}]}'
    )

    compact = runner.prompt_for_cli(prompt)

    assert len(compact) < 3000
    assert "large evidence" not in compact
    assert "agentd_agent_list" in compact
    assert "agentd_model_get" in compact
    assert '"agent_name":"stepfun"' in compact
    assert "--arguments-file /tmp/lowpoly_dag_create.json" in compact
    assert 'lowpoly-run_real-run' in compact


def test_oversized_prompt_envelope_carries_explicit_local_authorization(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    prompt = "NEMOHERMES_CONTINUATION\n" + ("evidence" * 13_000)

    envelope = runner.prompt_for_cli(prompt)

    assert "explicitly authorized reading this exact file" in envelope
    assert "local-only papercraft MCP proxy calls" in envelope


def test_resume_prompt_repeats_exact_terminal_contract() -> None:
    assert '"gateway_job_ids":["tooljob_..."]' in runner.CONTINUE_PROMPT
    assert "never new_tooljobs" in runner.CONTINUE_PROMPT
    assert "no markdown or prose" in runner.CONTINUE_PROMPT


def test_resume_prompt_rehydrates_exact_product_identity_and_request() -> None:
    original = (
        'NEMOHERMES_CONTINUATION\nPRODUCT_REQUEST\n'
        '{"schema_version":"1.0","project_id":"project_real","run_id":"run_real"}'
    )

    prompt = runner.continuation_prompt(original, project_id="project_real", run_id="run_real")

    assert "The only valid project_id is project_real" in prompt
    assert "The only valid run_id is run_real" in prompt
    assert original in prompt


def test_initial_run_resume_remains_planning_only() -> None:
    original = (
        'You are NemoHermes for a new product run\nPRODUCT_REQUEST\n'
        '{"project_id":"project_real","run_id":"run_real"}'
    )
    prompt = runner.continuation_prompt(original, project_id="project_real", run_id="run_real")
    assert "status=planned" in prompt
    assert "Do not call lowpoly_papercraft" in prompt
    assert "execution_plan" in prompt
    assert "planning_reports" in prompt
    assert "do not call terminal" in prompt


def test_coordinator_resume_is_compact_and_bound_to_existing_repair_dag() -> None:
    original = (
        'NEMOHERMES_AGENTIC_REPAIR\nPRODUCT_REQUEST\n'
        '{"project_id":"project_real","run_id":"run_real"}'
        '\nDAG_CREATE_ARGUMENTS\n'
        '{"dag_id":"lowpoly-run_real-repair-1","tasks":['
        + '{"description":"' + ('large evidence ' * 500) + '"}]}'
    )

    prompt = runner.coordinator_resume_prompt(
        original, project_id="project_real", run_id="run_real"
    )

    assert len(prompt) < 2000
    assert "large evidence" not in prompt
    assert "lowpoly-run_real-repair-1" in prompt
    assert "agentd_dag_create" in prompt
    assert "Do not call domain tools" in prompt
    assert "every node is still pending" in prompt
    assert "call agentd_dag_execute exactly once" in prompt
    assert "PlanPatch" in prompt


def test_coordinator_resume_uses_execution_plan_contract_for_initial_planning() -> None:
    original = (
        'You are NemoHermes, the only coordinator\nPRODUCT_REQUEST\n'
        '{"project_id":"project_real","run_id":"run_real"}'
        '\nDAG_CREATE_ARGUMENTS\n{"dag_id":"lowpoly-run_real-run","tasks":[]}'
    )

    prompt = runner.coordinator_resume_prompt(
        original, project_id="project_real", run_id="run_real"
    )

    assert "all five planning roles" in prompt
    assert "ExecutionPlan" in prompt


def test_expected_identity_ignores_contract_placeholders() -> None:
    prompt = (
        'schema {"project_id":"...","run_id":"..."}\n'
        'PRODUCT_REQUEST {"project_id":"project_real","run_id":"run_real"}'
    )

    assert runner.expected_result_identity(prompt) == ("project_real", "run_real")


def test_cross_run_terminal_result_is_rejected_before_job_lookup(monkeypatch) -> None:
    result = (
        '{"schema_version":"1.0","project_id":"project_other","run_id":"run_other",'
        '"status":"failed","gateway_job_ids":["tooljob_foreign"]}'
    )
    called = False

    def unexpected_lookup(_job_id: str):
        nonlocal called
        called = True
        return {}

    monkeypatch.setattr(runner, "gateway_job_record", unexpected_lookup)

    assert runner.result_identity_errors(
        result, project_id="project_real", run_id="run_real"
    ) == ["project_id mismatch", "run_id mismatch"]
    assert called is False


def test_foreign_gateway_job_is_rejected(monkeypatch) -> None:
    monkeypatch.setattr(
        runner,
        "gateway_job_record",
        lambda _job_id: {"dag_id": "run_other", "status": "succeeded"},
    )
    result = (
        '{"project_id":"project_real","run_id":"run_real",'
        '"status":"failed","gateway_job_ids":["tooljob_foreign"]}'
    )

    assert runner.foreign_gateway_jobs(result, run_id="run_real") == ["tooljob_foreign"]

def test_terminal_product_requires_quality_and_package_jobs(monkeypatch) -> None:
    records = {
        "tooljob_quality": {"tool": "quality.review", "status": "succeeded"},
        "tooljob_package": {"tool": "product.package", "status": "succeeded"},
    }
    monkeypatch.setattr(runner, "gateway_job_record", records.__getitem__)
    complete = (
        '{"status":"completed","gateway_job_ids":["tooljob_quality","tooljob_package"]}'
    )
    incomplete = '{"status":"completed","gateway_job_ids":["tooljob_quality"]}'

    assert runner.missing_required_terminal_tools(complete) == []
    assert runner.missing_required_terminal_tools(incomplete) == ["product.package"]


def test_failed_result_is_rejected_when_capture_manifest_is_now_succeeded(monkeypatch) -> None:
    records = {
        "tooljob_capture": {
            "tool": "media.prepare_text_views",
            "status": "succeeded",
            "artifacts": [{"name": "hunyuan_mv_input_manifest.json"}],
        }
    }
    monkeypatch.setattr(runner, "gateway_job_record", records.__getitem__)
    result = '{"status":"failed","gateway_job_ids":["tooljob_capture"]}'

    assert runner.productive_failed_result_tools(result) == ["media.prepare_text_views"]


def test_failed_result_without_reusable_capture_remains_terminal(monkeypatch) -> None:
    records = {
        "tooljob_capture": {
            "tool": "media.prepare_text_views",
            "status": "failed",
            "artifacts": [],
        }
    }
    monkeypatch.setattr(runner, "gateway_job_record", records.__getitem__)
    result = '{"status":"failed","gateway_job_ids":["tooljob_capture"]}'

    assert runner.productive_failed_result_tools(result) == []


def test_session_lookup_survives_hermes_message_compaction(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    database = tmp_path / ".hermes" / "runtime" / "state.db"
    database.parent.mkdir(parents=True)
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE messages (session_id TEXT, role TEXT, content TEXT, timestamp REAL)")
        connection.execute("CREATE TABLE sessions (id TEXT, source TEXT, started_at REAL)")
        connection.execute("INSERT INTO sessions VALUES ('session_compacted', 'cli', 120.0)")

    assert runner.find_session_id("original prompt was compacted", started_after=100.0) == "session_compacted"


def test_session_snapshot_exposes_progress_counters(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    database = tmp_path / ".hermes" / "runtime" / "state.db"
    database.parent.mkdir(parents=True)
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TABLE sessions (id TEXT, message_count INTEGER, tool_call_count INTEGER, "
            "api_call_count INTEGER, input_tokens INTEGER, output_tokens INTEGER)"
        )
        connection.execute("INSERT INTO sessions VALUES ('session_live', 3, 2, 8, 1200, 90)")

    assert runner.session_snapshot("session_live") == {
        "session_id": "session_live",
        "message_count": 3,
        "tool_call_count": 2,
        "api_call_count": 8,
        "input_tokens": 1200,
        "output_tokens": 90,
    }


def test_role_report_extracts_and_bounds_noisy_agent_output() -> None:
    output = (
        "sandbox logs before report\n```json\n"
        + json.dumps(
            {
                "summary": "use the canonical chain",
                "decisions": ["d" * 600] * 10,
                "risks": ["one risk"],
                "parameter_changes": {},
            }
        )
        + "\n```\nsandbox deleted"
    )

    report = runner._role_report(output, "reconstruction_specialist")

    assert report["summary"] == "use the canonical chain"
    assert len(report["decisions"]) == 4
    assert all(len(value) == 200 for value in report["decisions"])
    assert report["risks"] == ["one risk"]


def test_completed_agentd_dag_is_compiled_into_planned_result(monkeypatch) -> None:
    report = json.dumps(
        {"summary": "done", "decisions": [], "risks": [], "parameter_changes": {}}
    )
    roles = {
        role: {"status": "completed", "output": report}
        for role in (
            "reconstruction_evidence",
            "reconstruction_specialist",
            "fabrication_engineer",
            "quality_private_reviewer",
            "quality_reviewer",
        )
    }
    monkeypatch.setattr(
        runner,
        "agentd_dag_status",
        lambda _dag_id: {"is_running": False, "nodes": roles},
    )
    prompt = (
        'PRODUCT_REQUEST {"project_id":"project_real","run_id":"run_real"}'
        '\nDAG_CREATE_ARGUMENTS\n{"dag_id":"lowpoly-run_real-run","tasks":[]}'
        '\nEXECUTION_PLAN_TEMPLATE\n{"plan_id":"run_real:execution-plan:1",'
        '"planning_reports":{}}'
    )

    recovered = runner.planning_recovery_result(
        prompt, project_id="project_real", run_id="run_real"
    )
    payload = json.loads(recovered or "{}")

    assert payload["status"] == "planned"
    assert payload["gateway_job_ids"] == []
    assert set(payload["execution_plan"]["planning_reports"]) == {
        "reconstruction_specialist", "fabrication_engineer", "quality_reviewer"
    }


def test_completed_agentd_dag_recovers_house_template_for_mixed_language_intent(monkeypatch) -> None:
    report = json.dumps(
        {"summary": "done", "decisions": [], "risks": [], "parameter_changes": {}}
    )
    roles = {
        role: {"status": "completed", "output": report}
        for role in (
            "reconstruction_evidence", "reconstruction_specialist", "fabrication_engineer",
            "quality_private_reviewer", "quality_reviewer"
        )
    }
    monkeypatch.setattr(runner, "agentd_dag_status", lambda _dag_id: {"is_running": False, "nodes": roles})
    prompt = (
        'PRODUCT_REQUEST\ncontext\n{"project_id":"project_real","run_id":"run_real",'
        '"intent":"制作一个A-frame house建筑纸模"}'
        '\nDAG_CREATE_ARGUMENTS\n{"dag_id":"lowpoly-run_real-run","tasks":[]}'
        '\nEXECUTION_PLAN_TEMPLATE\n{"plan_id":"generic","planning_reports":{}}'
        '\nHOUSE_V22_EXECUTION_PLAN_TEMPLATE\n{"plan_id":"house","planning_reports":{}}'
    )

    recovered = runner.planning_recovery_result(prompt, project_id="project_real", run_id="run_real")
    payload = json.loads(recovered or "{}")

    assert payload["execution_plan"]["plan_id"] == "house"
    assert set(payload["execution_plan"]["planning_reports"]) == {
        "reconstruction_specialist", "fabrication_engineer", "quality_reviewer"
    }


def test_explicit_manufacturing_route_overrides_house_intent_heuristic() -> None:
    generic_prompt = (
        'PRODUCT_REQUEST\ncontext\n{"project_id":"project_real","run_id":"run_real",'
        '"intent":"house shaped object","manufacturing_route":"vsa_layer_a"}'
        '\nEXECUTION_PLAN_TEMPLATE\n{}'
    )
    house_prompt = generic_prompt.replace('"vsa_layer_a"', '"house_v22"')

    assert runner.product_request_prefers_house_v22(generic_prompt) is False
    assert runner.product_request_prefers_house_v22(house_prompt) is True


def test_completed_repair_dag_is_compiled_into_patch_proposal(monkeypatch) -> None:
    proposal = json.dumps({
        "reason": "quality evidence requires a retry", "observations": ["score below threshold"],
        "operations": [], "retry_nodes": ["quality"],
    })
    monkeypatch.setattr(runner, "agentd_dag_status", lambda _dag_id: {
        "is_running": False,
        "nodes": {
            "evidence_diagnostician": {"status": "completed", "output": "{}"},
            "repair_advisor": {"status": "completed", "output": "{}"},
            "repair_planner": {"status": "completed", "output": proposal},
        },
    })
    prompt = (
        "NEMOHERMES_AGENTIC_REPAIR\n"
        'PRODUCT_REQUEST {"project_id":"project_real","run_id":"run_real"}'
        '\nDAG_CREATE_ARGUMENTS\n{"dag_id":"lowpoly-run_real-repair-1","tasks":[]}'
        '\nPLAN_PATCH_TEMPLATE\n{"schema_version":"1.0","patch_id":"run_real:plan-patch:1",'
        '"run_id":"run_real","base_plan_sha256":"abc","reason":"x","observations":["x"],'
        '"operations":[],"retry_nodes":[]}'
    )
    recovered = runner.agentic_repair_recovery_result(prompt, project_id="project_real", run_id="run_real")
    payload = json.loads(recovered or "{}")
    assert payload["status"] == "patch_proposed"
    assert payload["plan_patch"]["retry_nodes"] == ["quality"]
    assert payload["gateway_job_ids"] == []


def test_empty_repair_planner_falls_back_to_authoritative_capture_retry(monkeypatch) -> None:
    monkeypatch.setattr(runner, "agentd_dag_status", lambda _dag_id: {
        "is_running": False,
        "nodes": {
            "evidence_diagnostician": {"status": "completed", "output": "{}"},
            "repair_advisor": {"status": "completed", "output": "{}"},
            "repair_planner": {"status": "completed", "output": ""},
        },
    })
    prompt = (
        "NEMOHERMES_AGENTIC_REPAIR\n"
        'PRODUCT_REQUEST {"project_id":"project_real","run_id":"run_real",'
        '"diagnostics":["execution DAG node capture failed: provider timeout"]}'
        '\nDAG_CREATE_ARGUMENTS\n{"dag_id":"lowpoly-run_real-repair-1","tasks":[]}'
        '\nBASE_EXECUTION_PLAN\n{"nodes":['
        '{"id":"capture","tool":"media.prepare_text_views"},'
        '{"id":"shape","tool":"shape.hunyuan3d_2mv"}]}'
        '\nPLAN_PATCH_TEMPLATE\n{"schema_version":"1.0","patch_id":"run_real:plan-patch:1",'
        '"run_id":"run_real","base_plan_sha256":"abc","reason":"x","observations":["x"],'
        '"operations":[],"retry_nodes":[]}'
    )

    recovered = runner.agentic_repair_recovery_result(
        prompt, project_id="project_real", run_id="run_real"
    )
    payload = json.loads(recovered or "{}")
    assert payload["status"] == "patch_proposed"
    assert payload["plan_patch"]["operations"] == []
    assert payload["plan_patch"]["retry_nodes"] == ["capture"]


def test_failed_repair_role_terminates_with_diagnostic_result(monkeypatch) -> None:
    monkeypatch.setattr(runner, "agentd_dag_status", lambda _dag_id: {
        "is_running": False,
        "nodes": {
            "evidence_diagnostician": {"status": "failed", "output": ""},
            "repair_advisor": {"status": "completed", "output": "{}"},
            "repair_planner": {"status": "completed", "output": "{}"},
        },
    })
    prompt = (
        "NEMOHERMES_AGENTIC_REPAIR\n"
        'PRODUCT_REQUEST {"project_id":"project_real","run_id":"run_real"}'
        '\nDAG_CREATE_ARGUMENTS\n{"dag_id":"lowpoly-run_real-repair-1","tasks":[]}'
    )

    recovered = runner.agentic_repair_recovery_result(
        prompt, project_id="project_real", run_id="run_real"
    )
    payload = json.loads(recovered or "{}")
    assert payload["status"] == "failed"
    assert payload["diagnostics"] == ["repair role evidence_diagnostician ended as failed"]


def test_repair_recovery_canonicalizes_stage_name_and_observation_string(monkeypatch) -> None:
    proposal = json.dumps({
        "reason": "provider DNS failure is retryable",
        "observations": "provider was unavailable during confirm_subject",
        "operations": [],
        "retry_nodes": ["confirm_subject"],
    })
    monkeypatch.setattr(runner, "agentd_dag_status", lambda _dag_id: {
        "is_running": False,
        "nodes": {
            "evidence_diagnostician": {"status": "completed", "output": "{}"},
            "repair_advisor": {"status": "completed", "output": "{}"},
            "repair_planner": {"status": "completed", "output": proposal},
        },
    })
    prompt = (
        "NEMOHERMES_AGENTIC_REPAIR\n"
        'PRODUCT_REQUEST {"project_id":"project_real","run_id":"run_real"}'
        '\nDAG_CREATE_ARGUMENTS\n{"dag_id":"lowpoly-run_real-repair-1","tasks":[]}'
        '\nBASE_EXECUTION_PLAN\n{"nodes":['
        '{"id":"capture","tool":"media.prepare_views"},'
        '{"id":"shape","tool":"shape.hunyuan3d_2mv"},'
        '{"id":"quality","tool":"quality.review"}]}'
        '\nPLAN_PATCH_TEMPLATE\n{"schema_version":"1.0","patch_id":"run_real:plan-patch:1",'
        '"run_id":"run_real","base_plan_sha256":"abc","reason":"x","observations":["x"],'
        '"operations":[],"retry_nodes":[]}'
    )

    recovered = runner.agentic_repair_recovery_result(
        prompt, project_id="project_real", run_id="run_real"
    )
    patch = json.loads(recovered or "{}")["plan_patch"]
    assert patch["observations"] == ["provider was unavailable during confirm_subject"]
    assert patch["retry_nodes"] == ["shape"]


def test_repair_recovery_prefers_authoritative_failed_dag_node(monkeypatch) -> None:
    proposal = json.dumps({
        "reason": "provider outage is retryable",
        "observations": "provider unavailable",
        "operations": [],
        "retry_nodes": [{"node_id": "tooljob_not_a_plan_node"}],
    })
    monkeypatch.setattr(runner, "agentd_dag_status", lambda _dag_id: {
        "is_running": False,
        "nodes": {
            "evidence_diagnostician": {"status": "completed", "output": "{}"},
            "repair_advisor": {"status": "completed", "output": "{}"},
            "repair_planner": {"status": "completed", "output": proposal},
        },
    })
    prompt = (
        "NEMOHERMES_AGENTIC_REPAIR\n"
        'PRODUCT_REQUEST {"project_id":"project_real","run_id":"run_real",'
        '"diagnostics":["execution DAG node texture failed: provider unavailable"]}'
        '\nDAG_CREATE_ARGUMENTS\n{"dag_id":"lowpoly-run_real-repair-1","tasks":[]}'
        '\nBASE_EXECUTION_PLAN\n{"nodes":['
        '{"id":"capture","tool":"media.prepare_views"},'
        '{"id":"shape","tool":"shape.hunyuan3d_2mv"},'
        '{"id":"texture","tool":"texture.hunyuan3d_paint"},'
        '{"id":"quality","tool":"quality.review"}]}'
        '\nPLAN_PATCH_TEMPLATE\n{"schema_version":"1.0","patch_id":"run_real:plan-patch:1",'
        '"run_id":"run_real","base_plan_sha256":"abc","reason":"x","observations":["x"],'
        '"operations":[],"retry_nodes":[]}'
    )

    recovered = runner.agentic_repair_recovery_result(
        prompt, project_id="project_real", run_id="run_real"
    )

    assert json.loads(recovered or "{}")["plan_patch"]["retry_nodes"] == ["texture"]
