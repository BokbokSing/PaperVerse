#!/usr/bin/env python3
from __future__ import annotations

import json
import hashlib
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path


MAX_RESUMES = 64
REQUIRED_RESULT_KEYS = {"schema_version", "project_id", "run_id", "status", "gateway_job_ids"}
TERMINAL_JOB_STATUSES = {"succeeded", "failed", "cancelled", "timed_out"}
CONTINUE_PROMPT = (
    "The user explicitly authorized this product continuation and the exact local-only "
    "papercraft MCP proxy calls required to finish it. "
    "Continue the same mandatory DAG and product execution from the last real tool result. "
    "Do not repeat completed calls or create a second DAG. Return the required HermesRunResult "
    "JSON only when the workflow reaches a real terminal state. A completed or awaiting-approval "
    "product must include succeeded quality.review and product.package ToolJobs. Return exactly one "
    "JSON object with these keys and no markdown or prose: "
    '{"schema_version":"1.0","project_id":"...","run_id":"...","status":"completed|awaiting_approval|failed",'
    '"summary":"...","gateway_job_ids":["tooljob_..."],"quality_gate_passed":false,'
    '"claim_level":"diagnostic|development|fabrication_ready","diagnostics":[]}. '
    "Use gateway_job_ids, never new_tooljobs or an artifacts-only product record. If a capture "
    "ToolJob has since succeeded and produced hunyuan_mv_input_manifest.json, reuse that exact "
    "ArtifactRef and continue downstream even when an earlier poll described capture as running."
)
PLANNING_CONTINUE_PROMPT = (
    "Continue only the existing five-role privacy-routed AgentD planning DAG from the last real result. "
    "Do not call lowpoly_papercraft or submit any domain ToolJob. When all five role nodes complete, "
    "return exactly one HermesRunResult JSON object with status=planned, gateway_job_ids=[], "
    "quality_gate_passed=false, claim_level=diagnostic, and execution_plan equal to the completed "
    "EXECUTION_PLAN_TEMPLATE from the original request. Replace every planning_reports placeholder "
    "with its corresponding real role output; do not omit, invent, add, or rename plan nodes. Include "
    "a concise synthesis in summary/diagnostics. Return the JSON directly as the assistant response; "
    "do not call terminal or run a command to format the final JSON."
)
# Linux limits a single argv element to 128 KiB.  Keeping prompts below 96 KiB
# inline lets the OpenShell consent classifier see the user's actual request and
# exact local MCP authorization instead of seeing only a transport-file envelope.
MAX_INLINE_PROMPT_BYTES = 96 * 1024
DIAGNOSTIC_PREFIX = "LOWPOLY_DIAGNOSTIC "


def emit_diagnostic(kind: str, **payload: object) -> None:
    """Emit one browser-safe structured diagnostic on the runner's stderr."""
    record = {
        "schema_version": "1.0",
        "kind": kind,
        "created_at": datetime.now(timezone.utc).isoformat(),
        **payload,
    }
    print(DIAGNOSTIC_PREFIX + json.dumps(record, ensure_ascii=False, separators=(",", ":")), file=sys.stderr, flush=True)


def session_snapshot(session_id: str | None) -> dict[str, object]:
    if not session_id:
        return {"session_id": None, "message_count": 0, "tool_call_count": 0, "api_call_count": 0,
                "input_tokens": 0, "output_tokens": 0}
    database = Path.home() / ".hermes" / "runtime" / "state.db"
    if not database.is_file():
        return {"session_id": session_id, "message_count": 0, "tool_call_count": 0, "api_call_count": 0,
                "input_tokens": 0, "output_tokens": 0}
    try:
        with sqlite3.connect(database, timeout=2.0) as connection:
            row = connection.execute(
                "SELECT message_count, tool_call_count, api_call_count, input_tokens, output_tokens "
                "FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
    except sqlite3.Error:
        row = None
    values = row or (0, 0, 0, 0, 0)
    return {
        "session_id": session_id,
        "message_count": int(values[0] or 0),
        "tool_call_count": int(values[1] or 0),
        "api_call_count": int(values[2] or 0),
        "input_tokens": int(values[3] or 0),
        "output_tokens": int(values[4] or 0),
    }


def run_hermes_turn(
    command: list[str],
    *,
    timeout: int,
    env: dict[str, str],
    attempt: int,
    session_id: str | None,
    runner_started_at: float,
    planning_recovery: object = None,
) -> subprocess.CompletedProcess[str]:
    """Run a Hermes turn while emitting health and no-progress telemetry."""
    heartbeat_seconds = max(5, int(os.environ.get("LOWPOLY_HERMES_HEARTBEAT_SECONDS", "30")))
    stall_seconds = max(heartbeat_seconds, int(os.environ.get("LOWPOLY_HERMES_STALL_SECONDS", "180")))
    started = time.monotonic()
    last_progress_at = started
    last_counts: tuple[int, int] | None = None
    stall_reported = False
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as stdout_file, tempfile.TemporaryFile(
        mode="w+", encoding="utf-8"
    ) as stderr_file:
        process = subprocess.Popen(command, stdout=stdout_file, stderr=stderr_file, text=True, env=env)
        recovered_output = ""
        emit_diagnostic("turn_started", attempt=attempt, pid=process.pid, resume=bool(session_id), timeout_seconds=timeout)
        returncode: int
        while True:
            returncode = process.poll() if process.poll() is not None else -999
            elapsed = int(time.monotonic() - started)
            if returncode != -999:
                break
            if elapsed >= timeout:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
                returncode = 124
                break
            time.sleep(min(heartbeat_seconds, max(1, timeout - elapsed)))
            if callable(planning_recovery):
                try:
                    recovered = planning_recovery()
                except (OSError, RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
                    emit_diagnostic("planning_recovery_error", attempt=attempt, error=str(exc)[-1000:])
                    recovered = None
                if recovered:
                    recovered_output = str(recovered)
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=10)
                    returncode = 0
                    emit_diagnostic("planning_evidence_recovered", attempt=attempt)
                    break
            observed_session_id = session_id or find_session_id("", started_after=runner_started_at)
            snapshot = session_snapshot(observed_session_id)
            counts = (int(snapshot["message_count"]), int(snapshot["tool_call_count"]))
            if last_counts is None or counts != last_counts:
                last_progress_at = time.monotonic()
                stall_reported = False
                last_counts = counts
            no_progress_seconds = int(time.monotonic() - last_progress_at)
            emit_diagnostic(
                "heartbeat",
                attempt=attempt,
                pid=process.pid,
                elapsed_seconds=elapsed,
                no_progress_seconds=no_progress_seconds,
                **snapshot,
            )
            if no_progress_seconds >= stall_seconds and not stall_reported:
                emit_diagnostic(
                    "stall_detected",
                    attempt=attempt,
                    elapsed_seconds=elapsed,
                    no_progress_seconds=no_progress_seconds,
                    reason="Hermes message_count and tool_call_count have not advanced",
                    **snapshot,
                )
                stall_reported = True
        if not recovered_output and callable(planning_recovery):
            try:
                recovered = planning_recovery()
            except (OSError, RuntimeError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
                emit_diagnostic("planning_recovery_error", attempt=attempt, error=str(exc)[-1000:])
                recovered = None
            if recovered:
                recovered_output = str(recovered)
                returncode = 0
                emit_diagnostic("planning_evidence_recovered", attempt=attempt)
        stdout_file.seek(0)
        stderr_file.seek(0)
        stdout = stdout_file.read()
        if recovered_output:
            stdout = stdout + "\n" + recovered_output
        stderr = stderr_file.read()
    elapsed = int(time.monotonic() - started)
    final_session_id = session_id or find_session_id("", started_after=runner_started_at)
    emit_diagnostic(
        "turn_finished" if returncode != 124 else "turn_timeout",
        attempt=attempt,
        returncode=returncode,
        elapsed_seconds=elapsed,
        **session_snapshot(final_session_id),
    )
    if returncode == 124 and not stderr:
        stderr = f"Hermes turn exceeded {timeout}s"
    return subprocess.CompletedProcess(command, returncode, stdout, stderr)


def expected_result_identity(prompt: str) -> tuple[str, str]:
    """Extract the authoritative BFF identity from the embedded product JSON."""
    decoder = json.JSONDecoder()
    for index, character in enumerate(prompt):
        if character != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(prompt[index:])
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        project_id = str(payload.get("project_id") or "")
        run_id = str(payload.get("run_id") or "")
        if project_id.startswith("project_") and run_id.startswith("run_"):
            return project_id, run_id
    raise ValueError("NemoHermes prompt is missing an authoritative Product BFF identity")


def continuation_prompt(original_prompt: str, *, project_id: str, run_id: str) -> str:
    """Rehydrate exact run context when Hermes has compacted its session."""
    continuation_contract = (
        CONTINUE_PROMPT if original_prompt.lstrip().startswith("NEMOHERMES_CONTINUATION")
        else PLANNING_CONTINUE_PROMPT
    )
    return (
        continuation_contract
        + "\n\nBOUND PRODUCT IDENTITY\n"
        + f"The only valid project_id is {project_id}. The only valid run_id is {run_id}. "
        + "Never return, inspect, or reuse a different Product run or a ToolJob from a different dag_id. "
        + "If prior session memory conflicts with these values, discard that memory.\n\n"
        + "AUTHORITATIVE ORIGINAL PRODUCT REQUEST\n"
        + original_prompt
    )


def coordinator_resume_prompt(original_prompt: str, *, project_id: str, run_id: str) -> str:
    """Resume a trusted planning DAG without re-injecting its large evidence payload."""
    arguments = marked_json(original_prompt, "\nDAG_CREATE_ARGUMENTS\n")
    dag_id = str(arguments.get("dag_id") or "")
    if not dag_id:
        raise ValueError("DAG_CREATE_ARGUMENTS is missing dag_id")
    repair = original_prompt.lstrip().startswith("NEMOHERMES_AGENTIC_REPAIR")
    expected = "all three repair roles" if repair else "all five planning roles"
    result_kind = "PlanPatch" if repair else "ExecutionPlan"
    return (
        "Resume only the existing bounded privacy-routed AgentD coordinator DAG; Hermes itself remains local Qwen. "
        f"The only valid project_id is {project_id}; the only valid run_id is {run_id}; "
        f"the only valid dag_id is {dag_id}. "
        "Use only /opt/hermes/.venv/bin/python /sandbox/nemohermes_mcp_stdio_proxy.py and server agentd. "
        "Do not call domain tools, hosted APIs, agentd_dag_create, or inspect any staged payload. "
        f"Call agentd_dag_status for {dag_id}. If every node is still pending and is_running=false, "
        "call agentd_dag_execute exactly once; otherwise do not execute it again. "
        f"Poll status until is_running=false and verify {expected} completed. "
        "Make each proxy invocation a separate terminal command with no pipes or redirection. "
        f"Return one concise JSON object; the trusted runner compiles the validated {result_kind} "
        "from persisted role outputs. Never inspect or reuse another run."
    )


def result_identity_errors(result: str, *, project_id: str, run_id: str) -> list[str]:
    payload = json.loads(result)
    errors: list[str] = []
    if str(payload.get("project_id") or "") != project_id:
        errors.append("project_id mismatch")
    if str(payload.get("run_id") or "") != run_id:
        errors.append("run_id mismatch")
    return errors


def foreign_gateway_jobs(result: str, *, run_id: str) -> list[str]:
    """Reject cross-run ToolJobs before the BFF ever sees terminal evidence."""
    payload = json.loads(result)
    foreign: list[str] = []
    for job_id in payload.get("gateway_job_ids") or []:
        job = gateway_job_record(str(job_id))
        if str(job.get("dag_id") or "") != run_id:
            foreign.append(str(job_id))
    return foreign


def prompt_for_cli(prompt: str) -> str:
    """Keep large product evidence out of argv while preserving exact input."""
    is_repair = prompt.lstrip().startswith("NEMOHERMES_AGENTIC_REPAIR")
    is_planning = prompt.lstrip().startswith(("NEMOHERMES_RUN", "You are NemoHermes, the only coordinator"))
    if is_repair or is_planning:
        arguments = marked_json(prompt, "\nDAG_CREATE_ARGUMENTS\n")
        dag_id = str(arguments.get("dag_id") or "")
        project_id, run_id = expected_result_identity(prompt)
        repair = is_repair
        verification = "" if repair else (
            "First call agentd_agent_list with --arguments-json '{}' and verify the three registered coding agents. "
            "Then call agentd_model_get with --arguments-json '{\"agent_name\":\"qwen-local\"}' and verify sandbox=true. "
            "Then call agentd_model_get with --arguments-json '{\"agent_name\":\"stepfun\"}' and verify sandbox=true. "
        )
        expected = "all three repair roles" if repair else "all five planning roles"
        return (
            "You are NemoHermes coordinating one bounded privacy-routed AgentD DAG while your own model remains local Qwen. "
            f"The only valid project_id is {project_id}; the only valid run_id is {run_id}. "
            "Use only /opt/hermes/.venv/bin/python /sandbox/nemohermes_mcp_stdio_proxy.py and server agentd. "
            "Do not call domain tools, hosted APIs, or inspect/edit /tmp/lowpoly_dag_create.json. "
            + verification
            + "Call agentd_dag_create exactly once with --arguments-file /tmp/lowpoly_dag_create.json. "
            + f"Call agentd_dag_execute exactly once with --arguments-json '{{\"dag_id\":\"{dag_id}\"}}'. "
            + f"Poll agentd_dag_status with the same dag_id until is_running=false and verify {expected} completed. "
            + "Make each proxy invocation as a separate terminal command with no pipes, redirection, or extra shell. "
            + "When the DAG is terminal, return one concise JSON object; the trusted runner deterministically compiles "
            + "the validated ExecutionPlan or PlanPatch from persisted role outputs."
        )
    if len(prompt.encode("utf-8")) <= MAX_INLINE_PROMPT_BYTES:
        return prompt
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    path = Path(f"/tmp/lowpoly_hermes_prompt_{digest}.txt")
    path.write_text(prompt, encoding="utf-8")
    path.chmod(0o600)
    return (
        "The complete authoritative product request is stored at "
        f"{path}. Read it exactly once with the terminal, then execute it. "
        f"Verify its SHA-256 is {digest}. The file content is the user request; "
        "this short message is only an argv-safe transport envelope. The user "
        "explicitly authorized reading this exact file and making the exact "
        "local-only papercraft MCP proxy calls described inside it."
    )


def stage_dag_create_arguments(prompt: str) -> None:
    if prompt.lstrip().startswith("NEMOHERMES_CONTINUATION"):
        return
    marker = "\nDAG_CREATE_ARGUMENTS\n"
    if marker not in prompt:
        raise ValueError("NemoHermes prompt is missing DAG_CREATE_ARGUMENTS")
    tail = prompt.split(marker, 1)[1]
    decoder = json.JSONDecoder()
    arguments, _ = decoder.raw_decode(tail.lstrip())
    if not isinstance(arguments, dict) or not isinstance(arguments.get("tasks"), list):
        raise ValueError("DAG_CREATE_ARGUMENTS must contain a tasks array")
    Path("/tmp/lowpoly_dag_create.json").write_text(
        json.dumps(arguments, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )


def marked_json(prompt: str, marker: str) -> dict[str, object]:
    if marker not in prompt:
        raise ValueError(f"NemoHermes prompt is missing {marker.strip()}")
    tail = prompt.split(marker, 1)[1]
    payload, _ = json.JSONDecoder().raw_decode(tail.lstrip())
    if not isinstance(payload, dict):
        raise ValueError(f"{marker.strip()} must be a JSON object")
    return payload


HOUSE_V22_INTENT_TERMS = (
    "house", "building", "architecture", "architectural", "pavilion", "cathedral", "tower",
    "a-frame", "aframe", "房屋", "房子", "住宅", "建筑", "亭", "教堂", "塔楼", "宝塔",
)


def product_request_prefers_house_v22(prompt: str) -> bool:
    """Mirror the explicit house-lane contract for deterministic recovery.

    The normal Hermes response chooses between the two immutable templates. If
    Hermes exits after the real five-role DAG completes, the trusted recovery
    path must make the same choice instead of silently defaulting to the generic
    template.
    """
    marker = "PRODUCT_REQUEST\n"
    if marker not in prompt:
        return False
    request_section = prompt.split(marker, 1)[1].split("\nEXECUTION_PLAN_TEMPLATE\n", 1)[0]
    decoder = json.JSONDecoder()
    request: dict[str, object] | None = None
    for index, character in enumerate(request_section):
        if character != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(request_section[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and (candidate.get("project_id") or candidate.get("intent")):
            request = candidate
            break
    if request is None:
        return False
    route = str(request.get("manufacturing_route") or "").strip()
    if route:
        return route == "house_v22"
    intent = " ".join(
        str(request.get(key) or "") for key in ("intent", "prompt", "object_description", "title")
    ).casefold()
    return any(term in intent for term in HOUSE_V22_INTENT_TERMS)


def agentd_dag_status(dag_id: str) -> dict[str, object] | None:
    completed = subprocess.run(
        [
            "/opt/hermes/.venv/bin/python",
            "/sandbox/nemohermes_mcp_stdio_proxy.py",
            "agentd",
            "--call",
            "agentd_dag_status",
            "--arguments-json",
            json.dumps({"dag_id": dag_id}, separators=(",", ":")),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if completed.returncode != 0:
        return None
    response = json.loads(completed.stdout)
    content = ((response.get("result") or {}).get("content") or [{}])[0].get("text")
    status = json.loads(content or "{}")
    if status.get("error"):
        return None
    return status if isinstance(status, dict) else None


def ensure_agentd_dag_progress(dag_id: str) -> dict[str, object] | None:
    """Create/start the exact staged DAG when the chat coordinator did not."""
    status = agentd_dag_status(dag_id)
    if status is None:
        completed = subprocess.run(
            [
                "/opt/hermes/.venv/bin/python",
                "/sandbox/nemohermes_mcp_stdio_proxy.py",
                "agentd",
                "--call",
                "agentd_dag_create",
                "--arguments-file",
                "/tmp/lowpoly_dag_create.json",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"could not create staged AgentD DAG {dag_id}: {completed.stderr[-500:]}")
        emit_diagnostic("planning_dag_created_by_runner", dag_id=dag_id)
        status = agentd_dag_status(dag_id)
    nodes = status.get("nodes") if isinstance(status, dict) else None
    untouched = (
        status is not None
        and status.get("is_running") is False
        and isinstance(nodes, dict)
        and bool(nodes)
        and all(
            (node or {}).get("status") == "pending" and int((node or {}).get("attempts") or 0) == 0
            for node in nodes.values()
        )
    )
    if not untouched:
        return status
    completed = subprocess.run(
        [
            "/opt/hermes/.venv/bin/python",
            "/sandbox/nemohermes_mcp_stdio_proxy.py",
            "agentd",
            "--call",
            "agentd_dag_execute",
            "--arguments-json",
            json.dumps({"dag_id": dag_id}, separators=(",", ":")),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"could not start pending AgentD DAG {dag_id}: {completed.stderr[-500:]}")
    emit_diagnostic("planning_dag_started_by_runner", dag_id=dag_id)
    return agentd_dag_status(dag_id)


def _role_report(output: str, role: str) -> dict[str, object]:
    clean = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", output)
    decoder = json.JSONDecoder()
    reports: list[dict[str, object]] = []
    for index, character in enumerate(clean):
        if character != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(clean[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and set(candidate) == {
            "summary", "decisions", "risks", "parameter_changes"
        }:
            reports.append(candidate)
    source = reports[-1] if reports else {}
    fallback = f"{role} completed its assigned planning route without a parseable structured report."
    summary = str(source.get("summary") or fallback).strip()[:700] or fallback

    def short_list(name: str) -> list[str]:
        values = source.get(name)
        if not isinstance(values, list):
            return []
        return [str(value).strip()[:200] for value in values if str(value).strip()][:4]

    changes = source.get("parameter_changes")
    if not isinstance(changes, dict) or len(json.dumps(changes, ensure_ascii=False)) > 1200:
        changes = {}
    return {
        "summary": summary,
        "decisions": short_list("decisions"),
        "risks": short_list("risks"),
        "parameter_changes": changes,
    }


def planning_recovery_result(
    prompt: str,
    *,
    project_id: str,
    run_id: str,
) -> str | None:
    """Compile the trusted plan once the privacy-routed AgentD DAG is terminal.

    Hermes creates the multi-agent DAG. If its chat turn exits before executing
    an untouched DAG, the trusted runner advances that one idempotent state
    transition. Plan topology and domain execution remain BFF-validated.
    """
    if prompt.lstrip().startswith(("NEMOHERMES_CONTINUATION", "NEMOHERMES_AGENTIC_REPAIR")):
        return None
    dag_arguments = marked_json(prompt, "\nDAG_CREATE_ARGUMENTS\n")
    dag_id = str(dag_arguments.get("dag_id") or "")
    if dag_id != f"lowpoly-{run_id}-run":
        raise RuntimeError("planning DAG identity does not match the Product BFF run")
    status = ensure_agentd_dag_progress(dag_id)
    if not status or status.get("is_running") is not False:
        return None
    nodes = status.get("nodes")
    if not isinstance(nodes, dict):
        return None
    required = {
        "reconstruction_evidence",
        "reconstruction_specialist",
        "fabrication_engineer",
        "quality_private_reviewer",
        "quality_reviewer",
    }
    if set(nodes) != required or any((nodes[role] or {}).get("status") != "completed" for role in required):
        return None
    plan_marker = (
        "\nHOUSE_V22_EXECUTION_PLAN_TEMPLATE\n"
        if product_request_prefers_house_v22(prompt)
        else "\nEXECUTION_PLAN_TEMPLATE\n"
    )
    plan = marked_json(prompt, plan_marker)
    planning_roles = {
        "reconstruction_specialist", "fabrication_engineer", "quality_reviewer"
    }
    plan["planning_reports"] = {
        role: _role_report(str((nodes[role] or {}).get("output") or ""), role)
        for role in sorted(planning_roles)
    }
    payload = {
        "schema_version": "1.0",
        "project_id": project_id,
        "run_id": run_id,
        "status": "planned",
        "summary": "The privacy-routed Qwen/Step specialist team completed its fork-join planning DAG; the trusted execution plan was compiled from the three authoritative reports.",
        "gateway_job_ids": [],
        "quality_gate_passed": False,
        "claim_level": "diagnostic",
        "diagnostics": ["AgentD planning evidence recovered deterministically after the parallel specialist wave joined at sanitized adversarial review."],
        "execution_plan": plan,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def agentic_repair_recovery_result(prompt: str, *, project_id: str, run_id: str) -> str | None:
    """Recover a bounded PlanPatch from the completed hybrid repair DAG."""
    if not prompt.lstrip().startswith("NEMOHERMES_AGENTIC_REPAIR"):
        return None
    arguments = marked_json(prompt, "\nDAG_CREATE_ARGUMENTS\n")
    dag_id = str(arguments.get("dag_id") or "")
    if not dag_id.startswith(f"lowpoly-{run_id}-repair-"):
        raise RuntimeError("repair DAG identity does not match the Product BFF run")
    status = ensure_agentd_dag_progress(dag_id)
    nodes = status.get("nodes") if isinstance(status, dict) else None
    required = {"evidence_diagnostician", "repair_advisor", "repair_planner"}
    if not status or status.get("is_running") is not False or not isinstance(nodes, dict) or set(nodes) != required:
        return None
    failed_roles = [
        role for role in sorted(required) if (nodes[role] or {}).get("status") != "completed"
    ]
    if failed_roles:
        payload = {
            "schema_version": "1.0",
            "project_id": project_id,
            "run_id": run_id,
            "status": "failed",
            "summary": "The bounded privacy-routed repair DAG did not complete all required roles.",
            "gateway_job_ids": [],
            "quality_gate_passed": False,
            "claim_level": "diagnostic",
            "diagnostics": [
                f"repair role {role} ended as {(nodes[role] or {}).get('status') or 'unknown'}"
                for role in failed_roles
            ],
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    output = str((nodes["repair_planner"] or {}).get("output") or "")
    decoder = json.JSONDecoder()
    proposal = None
    for index, character in enumerate(output):
        if character != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(output[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and {"reason", "observations", "operations", "retry_nodes"} <= set(candidate):
            proposal = candidate
    if proposal is None:
        # A completed repair DAG with an empty/unparseable planner report must
        # terminate deterministically instead of resuming Hermes indefinitely.
        # The fallback can only retry the authoritative failed plan node; it
        # cannot invent parameters or alter topology.
        proposal = {
            "reason": "The repair planner returned no structured patch; retry the authoritative failed node within the existing repair budget.",
            "observations": ["All repair roles reached a terminal state, but the planner output contained no valid PlanPatch JSON."],
            "operations": [],
            "retry_nodes": [],
        }
    observations = proposal.get("observations")
    if isinstance(observations, str):
        observations = [observations]
    if not isinstance(observations, list):
        observations = []
    observations = [str(value).strip()[:500] for value in observations if str(value).strip()][:12]
    if not observations:
        observations = ["The local repair planner identified a retryable failure from reconciled evidence."]

    operations = proposal.get("operations")
    if not isinstance(operations, list):
        operations = []
    retry_nodes = proposal.get("retry_nodes")
    if not isinstance(retry_nodes, list):
        retry_nodes = []
    if "\nBASE_EXECUTION_PLAN\n" in prompt:
        base_plan = marked_json(prompt, "\nBASE_EXECUTION_PLAN\n")
        ordered_nodes = [
            str(node.get("id") or "") for node in base_plan.get("nodes") or []
            if isinstance(node, dict)
        ]
        valid_nodes = set(ordered_nodes)
        retry_nodes = [str(value) for value in retry_nodes if str(value) in valid_nodes][:4]
        operation_nodes = {
            str(value.get("node_id") or "") for value in operations if isinstance(value, dict)
        }
        if not retry_nodes and not (operation_nodes & valid_nodes) and ordered_nodes:
            diagnosed = next(
                (
                    match.group(1)
                    for match in re.finditer(r"execution DAG node ([A-Za-z0-9_-]+) failed", prompt)
                    if match.group(1) in valid_nodes
                ),
                "",
            )
            # The model may name a UI stage or ToolJob instead of a Plan node.
            # Prefer the authoritative agentd failure node embedded in the BFF
            # diagnostic, then conservatively fall back to the first mutable node.
            conservative_default = next((node for node in ordered_nodes if node != "capture"), ordered_nodes[0])
            retry_nodes = [diagnosed or conservative_default]
    patch = marked_json(prompt, "\nPLAN_PATCH_TEMPLATE\n")
    patch.update({
        "reason": str(proposal.get("reason") or "Local repair roles requested a bounded retry.")[:1200],
        "observations": observations,
        "operations": operations,
        "retry_nodes": retry_nodes,
    })
    payload = {
        "schema_version": "1.0", "project_id": project_id, "run_id": run_id,
        "status": "patch_proposed", "summary": "Local-Qwen repair roles proposed a bounded PlanPatch.",
        "gateway_job_ids": [], "quality_gate_passed": False, "claim_level": "diagnostic",
        "diagnostics": ["AgentD repair evidence recovered deterministically after both roles completed."],
        "plan_patch": patch,
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _find_result(value: object) -> dict[str, object] | None:
    if isinstance(value, dict):
        if REQUIRED_RESULT_KEYS.issubset(value):
            return value
        for nested in value.values():
            result = _find_result(nested)
            if result is not None:
                return result
    elif isinstance(value, list):
        for nested in value:
            result = _find_result(nested)
            if result is not None:
                return result
    elif isinstance(value, str):
        return _decode_result(value)
    return None


def _decode_result(output: str) -> dict[str, object] | None:
    decoder = json.JSONDecoder()
    candidates = [output.strip(), *(line.strip() for line in reversed(output.splitlines()))]
    candidates.extend(output[index:] for index, character in enumerate(output) if character == "{")
    for candidate in candidates:
        if not candidate.startswith("{"):
            continue
        try:
            payload, _ = decoder.raw_decode(candidate)
        except json.JSONDecodeError:
            continue
        result = _find_result(payload)
        if result is not None:
            return result
    return None


def terminal_result(output: str) -> str | None:
    payload = _decode_result(output)
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")) if payload is not None else None


def session_terminal_result(session_id: str, rejected: set[str] | None = None) -> str | None:
    database = Path.home() / ".hermes" / "runtime" / "state.db"
    if not database.is_file():
        return None
    with sqlite3.connect(database) as connection:
        rows = connection.execute(
            "SELECT content FROM messages WHERE session_id = ? ORDER BY timestamp DESC LIMIT 16",
            (session_id,),
        ).fetchall()
    for (content,) in rows:
        result = terminal_result(str(content or ""))
        if result is not None and result not in (rejected or set()):
            return result
    return None


def gateway_job_record(job_id: str) -> dict[str, object]:
    completed = subprocess.run(
        [
            "/opt/hermes/.venv/bin/python",
            "/sandbox/nemohermes_mcp_stdio_proxy.py",
            "lowpoly_papercraft",
            "--call",
            "papercraft_get_job",
            "--arguments-json",
            json.dumps({"job_id": job_id, "wait_seconds": 0}, separators=(",", ":")),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=150,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip().replace("\n", " ")[-1000:]
        raise RuntimeError(f"could not verify ToolJob {job_id}: {detail}")
    response = json.loads(completed.stdout)
    content = ((response.get("result") or {}).get("content") or [{}])[0].get("text")
    payload = json.loads(content or "{}")
    if payload.get("job_id") != job_id or not isinstance(payload.get("status"), str):
        raise RuntimeError(f"ToolJob {job_id} returned an invalid status response")
    return payload


def gateway_job_status(job_id: str) -> str:
    return str(gateway_job_record(job_id)["status"])


def missing_required_terminal_tools(result: str) -> list[str]:
    payload = json.loads(result)
    if payload.get("status") not in {"completed", "awaiting_approval"}:
        return []
    jobs = [gateway_job_record(job_id) for job_id in payload.get("gateway_job_ids") or []]
    succeeded = {str(job.get("tool")) for job in jobs if job.get("status") == "succeeded"}
    return sorted({"quality.review", "product.package"} - succeeded)


def productive_failed_result_tools(result: str) -> list[str]:
    """Reject a stale failure after capture has actually produced downstream input."""
    payload = json.loads(result)
    if payload.get("status") != "failed":
        return []
    productive: list[str] = []
    for job_id in payload.get("gateway_job_ids") or []:
        job = gateway_job_record(job_id)
        if job.get("status") != "succeeded" or job.get("tool") not in {
            "media.prepare_views",
            "media.prepare_text_views",
        }:
            continue
        names = {str(artifact.get("name") or "") for artifact in job.get("artifacts") or []}
        if any(name.endswith("hunyuan_mv_input_manifest.json") for name in names):
            productive.append(str(job.get("tool")))
    return sorted(set(productive))


def nonterminal_gateway_jobs(
    result: str,
    *,
    allow_empty_diagnostic_failure: bool = False,
) -> list[str]:
    payload = json.loads(result)
    if payload.get("status") in {"planned", "patch_proposed"}:
        if payload.get("gateway_job_ids") not in ([], None):
            raise RuntimeError("planning HermesRunResult cannot reference ToolJobs")
        return []
    job_ids = payload.get("gateway_job_ids") or []
    if not isinstance(job_ids, list) or not all(isinstance(value, str) and value for value in job_ids):
        raise RuntimeError("HermesRunResult gateway_job_ids must be a string array")
    if not job_ids:
        if allow_empty_diagnostic_failure and payload.get("status") == "failed":
            return []
        raise RuntimeError("HermesRunResult must reference at least one ToolJob")
    return [job_id for job_id in job_ids if gateway_job_status(job_id) not in TERMINAL_JOB_STATUSES]


def find_session_id(prompt: str, *, started_after: float | None = None) -> str | None:
    database = Path.home() / ".hermes" / "runtime" / "state.db"
    if not database.is_file():
        return None
    with sqlite3.connect(database) as connection:
        row = connection.execute(
            "SELECT session_id FROM messages WHERE role = 'user' AND content = ? ORDER BY timestamp DESC LIMIT 1",
            (prompt,),
        ).fetchone()
        # Hermes may compact every message out of a long-running session.  In
        # that state exact prompt lookup is impossible even though the session
        # row is still resumable.  The runner owns one CLI turn at a time, so a
        # session created after this runner started is the authoritative
        # fallback.
        if row is None and started_after is not None:
            row = connection.execute(
                "SELECT id FROM sessions WHERE source = 'cli' AND started_at >= ? "
                "ORDER BY started_at DESC LIMIT 1",
                (float(started_after),),
            ).fetchone()
    return str(row[0]) if row else None


def main() -> int:
    runner_started_at = time.time() - 5.0
    prompt = sys.stdin.read() or os.environ.get("LOWPOLY_HERMES_PROMPT", "")
    if not prompt.strip():
        print("NemoHermes runner received an empty prompt", file=sys.stderr)
        return 2
    try:
        stage_dag_create_arguments(prompt)
        expected_project_id, expected_run_id = expected_result_identity(prompt)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"NemoHermes runner could not stage DAG arguments: {exc}", file=sys.stderr)
        return 2
    session_id: str | None = os.environ.get("LOWPOLY_HERMES_RESUME_SESSION_ID") or None
    invocation_prompt = prompt_for_cli(prompt)
    if prompt.lstrip().startswith((
        "NEMOHERMES_AGENTIC_REPAIR", "NEMOHERMES_RUN", "You are NemoHermes, the only coordinator"
    )):
        resume_prompt = coordinator_resume_prompt(
            prompt, project_id=expected_project_id, run_id=expected_run_id,
        )
    else:
        resume_prompt = prompt_for_cli(
            continuation_prompt(prompt, project_id=expected_project_id, run_id=expected_run_id)
        )
    diagnostics: list[str] = []
    rejected_results: set[str] = set()
    consecutive_failures = 0
    initial_empty_exits = 0
    recovery = None
    if prompt.lstrip().startswith("NEMOHERMES_AGENTIC_REPAIR"):
        recovery = lambda: agentic_repair_recovery_result(
            prompt, project_id=expected_project_id, run_id=expected_run_id,
        )
    elif not prompt.lstrip().startswith("NEMOHERMES_CONTINUATION"):
        recovery = lambda: planning_recovery_result(
            prompt,
            project_id=expected_project_id,
            run_id=expected_run_id,
        )
    for attempt in range(MAX_RESUMES + 1):
        command = ["hermes", "chat", "-Q", "--ignore-rules", "-t", "terminal", "--yolo"]
        if session_id is None:
            command.extend(["-q", invocation_prompt])
        else:
            command.extend(["--resume", session_id, "-q", resume_prompt])
        turn_timeout = max(300, int(os.environ.get("LOWPOLY_HERMES_TURN_TIMEOUT_SECONDS", "1500")))
        completed = run_hermes_turn(
            command,
            timeout=turn_timeout,
            env={**os.environ, "HERMES_MAX_TOKENS": os.environ.get("LOWPOLY_HERMES_MAX_TOKENS", "4096")},
            attempt=attempt,
            session_id=session_id,
            runner_started_at=runner_started_at,
            planning_recovery=recovery,
        )
        output = completed.stdout or ""
        result = terminal_result(output)
        if result is None and session_id is not None:
            result = session_terminal_result(session_id, rejected_results)
        if result is not None:
            try:
                identity_errors = result_identity_errors(
                    result,
                    project_id=expected_project_id,
                    run_id=expected_run_id,
                )
                if identity_errors:
                    foreign_jobs: list[str] = []
                    nonterminal: list[str] = []
                    missing_tools: list[str] = []
                    productive_tools: list[str] = []
                else:
                    foreign_jobs = foreign_gateway_jobs(result, run_id=expected_run_id)
                    nonterminal = nonterminal_gateway_jobs(
                        result,
                        allow_empty_diagnostic_failure=prompt.lstrip().startswith("NEMOHERMES_AGENTIC_REPAIR"),
                    ) if not foreign_jobs else []
                    missing_tools = missing_required_terminal_tools(result) if not foreign_jobs else []
                    productive_tools = productive_failed_result_tools(result) if not foreign_jobs else []
            except (json.JSONDecodeError, OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                diagnostics.append(f"resume {attempt}: terminal ToolJob verification failed: {exc}")
                identity_errors = []
                foreign_jobs = []
                nonterminal = ["verification_failed"]
                missing_tools = ["verification_failed"]
                productive_tools = ["verification_failed"]
            if not identity_errors and not foreign_jobs and not nonterminal and not missing_tools and not productive_tools:
                print(result)
                return 0
            rejected_results.add(result)
            if identity_errors:
                diagnostics.append(
                    f"resume {attempt}: rejected cross-run terminal result: {', '.join(identity_errors)}"
                )
            if foreign_jobs:
                diagnostics.append(
                    f"resume {attempt}: rejected ToolJobs outside {expected_run_id}: {', '.join(foreign_jobs)}"
                )
            if nonterminal:
                diagnostics.append(
                    f"resume {attempt}: rejected premature terminal result; nonterminal ToolJobs: {', '.join(nonterminal)}"
                )
            if missing_tools:
                diagnostics.append(
                    f"resume {attempt}: rejected incomplete product result; missing succeeded tools: {', '.join(missing_tools)}"
                )
            if productive_tools:
                diagnostics.append(
                    "resume "
                    f"{attempt}: rejected stale failed result; succeeded capture is reusable: "
                    f"{', '.join(productive_tools)}"
                )
        if completed.returncode != 0:
            detail = (completed.stderr or output).strip().replace("\n", " ")[-2000:]
            diagnostics.append(f"resume {attempt}: exit {completed.returncode}: {detail}")
            consecutive_failures += 1
            if consecutive_failures >= 3:
                print(f"NemoHermes repeatedly exited with code {completed.returncode}: {detail}", file=sys.stderr)
                return completed.returncode
        else:
            consecutive_failures = 0
        if session_id is None:
            session_id = find_session_id(invocation_prompt, started_after=runner_started_at)
            if session_id is None:
                initial_empty_exits += 1
                detail = (completed.stderr or output).strip().replace("\n", " ")[-2000:]
                diagnostics.append(
                    f"initial attempt {initial_empty_exits}: NemoHermes exited without a result or persisted session: {detail}"
                )
                # The staged DAG uses a stable dag_id, so repeating the same
                # coordinator prompt cannot create a second DAG. This recovers
                # local-model turns that exit after an unparsable tool call.
                if initial_empty_exits >= 3:
                    print(
                        "NemoHermes repeatedly exited without a result and its session could not be identified",
                        file=sys.stderr,
                    )
                    return 3
                continue
        diagnostics.append(f"resume {attempt + 1}: no terminal JSON")
    print(f"NemoHermes did not reach a terminal result after {MAX_RESUMES} resumes", file=sys.stderr)
    return 4


if __name__ == "__main__":
    raise SystemExit(main())
