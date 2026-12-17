from __future__ import annotations

import hashlib
import json
import mimetypes
import re
import threading
import time
from pathlib import Path
from typing import Any

from .agent_adapter import AgentAdapterError, build_agent_adapter
from .config import AgentSettings
from .contracts import STAGES, ContractError, new_id, utc_now
from .domain_dag import planned_node_parameters
from .decision_store import DecisionStore
from .event_store import EventStore
from .execution_plan import (
    TOOL_OUTPUTS,
    ExecutionPlanError,
    apply_planning_parameter_changes,
    execution_plan_sha256,
    validate_execution_plan,
)
from .gateway_client import GatewayClient, GatewayError
from .hermes_native import (
    DEFAULT_REQUIRED_MCP_TOOLS,
    HermesNativeError,
    parse_hermes_run_result,
    project_native_event,
)
from .nemohermes_dag import REQUIRED_AGENTD_DAG_TOOLS
from .orchestrator import WorkbenchOrchestrator
from .plan_patch import PlanPatchError, compile_plan_patch
from .project_store import ProjectStore
from .viewer_manifest import artifact_role_for, compile_viewer_manifest


REPLACEABLE_ARTIFACT_TOOLS = {
    "media.prepare_views",
    "media.prepare_text_views",
    "shape.hunyuan3d_2mv",
    "segment.p3sam",
    "segment.partfield",
    "texture.hunyuan3d_paint",
    "abstract.plan",
    "abstract.build",
    "abstract.partfield_mc",
    "image.cross_view_cartoon_five",
    "connector.solve",
    "papercraft.cutplan",
    "papercraft.unfold",
    "manual.compile",
    "quality.review",
    "architecture.house_analyze",
    "papercraft.house_compile",
    "quality.house_review",
    "product.package",
    "papercraft.pipeline",
}

REQUIRED_PRODUCT_CHAIN_TOOLS = {
    "shape.hunyuan3d_2mv",
    "segment.p3sam",
    "abstract.plan",
    "abstract.build",
    "connector.solve",
    "papercraft.cutplan",
    "papercraft.unfold",
    "manual.compile",
    "texture.hunyuan3d_paint",
    "quality.review",
    "product.package",
}


class AgentWorkbenchService:
    def __init__(self, settings: AgentSettings):
        self.settings = settings
        settings.ensure_directories()
        self.projects = ProjectStore(settings.state_root)
        self.events = EventStore(settings.state_root)
        self.decisions = DecisionStore(settings.state_root)
        self.gateway = GatewayClient(
            settings.tool_gateway_url,
            token=settings.tool_gateway_token,
            timeout=settings.gateway_timeout_seconds,
            poll_seconds=settings.gateway_poll_seconds,
        )
        self.agent = build_agent_adapter(
            settings.nemohermes_path,
            sandbox=settings.nemohermes_sandbox,
            state_root=settings.state_root,
            timeout=settings.nemohermes_timeout_seconds,
            model=settings.agentd_model,
            agentd_mcp_server=settings.agentd_mcp_server,
            lowpoly_mcp_server=settings.lowpoly_mcp_server,
            node_binary=settings.nemohermes_node_binary,
        )
        self.orchestrator = WorkbenchOrchestrator(self.projects, self.events, self.decisions)
        self._gateway_reconcile_lock = threading.Lock()
        self._terminal_gateway_reconciled: set[str] = set()
        self._domain_dag_lock = threading.Lock()
        self._domain_dag_active: set[str] = set()
        self._domain_dag_cancel: dict[str, threading.Event] = {}
        for persisted_run in self.projects.list_runs():
            execution_dag = persisted_run.get("execution_dag")
            if isinstance(execution_dag, dict) and execution_dag.get("status") == "running":
                threading.Thread(
                    target=self._execute_domain_dag,
                    args=(str(persisted_run["run_id"]),),
                    daemon=True,
                    name=f"domain-dag-recover-{persisted_run['run_id']}",
                ).start()
                continue
            if str(persisted_run.get("status") or "") in {"preparing", "running"}:
                self._reconcile_orphaned_agent_run(persisted_run)

    def _reconcile_orphaned_agent_run(self, run: dict[str, Any]) -> None:
        """Converge a planning run whose host-side watcher did not survive restart.

        NemoHermes planning is launched by a process owned by the Product BFF.
        Once that process is gone, a persisted non-terminal external status is
        not proof that useful work is still progressing.  Keeping the Product
        Run in ``running`` would create a permanent false-progress state, so
        startup turns it into an explicit, recoverable human-review task.
        """

        run_id = str(run.get("run_id") or "")
        external_run_id = str(run.get("external_agent_run_id") or "")
        diagnostics = [
            "The Product BFF restarted before the local NemoHermes planning turn reached a terminal result.",
        ]
        if external_run_id:
            try:
                external = self.agent.run_status(external_run_id)
            except AgentAdapterError as exc:
                diagnostics.append(str(exc))
            else:
                external_status = str(external.get("status") or "")
                if (
                    str(run.get("status") or "") == "running"
                    and external_status in {"completed", "failed", "cancelled"}
                ):
                    threading.Thread(
                        target=self._handle_agent_terminal,
                        args=(run_id, external_run_id, external),
                        daemon=True,
                        name=f"agent-terminal-recover-{run_id}",
                    ).start()
                    return
                try:
                    self.agent.submit_decision(
                        external_run_id,
                        {
                            "run_id": run_id,
                            "decision": {"action": "stop"},
                        },
                    )
                except AgentAdapterError as exc:
                    diagnostics.append(f"Unable to cancel orphaned local planner: {exc}")

        self.orchestrator.open_human_review(
            run_id,
            stage=str(run.get("current_stage") or "provide_object"),
            diagnostics=diagnostics,
            title="协调进程已中断",
            summary="服务重启后无法安全恢复此前的本地规划进程。请选择重新运行或停止。",
        )
        self.projects.update_run(
            run_id,
            {
                "error": {
                    "code": "orphaned_agent_run",
                    "message": "The local NemoHermes planning process was interrupted by a Product BFF restart.",
                }
            },
        )

    def health(self) -> dict[str, Any]:
        gateway: dict[str, Any]
        try:
            gateway = {"status": "available", **self.gateway.health()}
        except GatewayError as exc:
            gateway = {"status": "unavailable", "code": exc.code, "message": str(exc)}
        agent = self._probe_agent()
        return {
            "ok": True,
            "service": "lowpoly-agent-workbench",
            "gateway": gateway,
            "agent": {
                "status": agent["status"],
                "agent_id": agent.get("agent_id"),
                "diagnostics": agent["diagnostics"],
            },
        }

    def capabilities(self, *, verify_runtime: bool = False) -> dict[str, Any]:
        gateway = self.gateway.capabilities()
        agent = self._probe_agent(allow_runtime_attestation=verify_runtime)
        registered = {str(item.get("name")): item for item in agent.get("tools", [])}
        dynamic_registration = agent.get("registration_mode") == "agentd_dynamic"
        effective_tools: list[dict[str, Any]] = []
        for item in gateway.get("tools", []):
            capability = dict(item)
            capability["gateway_available"] = bool(item.get("available"))
            diagnostics = list(item.get("diagnostics") or [])
            hermes_tool = registered.get(str(item.get("name")))
            if agent["status"] != "available":
                diagnostics.extend(agent["diagnostics"])
                capability["available"] = False
                capability["hermes_registered"] = False
            elif dynamic_registration:
                capability["hermes_registered"] = True
                capability["hermes_available"] = True
                capability["hermes_registration_mode"] = "agentd_dynamic"
                capability["version_source"] = "gateway_catalog"
                capability["available"] = bool(item.get("available"))
            elif hermes_tool is None:
                diagnostics.append("Hermes has not registered this Gateway tool")
                capability["available"] = False
                capability["hermes_registered"] = False
            elif hermes_tool.get("version") != item.get("version"):
                diagnostics.append(
                    "Hermes tool version mismatch: "
                    f"expected {item.get('version')!r}, got {hermes_tool.get('version')!r}"
                )
                capability["available"] = False
                capability["hermes_registered"] = True
            else:
                capability["hermes_registered"] = True
                capability["hermes_available"] = bool(hermes_tool.get("available"))
                if not hermes_tool.get("available"):
                    diagnostics.extend(str(value) for value in hermes_tool.get("diagnostics") or [])
                capability["available"] = bool(item.get("available") and hermes_tool.get("available"))
            capability["diagnostics"] = list(dict.fromkeys(str(value) for value in diagnostics if value))
            effective_tools.append(capability)
        available_count = sum(1 for item in effective_tools if item.get("available"))
        gateway = dict(gateway)
        gateway["tools"] = effective_tools
        gateway["agent"] = {
            "status": agent["status"],
            "role": agent.get("role"),
            "agent_id": agent.get("agent_id"),
            "toolset_sha256": agent.get("toolset_sha256"),
            "registration_mode": agent.get("registration_mode"),
            "mcp_server": agent.get("mcp_server"),
            "mcp_tools": agent.get("mcp_tools") or [],
            "diagnostics": agent["diagnostics"],
        }
        gateway["capability_closure"] = {
            "status": "passed" if effective_tools and available_count == len(effective_tools) else "failed",
            "available_tool_count": available_count,
            "tool_count": len(effective_tools),
            "all_tools_available": bool(effective_tools and available_count == len(effective_tools)),
        }
        return gateway

    def attest_agent(self) -> dict[str, Any]:
        """Verify both local MCP transports without starting a model turn."""
        agent = self._probe_agent(allow_runtime_attestation=True)
        return {
            "schema_version": "1.0",
            "status": agent["status"],
            "agent": {
                "agent_id": agent.get("agent_id"),
                "registration_mode": agent.get("registration_mode"),
                "mcp_server": agent.get("mcp_server"),
                "mcp_tools": agent.get("mcp_tools") or [],
                "agentd_mcp_server": agent.get("agentd_mcp_server"),
                "worker_model": agent.get("worker_model"),
                "runtime_attestations": agent.get("runtime_attestations") or {},
                "diagnostics": agent.get("diagnostics") or [],
            },
        }

    def create_project(
        self,
        *,
        mode: str,
        prompt: str,
        files: list[dict[str, Any]],
        manufacturing_route: str = "template",
        include_cross_view_cartoon: bool = False,
    ) -> dict[str, Any]:
        if mode == "text" and not prompt.strip():
            raise ContractError("text mode requires a prompt")
        if mode == "images" and not files:
            raise ContractError("images mode requires at least one image")
        if mode == "video" and not files:
            raise ContractError("video mode requires a video")
        project = self.projects.create_project(
            mode=mode,
            prompt=prompt,
            sources=[],
            manufacturing_route=manufacturing_route,
            include_cross_view_cartoon=include_cross_view_cartoon,
        )
        sources = []
        upload_root = self._project_source_root(project["project_id"])
        upload_root.mkdir(parents=True, exist_ok=True)
        for upload in files:
            filename = _safe_filename(str(upload.get("filename") or "upload.bin"))
            data = bytes(upload.get("data") or b"")
            if not data:
                continue
            if len(data) > self.settings.max_upload_bytes:
                raise ContractError(f"upload exceeds limit: {filename}")
            artifact_id = new_id("source")
            target = upload_root / f"{artifact_id}_{filename}"
            target.write_bytes(data)
            media_type = str(upload.get("media_type") or mimetypes.guess_type(filename)[0] or "application/octet-stream")
            sources.append(
                {
                    "artifact_id": artifact_id,
                    "kind": "source",
                    "filename": filename,
                    "media_type": media_type,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "size_bytes": len(data),
                    "path": str(target),
                    "view_url": f"/api/v2/sources/{project['project_id']}/{artifact_id}/view",
                    "download_url": f"/api/v2/sources/{project['project_id']}/{artifact_id}/download",
                }
            )
        return self.projects.update_project(project["project_id"], {"sources": sources})

    def start_run(self, project_id: str, *, execution_profile: str) -> dict[str, Any]:
        run = self.projects.create_run(project_id, execution_profile=execution_profile)
        self.events.append(
            run["run_id"],
            {
                "event_type": "plan",
                "agent_role": "coordinator",
                "stage": "provide_object",
                "payload": {
                    "title": "Run created",
                    "summary": "Validate the execution plane before handing the project to the configured Agent.",
                    "execution_profile": execution_profile,
                },
            },
        )
        threading.Thread(target=self._bootstrap_run, args=(run["run_id"],), daemon=True).start()
        return run

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        return self.projects.get_project(project_id)

    def list_projects(self) -> list[dict[str, Any]]:
        return self.projects.list_projects()

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        run = self.projects.get_run(run_id)
        if run and str(run.get("status") or "") in {
            "awaiting_human_review", "awaiting_approval", "completed", "failed", "cancelled"
        } and run_id not in self._terminal_gateway_reconciled:
            try:
                run = self._reconcile_run_gateway_jobs(run_id, run)
            except GatewayError:
                pass
        return run

    def list_runs(self) -> list[dict[str, Any]]:
        return sorted(
            self.projects.list_runs(),
            key=lambda item: (
                str(item.get("created_at") or ""),
                str(item.get("run_id") or ""),
            ),
            reverse=True,
        )

    def list_run_summaries(self) -> list[dict[str, Any]]:
        fields = (
            "schema_version",
            "run_id",
            "project_id",
            "status",
            "current_stage",
            "execution_profile",
            "created_at",
            "updated_at",
        )
        return [
            {field: run.get(field) for field in fields if field in run}
            for run in self.list_runs()
        ]

    def gateway_jobs(self, run_id: str) -> dict[str, Any]:
        run = self.projects.get_run(run_id)
        if not run:
            raise ContractError("run not found")
        payload = self.gateway.list_run_jobs(run_id, limit=200)
        discovered_jobs = [job for job in payload.get("jobs") or [] if isinstance(job, dict)]
        run = self._reconcile_run_gateway_jobs(run_id, run, jobs=discovered_jobs)
        jobs = [_public_gateway_job(job) for job in discovered_jobs]
        jobs.sort(key=lambda item: str(item.get("created_at") or ""))
        return {
            "schema_version": "1.0",
            "run_id": run_id,
            "count": len(jobs),
            "jobs": jobs,
            "texture_artifact_contract": dict(run.get("texture_artifact_contract") or {}),
        }

    def list_events(self, run_id: str, after: int = 0) -> list[dict[str, Any]]:
        return self.events.list(run_id, after=after)

    def list_decisions(self, run_id: str) -> list[dict[str, Any]]:
        if not self.projects.get_run(run_id):
            raise ContractError("run not found")
        return self.decisions.list(run_id)

    def chat_about_run(self, run_id: str, message: str) -> dict[str, Any]:
        """Ask Hermes about one Run without granting execution authority."""
        run = self.projects.get_run(run_id)
        if not run:
            raise ContractError("run not found")
        text = str(message or "").strip()
        if not text:
            raise ContractError("message is required")
        if len(text) > 2000:
            raise ContractError("message exceeds 2000 characters")
        project = self.projects.get_project(str(run.get("project_id") or "")) or {}
        snapshot = _bounded_conversation_snapshot(run, project, self.events.list(run_id, after=0))
        prompt = (
            "You are NemoHermes, the sole conversational coordinator for one low-poly papercraft Run. "
            "This is a strictly read-only side conversation. Do not call tools, coding agents, MCP, AgentD, "
            "providers, or shell commands. Do not start, stop, retry, mutate, or re-plan the execution DAG. "
            "Answer from RUN_SNAPSHOT only. Classify the user's intent as progress, explain_failure, "
            "retry_guidance, parameter_guidance, open_artifacts, or general. For retry_guidance and "
            "parameter_guidance, explain the safest next step but never claim that a change was queued or applied. "
            "Use ui_action=open_progress only for a progress request, ui_action=open_artifacts only when the user "
            "asks to view current outputs, otherwise use none. Be concise, user-friendly, and explicit when the "
            "snapshot lacks evidence. Return exactly one JSON object with no markdown or prose: "
            '{"schema_version":"1.0","run_id":"...","intent":"progress|explain_failure|retry_guidance|'
            'parameter_guidance|open_artifacts|general","reply":"...","ui_action":"none|open_progress|'
            'open_artifacts"}.\nRUN_SNAPSHOT\n'
            + json.dumps(snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + "\nUSER_MESSAGE\n"
            + json.dumps(text, ensure_ascii=False)
        )
        response = self.agent.converse(prompt, expected_run_id=run_id)
        # The execution record must remain byte-for-byte outside this response path;
        # Hermes receives no mutation tool and the BFF performs no write here.
        return response

    def apply_decision(self, run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        run = self.get_run(run_id)
        if not run:
            raise ContractError("run not found")
        project = self.get_project(run["project_id"])
        if not project:
            raise ContractError("project not found")
        decision = dict(payload)
        if str(decision.get("action") or "") == "approve":
            # Preserve evidence before committing an approval decision.  If the
            # control plane is unavailable, the decision is not partially applied.
            self.gateway.hold_run_artifacts(run_id, reason="user approval")
        updated = self.orchestrator.apply_user_decision(run_id, decision)
        action = str(decision.get("action") or "")
        if action == "stop":
            with self._domain_dag_lock:
                self._domain_dag_cancel.setdefault(run_id, threading.Event()).set()
            self._cancel_domain_jobs(run_id)
        if str(decision.get("action") or "") == "approve" and updated.get("status") == "completed":
            # Final approval is server-owned authority.  There is no remaining
            # domain work for the Agent to acknowledge, and a redundant local
            # model turn can only create a stale terminal callback.
            return updated
        if action in {"rerun", "edit"}:
            if isinstance(run.get("compiled_execution_plan") or run.get("agent_execution_plan"), dict):
                return self._start_domain_dag(run_id)
            # A planning result may have completed successfully but been
            # rejected by an older BFF compiler. After a compiler fix, reuse
            # that immutable terminal evidence instead of spending another
            # multi-Agent turn or trying to start a DAG without a plan.
            external_run_id = str(run.get("external_agent_run_id") or "")
            if external_run_id:
                terminal = self.agent.run_status(external_run_id)
                if str(terminal.get("status") or "") in {"completed", "cancelled"} and terminal.get("output"):
                    recovered_terminal = dict(terminal)
                    recovered_terminal.update({"status": "completed", "event": "run.completed"})
                    self._handle_agent_terminal(run_id, external_run_id, recovered_terminal)
                    return self.get_run(run_id) or updated
            raise ContractError("rerun requires a validated plan or recoverable completed planning evidence")
        external_run_id = str(run.get("external_agent_run_id") or "")
        if not self.agent.available or not external_run_id:
            return updated
        agent_context = run.get("agent_context")
        if not isinstance(agent_context, dict):
            agent_context = _build_agent_execution_context(
                project,
                run,
                self.capabilities(),
                public_base_url=self.settings.public_base_url,
            )
        evidence_snapshot = _continuation_evidence_snapshot(updated)
        command = {
            "schema_version": "1.0",
            "command_id": new_id("decision"),
            "project_id": project["project_id"],
            "run_id": run_id,
            "external_agent_run_id": external_run_id,
            "stage": str(updated.get("current_stage") or run.get("current_stage") or "provide_object"),
            "execution_profile": str(run.get("execution_profile") or "mac_local"),
            "manufacturing_route": project.get("manufacturing_route") or "template",
            "include_cross_view_cartoon": bool(project.get("include_cross_view_cartoon")),
            "decision": {
                "action": decision.get("action"),
                "stage": decision.get("stage") or run.get("current_stage"),
                "target_stage": decision.get("target_stage"),
                "constraints": decision.get("constraints") or {},
                "selected_candidate": decision.get("selected_candidate"),
                "note": str(decision.get("note") or ""),
                "review_id": decision.get("review_id"),
            },
            "continuation_context": {
                "intent": str(agent_context.get("intent") or project.get("prompt") or ""),
                "sources": list(agent_context.get("sources") or []),
                "permitted_tool_specs": list(agent_context.get("permitted_tool_specs") or []),
                "capability_snapshot": dict(agent_context.get("capability_snapshot") or {}),
                "execution_policy": dict(run.get("execution_policy") or {}),
                "evidence_snapshot": evidence_snapshot,
            },
            "idempotency_key": str(decision.get("idempotency_key") or f"{run_id}:decision:{new_id('attempt')}")
        }
        try:
            response = self.agent.submit_decision(external_run_id, command)
            next_external_run_id = str(response.get("run_id") or external_run_id)
            updated = self.projects.update_run(
                run_id,
                {
                    "external_agent_run_id": next_external_run_id,
                    "agent_decision_delivery": {
                        "status": "delivered",
                        "command_id": command["command_id"],
                        "acknowledged_at": utc_now(),
                        "agent_response": response,
                    }
                },
            )
            self.events.append(
                run_id,
                {
                    "event_type": "handoff",
                    "agent_role": "coordinator",
                    "stage": str(command["decision"]["stage"]),
                    "payload": {
                        "title": "User decision handed to Agent",
                        "summary": f"{command['decision']['action']} was acknowledged by external run {next_external_run_id}.",
                        "external_agent_run_id": next_external_run_id,
                        "command_id": command["command_id"],
                    },
                },
            )
            if next_external_run_id != external_run_id:
                threading.Thread(target=self._watch_agent_run, args=(run_id, next_external_run_id), daemon=True).start()
            return updated
        except AgentAdapterError as exc:
            status = "cancelled" if updated.get("status") == "cancelled" else "awaiting_agent"
            updated = self.projects.update_run(
                run_id,
                {
                    "status": status,
                    "agent_decision_delivery": {
                        "status": "failed",
                        "command_id": command["command_id"],
                        "failed_at": utc_now(),
                        "error": str(exc),
                    },
                },
            )
            self.events.append(
                run_id,
                {
                    "event_type": "diagnostic",
                    "agent_role": "coordinator",
                    "stage": str(command["decision"]["stage"]),
                    "payload": {
                        "title": "Agent decision delivery failed",
                        "summary": str(exc),
                        "retryable": True,
                        "command_id": command["command_id"],
                    },
                },
            )
            return updated

    def _start_domain_dag(
        self, run_id: str, *, revision: int = 1, base_plan_sha256: str = "",
        rerun_nodes: tuple[str, ...] = (), revision_reason: str = "",
    ) -> dict[str, Any]:
        run = self.projects.get_run(run_id)
        if not run:
            raise ContractError("run not found")
        project = self.projects.get_project(str(run.get("project_id") or ""))
        if not project:
            raise ContractError("project not found")
        execution_plan = run.get("compiled_execution_plan") or run.get("agent_execution_plan")
        if not isinstance(execution_plan, dict):
            raise ContractError("a validated Agent ExecutionPlan is required before domain DAG execution")
        expected_plan_sha256 = str(run.get("agent_execution_plan_sha256") or "")
        if not expected_plan_sha256 or execution_plan_sha256(execution_plan) != expected_plan_sha256:
            raise ContractError("persisted Agent ExecutionPlan hash verification failed")
        with self._domain_dag_lock:
            if run_id in self._domain_dag_active:
                return self.projects.update_run(run_id, {"status": "running"})
            self._domain_dag_active.add(run_id)
            self._domain_dag_cancel[run_id] = threading.Event()
        execution_profile = str(run.get("execution_profile") or "mac_local")
        parameter_overlays = {
            str(node["id"]): planned_node_parameters(node, execution_profile=execution_profile)
            for node in execution_plan["nodes"]
        }
        source_paths = [
            str(source.get("path") or "")
            for source in project.get("sources") or []
            if str(source.get("path") or "")
        ]
        dag_request = {
                "schema_version": "1.0",
                "dag_id": run_id,
                "plan": execution_plan,
                "plan_sha256": expected_plan_sha256,
                "context": {
                    "run_id": run_id,
                    "prompt": str(project.get("prompt") or ""),
                    "source_paths": source_paths,
                    # AgentD resolves symbolic plan bindings itself. Keep the
                    # singular allowlisted image binding explicit so the
                    # house_v22 image lane cannot fail before its first job.
                    "primary_source_path": source_paths[0] if source_paths else None,
                },
                "output_contracts": {
                    tool: {name: list(suffixes) for name, suffixes in outputs.items()}
                    for tool, outputs in TOOL_OUTPUTS.items()
                },
                "parameter_overlays": parameter_overlays,
                "revision": int(revision),
            }
        if revision > 1:
            dag_request.update({
                "allow_plan_revision": True,
                "base_plan_sha256": base_plan_sha256,
                "rerun_nodes": list(rerun_nodes),
                "revision_reason": revision_reason or "bounded agentic repair",
            })
        execution_dag = self.gateway.submit_dag(dag_request)
        execution_dag = _agentd_dag_projection(execution_dag)
        updated = self.projects.update_run(
            run_id,
            {
                "status": "running",
                "execution_coordinator": "agentd",
                "execution_dag": execution_dag,
                "error": None,
            },
        )
        self.events.append(
            run_id,
            {
                "event_type": "handoff",
                "agent_role": "coordinator",
                "stage": str(run.get("current_stage") or "confirm_subject"),
                "payload": {
                    "title": "领域执行已交给服务端 DAG",
                    "summary": "BFF 已提交不可变 ExecutionPlan；agentd 将按持久化依赖执行幂等 ToolJob，BFF 仅投影状态。",
                    "execution_dag_attempt": execution_dag.get("attempt"),
                    "execution_authority": "agentd",
                },
            },
        )
        threading.Thread(
            target=self._execute_domain_dag,
            args=(run_id,),
            daemon=True,
            name=f"domain-dag-{run_id}",
        ).start()
        return updated

    def _execute_domain_dag(self, run_id: str) -> None:
        with self._domain_dag_lock:
            if run_id not in self._domain_dag_active:
                self._domain_dag_active.add(run_id)
            cancel = self._domain_dag_cancel.setdefault(run_id, threading.Event())
        seen: dict[str, tuple[str, str]] = {}
        last_progress_at = 0.0
        try:
            while True:
                if cancel.is_set():
                    self.gateway.cancel_dag(run_id)
                authoritative = self.gateway.get_dag(run_id)
                projection = _agentd_dag_projection(authoritative)
                self.projects.update_run(run_id, {"execution_dag": projection})
                jobs = [
                    job for job in self.gateway.list_run_jobs(run_id, limit=200).get("jobs") or []
                    if isinstance(job, dict)
                ]
                self._reconcile_run_gateway_jobs(
                    run_id, self.projects.get_run(run_id) or {"run_id": run_id}, jobs=jobs
                )
                now = time.monotonic()
                progress_emitted = False
                for node in projection.get("nodes") or []:
                    node_id = str(node.get("id") or "")
                    tool = str(node.get("tool") or "")
                    state = (str(node.get("status") or ""), str(node.get("job_id") or ""))
                    if seen.get(node_id) != state or (state[0] in {"queued", "running", "submitting"} and now - last_progress_at >= 30):
                        detail = node.get("progress_detail") if isinstance(node.get("progress_detail"), dict) else {}
                        summary = str(detail.get("message") or f"{tool} 状态 {state[0]}，进度 {node.get('progress', 0)}。")
                        self.events.append(run_id, {
                            "event_type": "tool_progress",
                            "agent_role": _domain_tool_role(tool),
                            "stage": _domain_tool_stage(tool),
                            "payload": {
                                "title": "agentd DAG 节点状态更新",
                                "summary": summary,
                                "tool": tool,
                                "status": state[0],
                                "progress": node.get("progress"),
                                "progress_detail": detail,
                                "gateway_job_id": state[1] or None,
                                "execution_authority": "agentd",
                            },
                        })
                        seen[node_id] = state
                        progress_emitted = True
                if progress_emitted:
                    last_progress_at = now
                status = str(authoritative.get("status") or "")
                if status == "completed":
                    if not self._recover_completed_gateway_chain(run_id, "agentd-dag"):
                        raise GatewayError("agentd DAG completed but mandatory product evidence is incomplete")
                    return
                if status == "cancelled":
                    self.projects.update_run(run_id, {"status": "cancelled"})
                    return
                if status == "failed":
                    error = authoritative.get("error") if isinstance(authoritative.get("error"), dict) else {}
                    node_id = str(error.get("node_id") or "")
                    message = str(error.get("message") or "agentd deterministic DAG failed")
                    if node_id:
                        raise GatewayError(f"execution DAG node {node_id} failed: {message}")
                    raise GatewayError(message)
                time.sleep(max(0.2, self.settings.gateway_poll_seconds))
        except (ContractError, GatewayError, KeyError, ValueError) as exc:
            if self._request_agentic_repair(run_id, trigger="tool_failure", diagnostics=[str(exc)]):
                return
            failed_run = self.projects.get_run(run_id) or {}
            if bool((failed_run.get("execution_policy") or {}).get("automatic_repair_enabled")):
                self._open_agentic_human_fallback(run_id, diagnostics=[str(exc)], title="Agentic 修复预算已耗尽")
                return
            self.projects.update_run(run_id, {"status": "failed", "error": {"code": type(exc).__name__, "message": str(exc)}})
            self.events.append(
                run_id,
                {
                    "event_type": "failure",
                    "agent_role": "coordinator",
                    "stage": str((self.projects.get_run(run_id) or {}).get("current_stage") or "confirm_subject"),
                    "payload": {"title": "服务端领域 DAG 失败", "summary": str(exc)},
                },
            )
        finally:
            with self._domain_dag_lock:
                self._domain_dag_active.discard(run_id)

    def _request_agentic_repair(self, run_id: str, *, trigger: str, diagnostics: list[str]) -> bool:
        run = self.projects.get_run(run_id) or {}
        policy = run.get("execution_policy") if isinstance(run.get("execution_policy"), dict) else {}
        loop = dict(run.get("agentic_loop") or {})
        current_round = int(loop.get("round") or 0)
        maximum = int(loop.get("max_rounds") or policy.get("max_agentic_repair_rounds") or 0)
        if (
            not bool(policy.get("automatic_repair_enabled")) or current_round >= maximum
            or str(loop.get("status") or "") == "planning"
            or not self.agent.available
        ):
            return False
        base_plan = run.get("compiled_execution_plan") or run.get("agent_execution_plan")
        base_sha = str(run.get("agent_execution_plan_sha256") or "")
        external_run_id = str(run.get("external_agent_run_id") or "")
        agent_context = run.get("agent_context") if isinstance(run.get("agent_context"), dict) else {}
        if not isinstance(base_plan, dict) or not base_sha or not external_run_id:
            return False
        repair_round = current_round + 1
        evidence = _continuation_evidence_snapshot(run)
        evidence["repair_trigger"] = trigger
        evidence["diagnostics"] = list(dict.fromkeys(str(value) for value in diagnostics if str(value)))
        command = {
            "schema_version": "1.0", "command_id": new_id("repair"),
            "project_id": str(run.get("project_id") or ""), "run_id": run_id,
            "external_agent_run_id": external_run_id,
            "stage": str(run.get("current_stage") or "provide_object"),
            "execution_profile": str(run.get("execution_profile") or "dgx_cuda"),
            "manufacturing_route": str(agent_context.get("manufacturing_route") or "template"),
            "decision": {"action": "agentic_repair", "stage": str(run.get("current_stage") or "provide_object")},
            "continuation_context": {
                "intent": str(agent_context.get("intent") or ""),
                "sources": list(agent_context.get("sources") or []),
                "permitted_tool_specs": list(agent_context.get("permitted_tool_specs") or []),
                "capability_snapshot": dict(agent_context.get("capability_snapshot") or {}),
                "execution_policy": policy,
                "evidence_snapshot": evidence,
                "base_execution_plan": base_plan,
                "base_plan_sha256": base_sha,
                "repair_round": repair_round,
                "remaining_rounds": maximum - repair_round,
            },
            "idempotency_key": f"{run_id}:agentic-repair:{repair_round}",
        }
        try:
            response = self.agent.submit_decision(external_run_id, command)
        except AgentAdapterError as exc:
            self.events.append(run_id, {
                "event_type": "diagnostic", "agent_role": "coordinator",
                "stage": str(run.get("current_stage") or "provide_object"),
                "payload": {"title": "Agentic 修复规划启动失败", "summary": str(exc)},
            })
            return False
        next_external = str(response.get("run_id") or "")
        history = list(loop.get("history") or [])
        if history and history[-1].get("status") == "executing":
            history[-1] = {
                **history[-1], "status": "failed", "finished_at": utc_now(),
                "diagnostics": list(dict.fromkeys(str(value) for value in diagnostics if str(value))),
            }
        history.append({
            "round": repair_round, "trigger": trigger, "status": "planning",
            "base_plan_sha256": base_sha, "started_at": utc_now(), "diagnostics": diagnostics,
        })
        self.projects.update_run(run_id, {
            "status": "running", "external_agent_run_id": next_external,
            "agentic_loop": {**loop, "round": repair_round, "max_rounds": maximum, "status": "planning", "history": history},
        })
        self.events.append(run_id, {
            "event_type": "handoff", "agent_role": "quality_reviewer",
            "stage": str(run.get("current_stage") or "provide_object"),
            "payload": {
                "title": "Agentic 观察与修复轮次已启动",
                "summary": f"第 {repair_round}/{maximum} 轮：本地 Qwen 多 Agent 将读取 ArtifactRef 与诊断并提出 PlanPatch。",
                "trigger": trigger, "external_agent_run_id": next_external,
            },
        })
        threading.Thread(target=self._watch_agent_run, args=(run_id, next_external), daemon=True).start()
        return True

    def _open_agentic_human_fallback(self, run_id: str, *, diagnostics: list[str], title: str) -> None:
        run = self.projects.get_run(run_id) or {}
        loop = dict(run.get("agentic_loop") or {})
        history = list(loop.get("history") or [])
        if history and history[-1].get("status") in {"planning", "executing"}:
            history[-1] = {**history[-1], "status": "rejected", "finished_at": utc_now(), "diagnostics": diagnostics}
        self.projects.update_run(run_id, {
            "final_claim_level": "diagnostic",
            "agentic_loop": {**loop, "status": "human_review", "history": history},
        })
        self.orchestrator.open_human_review(
            run_id,
            stage=str(run.get("current_stage") or "provide_object"),
            artifact_ids=[
                str(item.get("artifact_id")) for item in run.get("artifacts") or [] if item.get("artifact_id")
            ],
            diagnostics=list(dict.fromkeys(str(value) for value in diagnostics if str(value))),
            title=title,
            summary="自动观察—修复闭环未能安全完成，需要用户决定重跑、编辑约束或停止。",
        )

    def _apply_trusted_retry_fallback(self, run_id: str, *, diagnostics: list[str]) -> bool:
        """Retry only the authoritative failed node when Agent repair emits no usable patch.

        This is deliberately narrower than an Agent-authored PlanPatch: it cannot
        change parameters, topology, tools, or policy. It only consumes the
        server-recorded ``execution DAG node <id> failed`` diagnostic and remains
        bounded by the already-open repair round.
        """
        run = self.projects.get_run(run_id) or {}
        loop = dict(run.get("agentic_loop") or {})
        if str(loop.get("status") or "") != "planning" or int(loop.get("round") or 0) < 1:
            return False
        base_plan = run.get("compiled_execution_plan") or run.get("agent_execution_plan")
        if not isinstance(base_plan, dict):
            return False
        node_ids = {
            str(node.get("id") or "") for node in base_plan.get("nodes") or []
            if isinstance(node, dict)
        }
        history = list(loop.get("history") or [])
        evidence = [str(value) for value in diagnostics if str(value)]
        if history:
            evidence = [
                *[str(value) for value in history[-1].get("diagnostics") or [] if str(value)],
                *evidence,
            ]
        failed_node = ""
        for value in evidence:
            match = re.search(r"execution DAG node ([A-Za-z0-9_-]+) failed", value)
            if match and match.group(1) in node_ids:
                failed_node = match.group(1)
                break
        if not failed_node:
            return False
        patch = {
            "schema_version": "1.0",
            "patch_id": f"{run_id}:plan-patch:{int(loop['round'])}",
            "run_id": run_id,
            "base_plan_sha256": execution_plan_sha256(base_plan),
            "reason": "Coordinator repair output was unavailable; retry the authoritative failed node without changing parameters.",
            "observations": list(dict.fromkeys(evidence))[:12] or [f"execution DAG node {failed_node} failed"],
            "operations": [],
            "retry_nodes": [failed_node],
        }
        try:
            self.events.append(run_id, {
                "event_type": "diagnostic", "agent_role": "coordinator",
                "stage": str(run.get("current_stage") or "provide_object"),
                "payload": {
                    "title": "已启用安全自动重试",
                    "summary": f"修复 Agent 未返回可用方案；系统将仅重跑失败步骤 {failed_node} 及其受影响后续步骤，不修改制作参数。",
                    "failed_node": failed_node,
                },
            })
            self._apply_agentic_plan_patch(run_id, {"plan_patch": patch})
        except (PlanPatchError, GatewayError, ContractError, ValueError):
            return False
        return True

    def _apply_agentic_plan_patch(self, run_id: str, result: dict[str, Any]) -> None:
        run = self.projects.get_run(run_id) or {}
        project = self.get_project(str(run.get("project_id") or "")) or {}
        agent_context = run.get("agent_context") if isinstance(run.get("agent_context"), dict) else {}
        loop = dict(run.get("agentic_loop") or {})
        repair_round = int(loop.get("round") or 0)
        base_plan = run.get("compiled_execution_plan") or run.get("agent_execution_plan")
        if not isinstance(base_plan, dict) or repair_round < 1:
            raise PlanPatchError("Agentic repair has no active base plan")
        compiled = compile_plan_patch(
            result.get("plan_patch"), base_plan=base_plan, expected_run_id=run_id,
            mode=str(project.get("mode") or "text"),
            manufacturing_route=str(project.get("manufacturing_route") or "") or None,
            permitted_tool_specs=list(agent_context.get("permitted_tool_specs") or []),
            revision=repair_round + 1,
        )
        old_sha = execution_plan_sha256(base_plan)
        history = list(loop.get("history") or [])
        if history:
            history[-1] = {
                **history[-1], "status": "executing", "patch": compiled.patch,
                "compiled_plan_sha256": compiled.plan_sha256,
                "rerun_nodes": list(compiled.rerun_nodes), "compiled_at": utc_now(),
            }
        self.projects.update_run(run_id, {
            "agent_plan_patch": compiled.patch,
            "compiled_execution_plan": compiled.plan,
            "agent_execution_plan": compiled.plan,
            "agent_execution_plan_sha256": compiled.plan_sha256,
            "agentic_loop": {**loop, "status": "executing", "history": history},
            "status": "running", "error": None,
        })
        self.events.append(run_id, {
            "event_type": "handoff", "agent_role": "coordinator",
            "stage": str(run.get("current_stage") or "provide_object"),
            "payload": {
                "title": "PlanPatch 已通过可信编译器",
                "summary": "BFF 已验证参数、依赖闭包与预算；agentd 将仅复用未受影响节点并执行增量修复。",
                "repair_round": repair_round, "base_plan_sha256": old_sha,
                "plan_sha256": compiled.plan_sha256, "rerun_nodes": list(compiled.rerun_nodes),
            },
        })
        self._start_domain_dag(
            run_id, revision=repair_round + 1, base_plan_sha256=old_sha,
            rerun_nodes=compiled.rerun_nodes, revision_reason=str(compiled.patch.get("reason") or "agentic repair"),
        )

    def _cancel_domain_jobs(self, run_id: str) -> None:
        try:
            projection = _agentd_dag_projection(self.gateway.cancel_dag(run_id))
            self.projects.update_run(run_id, {"execution_dag": projection})
        except GatewayError as exc:
            self.events.append(run_id, {
                "event_type": "diagnostic",
                "agent_role": "coordinator",
                "stage": str((self.projects.get_run(run_id) or {}).get("current_stage") or "provide_object"),
                "payload": {"title": "agentd DAG 取消请求失败", "summary": str(exc)},
            })

    def ingest_agent_event(self, run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        run = self.get_run(run_id)
        if not run:
            raise ContractError("run not found")
        event_payload = dict(payload.get("payload") or {})
        job_ids = list(event_payload.get("tool_job_ids") or [])
        if event_payload.get("gateway_job_id"):
            job_ids.append(event_payload["gateway_job_id"])
        reconciled_jobs: list[dict[str, Any]] = []
        for job_id in dict.fromkeys(str(item) for item in job_ids):
            job = self.gateway.get_job(job_id)
            if job.get("job_id") != job_id:
                raise ContractError(f"Gateway job reconciliation failed: {job_id}")
            reconciled_jobs.append(job)
        if payload.get("event_type") == "completion" and not bool(event_payload.get("quality_gate_passed")):
            raise ContractError("completion event requires quality_gate_passed=true")
        record = self.events.append(run_id, payload)
        updates: dict[str, Any] = {}
        if reconciled_jobs:
            known_jobs = list(run.get("gateway_jobs") or [])
            known_artifacts = list(run.get("artifacts") or [])
            known_artifacts = _supersede_replaced_artifacts(known_artifacts, reconciled_jobs)
            artifact_ids = {str(item.get("artifact_id")) for item in known_artifacts}
            for job in reconciled_jobs:
                job_id = str(job["job_id"])
                if job_id not in known_jobs:
                    known_jobs.append(job_id)
                for artifact in job.get("artifacts") or []:
                    artifact_id = str(artifact.get("artifact_id") or "")
                    if not artifact_id or artifact_id in artifact_ids:
                        continue
                    enriched = dict(artifact)
                    enriched.setdefault(
                        "stage",
                        _artifact_stage(enriched, fallback=str(payload.get("stage") or run.get("current_stage") or "provide_object")),
                    )
                    known_artifacts.append(enriched)
                    artifact_ids.add(artifact_id)
            known_artifacts = _supersede_replaced_artifacts(known_artifacts, reconciled_jobs)
            updates["gateway_jobs"] = known_jobs
            updates["artifacts"] = known_artifacts
            updates["texture_artifact_contract"] = _texture_artifact_contract(known_artifacts)
        if payload.get("event_type") == "gate_result":
            quality_gates = list(run.get("quality_gates") or [])
            gate_status = str(event_payload.get("status") or "failed").lower()
            required = bool(event_payload.get("required", True))
            gate_id = str(event_payload.get("gate_id") or record["event_id"])
            gate_artifact_ids = list(
                dict.fromkeys(
                    [
                        str(artifact.get("artifact_id"))
                        for job in reconciled_jobs
                        for artifact in job.get("artifacts") or []
                        if artifact.get("artifact_id")
                    ]
                    + [
                        str(value)
                        for value in (event_payload.get("visual_evidence") or {}).get("artifact_ids") or []
                        if value
                    ]
                )
            )
            diagnostics = [str(value) for value in event_payload.get("diagnostics") or [] if str(value)]
            quality_gates.append(
                {
                    "gate_id": gate_id,
                    "stage": payload.get("stage") or run.get("current_stage"),
                    "status": gate_status,
                    "required": required,
                    "score": event_payload.get("score"),
                    "summary": str(event_payload.get("summary") or ""),
                    "diagnostics": diagnostics,
                    "evidence_artifact_ids": gate_artifact_ids,
                    "event_id": record["event_id"],
                    "created_at": record["created_at"],
                }
            )
            updates["quality_gates"] = quality_gates
        if payload.get("event_type") == "approval_request":
            updates["status"] = "awaiting_approval"
        elif payload.get("event_type") == "failure":
            updates["status"] = "failed"
        elif payload.get("event_type") == "completion":
            updates.update(status="awaiting_approval", current_stage="print_assemble")
        elif payload.get("event_type") in {"tool_submission", "tool_progress", "handoff"}:
            updates["status"] = "running"
        if payload.get("stage"):
            updates["current_stage"] = payload["stage"]
        if updates:
            self.projects.update_run(run_id, updates)
        return record

    def viewer_manifest(self, run_id: str) -> dict[str, Any]:
        run = self.get_run(run_id)
        if not run:
            raise ContractError("run not found")
        project = self.get_project(run["project_id"])
        if not project:
            raise ContractError("project not found")
        return compile_viewer_manifest(
            project,
            run,
            self.events.list(run_id),
            text_preview_max_bytes=self.settings.text_preview_max_bytes,
        )

    def _reconcile_run_gateway_jobs(
        self,
        run_id: str,
        run: dict[str, Any],
        *,
        jobs: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        with self._gateway_reconcile_lock:
            current = self.projects.get_run(run_id) or run
            if jobs is None:
                payload = self.gateway.list_run_jobs(run_id, limit=200)
                jobs = [job for job in payload.get("jobs") or [] if isinstance(job, dict)]
            known_jobs = list(current.get("gateway_jobs") or [])
            known_artifacts = _supersede_replaced_artifacts(list(current.get("artifacts") or []), jobs)
            known_artifact_ids = {str(item.get("artifact_id") or "") for item in known_artifacts}
            recovered_job_ids: list[str] = []
            for job in jobs:
                job_id = str(job.get("job_id") or "")
                if not job_id:
                    continue
                if job_id not in known_jobs:
                    known_jobs.append(job_id)
                    recovered_job_ids.append(job_id)
                for artifact in job.get("artifacts") or []:
                    artifact_id = str(artifact.get("artifact_id") or "")
                    if not artifact_id or artifact_id in known_artifact_ids:
                        continue
                    enriched = dict(artifact)
                    enriched.setdefault("stage", _artifact_stage(enriched, fallback=str(current.get("current_stage") or "provide_object")))
                    known_artifacts.append(enriched)
                    known_artifact_ids.add(artifact_id)
            known_artifacts = _supersede_replaced_artifacts(known_artifacts, jobs)
            updates = {
                "gateway_jobs": known_jobs,
                "artifacts": known_artifacts,
                "texture_artifact_contract": _texture_artifact_contract(known_artifacts),
                "current_stage": _furthest_artifact_stage(known_artifacts, default=str(current.get("current_stage") or "provide_object")),
            }
            current = self.projects.update_run(run_id, updates)
            self._terminal_gateway_reconciled.add(run_id)
            if recovered_job_ids:
                self.events.append(run_id, {
                    "event_type": "diagnostic",
                    "agent_role": "coordinator",
                    "stage": str(current.get("current_stage") or "provide_object"),
                    "payload": {
                        "title": "Gateway task evidence recovered",
                        "summary": f"Recovered {len(recovered_job_ids)} run-scoped Gateway task(s) omitted from Agent terminal evidence.",
                        "tool_job_ids": recovered_job_ids,
                        "texture_artifact_contract": updates["texture_artifact_contract"],
                    },
                })
            return current

    def source_path(self, project_id: str, artifact_id: str) -> tuple[Path, dict[str, Any]]:
        project = self.get_project(project_id)
        if not project:
            raise ContractError("project not found")
        source = next((item for item in project.get("sources", []) if item.get("artifact_id") == artifact_id), None)
        if not source:
            raise ContractError("source artifact not found")
        path = Path(source["path"]).resolve()
        upload_root = self._project_source_root(project_id)
        if upload_root not in path.parents or not path.is_file():
            raise ContractError("source artifact path is invalid")
        return path, source

    def _project_source_root(self, project_id: str) -> Path:
        if self.settings.source_root is None:
            return self.projects.project_upload_root(project_id)
        return (self.settings.source_root / "projects" / project_id / "uploads").resolve()

    def _bootstrap_run(self, run_id: str) -> None:
        run = self.get_run(run_id)
        if not run:
            return
        try:
            project = self.get_project(str(run.get("project_id") or "")) or {}
            optional_tools = ["media.prepare_text_views"] if project.get("sources") else []
            request = {
                "schema_version": "1.0",
                "tool": "system.preflight",
                "tool_version": "1.0.0",
                "client_request_id": run_id,
                "idempotency_key": f"{run_id}:preflight:1",
                "inputs": {},
                "parameters": {"optional_tools": optional_tools},
            }
            self.events.append(
                run_id,
                {
                    "event_type": "tool_submission",
                    "agent_role": "coordinator",
                    "stage": "provide_object",
                    "payload": {"title": "Execution preflight", "tool": "system.preflight"},
                },
            )
            submitted = self.gateway.submit(request)
            job_id = submitted["job_id"]
            terminal = self.gateway.wait(job_id, timeout=max(120.0, self.settings.gateway_timeout_seconds))
            run = self.get_run(run_id) or run
            jobs = list(run.get("gateway_jobs") or [])
            if job_id not in jobs:
                jobs.append(job_id)
            artifacts = list(run.get("artifacts") or [])
            artifacts.extend(item for item in terminal.get("artifacts", []) if item.get("artifact_id") not in {a.get("artifact_id") for a in artifacts})
            if terminal.get("status") != "succeeded":
                self.projects.update_run(run_id, {"status": "failed", "gateway_jobs": jobs, "artifacts": artifacts})
                self.events.append(
                    run_id,
                    {
                        "event_type": "failure",
                        "agent_role": "quality_reviewer",
                        "stage": "provide_object",
                        "payload": {"title": "Execution preflight failed", "gateway_job_id": job_id, "error": terminal.get("error")},
                    },
                )
                return
            self.projects.update_run(run_id, {"gateway_jobs": jobs, "artifacts": artifacts})
            self.events.append(
                run_id,
                {
                    "event_type": "gate_result",
                    "agent_role": "quality_reviewer",
                    "stage": "provide_object",
                    "payload": {
                        "title": "Execution plane ready",
                        "summary": "The real Tool Gateway preflight completed successfully.",
                        "gateway_job_id": job_id,
                        "tool_job_ids": [job_id],
                        "status": "passed",
                    },
                },
            )
            self._dispatch_agent(run_id)
        except (GatewayError, AgentAdapterError, ContractError, KeyError) as exc:
            self.projects.update_run(run_id, {"status": "failed", "error": {"code": type(exc).__name__, "message": str(exc)}})
            self.events.append(
                run_id,
                {
                    "event_type": "failure",
                    "agent_role": "coordinator",
                    "stage": "provide_object",
                    "payload": {"title": "Run bootstrap failed", "summary": str(exc)},
                },
            )

    def _dispatch_agent(self, run_id: str) -> None:
        run = self.get_run(run_id)
        if not run:
            return
        project = self.get_project(run["project_id"])
        if not project:
            return
        if not self.agent.available:
            self.projects.update_run(run_id, {"status": "awaiting_agent"})
            self.events.append(
                run_id,
                {
                    "event_type": "diagnostic",
                    "agent_role": "coordinator",
                    "stage": "provide_object",
                    "payload": {
                        "title": "NemoHermes connection required",
                        "summary": "Configure the local NemoHermes CLI and hermes-agentd sandbox. External Agent APIs are not supported.",
                    },
                },
            )
            return
        effective = self.capabilities(verify_runtime=True)
        optional_tools = {"media.prepare_text_views"} if project.get("sources") else set()
        unavailable = [
            {
                "name": item.get("name"),
                "version": item.get("version"),
                "diagnostics": item.get("diagnostics") or [],
            }
            for item in effective.get("tools", [])
            if not item.get("available") and item.get("name") not in optional_tools
        ]
        if unavailable:
            self.projects.update_run(run_id, {"status": "awaiting_agent", "capability_blockers": unavailable})
            self.events.append(
                run_id,
                {
                    "event_type": "diagnostic",
                    "agent_role": "coordinator",
                    "stage": "provide_object",
                    "payload": {
                        "title": "NemoHermes DAG runtime is not product-ready",
                        "summary": "NemoHermes, agentd DAG, local Qwen, and the papercraft MCP transport must all be available.",
                        "unavailable_tools": unavailable,
                    },
                },
            )
            return
        permitted_specs = [
            {"name": item["name"], "version": item["version"]}
            for item in effective.get("tools", [])
            if item.get("available")
        ]
        agent_context = _build_agent_execution_context(
            project,
            run,
            effective,
            public_base_url=self.settings.public_base_url,
        )
        command = {
            "schema_version": "1.0",
            "command_id": new_id("command"),
            "project_id": project["project_id"],
            "run_id": run_id,
            "stage": run.get("current_stage"),
            "execution_profile": run.get("execution_profile"),
            "mode": project.get("mode"),
            "manufacturing_route": project.get("manufacturing_route") or "template",
            "include_cross_view_cartoon": bool(project.get("include_cross_view_cartoon")),
            "intent": agent_context["intent"],
            "sources": agent_context["sources"],
            "permitted_tools": [item["name"] for item in permitted_specs],
            "permitted_tool_specs": permitted_specs,
            "capability_snapshot": agent_context["capability_snapshot"],
            "execution_policy": dict(run.get("execution_policy") or {}),
            "callback_url": f"{self.settings.public_base_url}/api/v2/internal/runs/{run_id}/agent-events",
            "callback_auth": {"type": "bearer", "environment": "LOWPOLY_AGENT_EVENT_TOKEN"},
            "idempotency_key": f"{run_id}:agent:1",
        }
        response = self.agent.dispatch(command)
        external_run_id = str(response.get("run_id") or "")
        self.projects.update_run(
            run_id,
            {
                "status": "running",
                "external_agent_run_id": external_run_id,
                "agent_context": agent_context,
            },
        )
        self.events.append(
            run_id,
            {
                "event_type": "handoff",
                "agent_role": "coordinator",
                "stage": "provide_object",
                "payload": {"title": "Run handed to NemoHermes DAG", "external_agent_run_id": external_run_id},
            },
        )
        threading.Thread(target=self._watch_agent_run, args=(run_id, external_run_id), daemon=True).start()

    def _watch_agent_run(self, run_id: str, external_run_id: str) -> None:
        terminal_event: dict[str, Any] | None = None
        try:
            for native_event in self.agent.stream_events(external_run_id):
                name = str(native_event.get("event") or "")
                run = self.get_run(run_id)
                if not run:
                    return
                # A user stop is authoritative.  The external Agent may still
                # emit buffered heartbeats or a late failed terminal event
                # while cancellation propagates; none of those callbacks may
                # reopen the run or replace cancelled with human review.
                if str(run.get("status") or "") == "cancelled":
                    return
                projected = project_native_event(
                    native_event,
                    run_id=run_id,
                    stage=str(run.get("current_stage") or "provide_object"),
                )
                if projected is not None:
                    self.ingest_agent_event(run_id, projected)
                if name in {"run.completed", "run.failed", "run.cancelled"}:
                    terminal_event = native_event
            if terminal_event is None:
                status = self.agent.run_status(external_run_id)
                if str(status.get("status") or "") in {"completed", "failed", "cancelled"}:
                    terminal_event = status
            if terminal_event is not None:
                if str((self.projects.get_run(run_id) or {}).get("status") or "") == "cancelled":
                    return
                self._handle_agent_terminal(run_id, external_run_id, terminal_event)
                return
            raise AgentAdapterError("NemoHermes event stream closed without a terminal run status")
        except (AgentAdapterError, ContractError, GatewayError, HermesNativeError, PlanPatchError) as exc:
            current = self.projects.get_run(run_id) or {}
            if str(current.get("status") or "") == "cancelled":
                return
            if str((current.get("agentic_loop") or {}).get("status") or "") in {"planning", "executing"}:
                if self._apply_trusted_retry_fallback(run_id, diagnostics=[str(exc)]):
                    return
                self._open_agentic_human_fallback(
                    run_id, diagnostics=[str(exc)], title="Agentic PlanPatch 被拒绝或协调失败",
                )
                return
            self.projects.update_run(
                run_id,
                {"status": "failed", "error": {"code": type(exc).__name__, "message": str(exc)}},
            )
            self.events.append(
                run_id,
                {
                    "event_type": "failure",
                    "agent_role": "coordinator",
                    "stage": str((self.get_run(run_id) or {}).get("current_stage") or "provide_object"),
                    "payload": {
                        "title": "NemoHermes DAG evidence reconciliation failed",
                        "summary": str(exc),
                        "external_agent_run_id": external_run_id,
                    },
                },
            )

    def _handle_agent_terminal(self, run_id: str, external_run_id: str, terminal: dict[str, Any]) -> None:
        # Product approval is the final server-owned transition. A late or
        # duplicated Hermes terminal message may add no new authority and must
        # never roll an approved product back to awaiting_approval, failed, or
        # cancelled.
        current = self.get_run(run_id) or {}
        if str(current.get("status") or "") == "cancelled":
            return
        if (
            str(current.get("status") or "") == "completed"
            and str(current.get("final_claim_level") or "") == "fabrication_ready"
        ):
            return
        status = str(terminal.get("status") or "")
        event_name = str(terminal.get("event") or "")
        if status == "failed" or event_name == "run.failed":
            if str((current.get("agentic_loop") or {}).get("status") or "") in {"planning", "executing"}:
                diagnostic = str(terminal.get("error") or "Agentic repair coordination failed")
                if self._apply_trusted_retry_fallback(run_id, diagnostics=[diagnostic]):
                    return
                self._open_agentic_human_fallback(
                    run_id,
                    diagnostics=[diagnostic],
                    title="Agentic 修复协调失败",
                )
                return
            # An approval can make the product terminal before its best-effort
            # Agent acknowledgement finishes.  That acknowledgement is
            # diagnostic delivery evidence and must not roll a completed,
            # server-gated product back to failed.
            try:
                if self._recover_completed_gateway_chain(run_id, external_run_id):
                    return
            except GatewayError:
                pass
            self.projects.update_run(run_id, {"status": "failed"})
            return
        if status == "cancelled" or event_name == "run.cancelled":
            self.projects.update_run(run_id, {"status": "cancelled"})
            return
        try:
            result = parse_hermes_run_result(terminal.get("output"), expected_run_id=run_id)
        except HermesNativeError:
            # ToolJobs and their hashed artifacts are authoritative.  A local
            # model formatting error after the complete chain must not erase
            # the real product result or turn a failed quality gate into a
            # generic run failure.
            if self._recover_completed_gateway_chain(run_id, external_run_id):
                return
            raise
        if result["status"] == "patch_proposed":
            self._apply_agentic_plan_patch(run_id, result)
            return
        if result["status"] == "failed" and str((current.get("agentic_loop") or {}).get("status") or "") == "planning":
            diagnostics = [
                *[str(value) for value in result.get("diagnostics") or [] if str(value)],
                str(result.get("summary") or "Agentic repair roles did not produce a valid PlanPatch"),
            ]
            if self._apply_trusted_retry_fallback(run_id, diagnostics=diagnostics):
                return
            self._open_agentic_human_fallback(
                run_id, diagnostics=diagnostics, title="Agentic 修复未生成安全方案",
            )
            return
        if result["status"] == "planned":
            project = self.get_project(str(current.get("project_id") or "")) or {}
            agent_context = current.get("agent_context") if isinstance(current.get("agent_context"), dict) else {}
            try:
                parameterized_plan = apply_planning_parameter_changes(result.get("execution_plan"))
                execution_plan = validate_execution_plan(
                    parameterized_plan,
                    expected_run_id=run_id,
                    mode=str(project.get("mode") or "text"),
                    manufacturing_route=str(project.get("manufacturing_route") or "") or None,
                    include_cross_view_cartoon=bool(project.get("include_cross_view_cartoon")),
                    permitted_tool_specs=list(agent_context.get("permitted_tool_specs") or []),
                )
            except ExecutionPlanError as exc:
                raise HermesNativeError(f"Agent ExecutionPlan rejected by Product BFF: {exc}") from exc
            plan_sha256 = execution_plan_sha256(execution_plan)
            self.projects.update_run(
                run_id,
                {
                    "agent_plan_proposal": result.get("execution_plan"),
                    "compiled_execution_plan": execution_plan,
                    "agent_execution_plan": execution_plan,
                    "agent_execution_plan_sha256": plan_sha256,
                    "plan_compiler": {
                        "authority": "product_bff",
                        "status": "accepted",
                        "compiled_at": utc_now(),
                        "plan_sha256": plan_sha256,
                    },
                    "planning_reports": execution_plan["planning_reports"],
                },
            )
            self.events.append(
                run_id,
                {
                    "event_type": "handoff",
                    "agent_role": "coordinator",
                    "stage": str(current.get("current_stage") or "provide_object"),
                    "payload": {
                        "title": "NemoHermes 多 Agent 规划完成",
                        "summary": result["summary"] or "四角色本地 Qwen DAG 已完成，领域执行交给服务端 DAG。",
                        "external_agent_run_id": external_run_id,
                        "diagnostics": result["diagnostics"],
                        "plan_id": execution_plan["plan_id"],
                        "plan_sha256": plan_sha256,
                        "planned_nodes": [
                            {
                                "id": node["id"],
                                "tool": node["tool"],
                                "depends_on": node["depends_on"],
                            }
                            for node in execution_plan["nodes"]
                        ],
                        "planning_reports": execution_plan["planning_reports"],
                    },
                },
            )
            self._start_domain_dag(run_id)
            return
        discovery_diagnostics: list[str] = []
        try:
            reconciled = self._reconcile_run_gateway_jobs(
                run_id,
                self.projects.get_run(run_id) or {"run_id": run_id},
            )
            result["gateway_job_ids"] = list(
                dict.fromkeys(
                    [str(value) for value in result["gateway_job_ids"] if str(value)]
                    + [str(value) for value in reconciled.get("gateway_jobs") or [] if str(value)]
                )
            )
        except GatewayError as exc:
            discovery_diagnostics.append(f"run-scoped Gateway task discovery failed: {exc}")
        result["diagnostics"] = list(
            dict.fromkeys([str(value) for value in result["diagnostics"] if str(value)] + discovery_diagnostics)
        )
        quality_evidence = self._quality_review_evidence(result["gateway_job_ids"])
        if quality_evidence is None:
            result["quality_gate_passed"] = False
            result["claim_level"] = "diagnostic"
            result["diagnostics"] = list(dict.fromkeys(
                result["diagnostics"] + ["required quality report evidence is missing"]
            ))
        else:
            result["quality_gate_passed"] = quality_evidence["status"] == "passed"
            if not result["quality_gate_passed"]:
                result["claim_level"] = "diagnostic"
            result["diagnostics"] = list(dict.fromkeys(
                result["diagnostics"] + quality_evidence["diagnostics"]
            ))
        event_type = "failure" if result["status"] == "failed" and not result["gateway_job_ids"] else "handoff"
        if result["status"] == "completed" and result["quality_gate_passed"]:
            event_type = "completion"
        payload = {
            "title": "NemoHermes DAG run completed" if event_type != "failure" else "NemoHermes DAG reported failure",
            "summary": result["summary"],
            "external_agent_run_id": external_run_id,
            "tool_job_ids": result["gateway_job_ids"],
            "quality_gate_passed": result["quality_gate_passed"],
            "claim_level": result["claim_level"],
            "diagnostics": result["diagnostics"],
        }
        run = self.get_run(run_id) or {}
        terminal_stage = _furthest_artifact_stage(
            list(run.get("artifacts") or []),
            default=str(run.get("current_stage") or "provide_object"),
        )
        if quality_evidence is not None:
            existing_gate_ids = {
                str(gate.get("gate_id") or "")
                for gate in (self.projects.get_run(run_id) or {}).get("quality_gates") or []
                if isinstance(gate, dict)
            }
            if quality_evidence["gate_id"] not in existing_gate_ids:
                self.ingest_agent_event(
                    run_id,
                    {
                        "event_type": "gate_result",
                        "agent_role": "quality_reviewer",
                        "stage": terminal_stage,
                        "payload": {
                            "gate_id": quality_evidence["gate_id"],
                            "status": quality_evidence["status"],
                            "required": True,
                            "score": quality_evidence["score"],
                            "summary": quality_evidence["summary"],
                            "diagnostics": quality_evidence["diagnostics"],
                            "gateway_job_id": quality_evidence["job_id"],
                        },
                    },
                )
        self.projects.update_run(
            run_id,
            {
                "current_stage": terminal_stage,
                "final_claim_level": result["claim_level"],
            },
        )
        self.ingest_agent_event(
            run_id,
            {
                "event_type": event_type,
                "agent_role": "coordinator",
                "stage": terminal_stage,
                "payload": payload,
            },
        )
        if not result["quality_gate_passed"] and result["gateway_job_ids"]:
            current = self.get_run(run_id) or {}
            self.orchestrator.open_human_review(
                run_id,
                stage=str(current.get("current_stage") or "provide_object"),
                artifact_ids=[
                    str(artifact.get("artifact_id"))
                    for artifact in current.get("artifacts") or []
                    if artifact.get("artifact_id")
                ],
                diagnostics=result["diagnostics"],
                title="NemoHermes stopped for human quality review",
                summary=result["summary"] or "The run produced diagnostic evidence but did not pass required quality gates.",
            )
        elif result["status"] == "awaiting_approval":
            self.projects.update_run(run_id, {"status": "awaiting_approval"})

    def _recover_completed_gateway_chain(self, run_id: str, external_run_id: str) -> bool:
        """Use authoritative ToolJobs when Hermes fails only while formatting its final JSON."""
        persisted_run = self.projects.get_run(run_id) or {}
        project = self.get_project(str(persisted_run.get("project_id") or "")) or {}
        payload = self.gateway.list_run_jobs(run_id, limit=200)
        jobs = [job for job in payload.get("jobs") or [] if isinstance(job, dict)]
        seen_job_ids = {str(job.get("job_id") or "") for job in jobs}
        for job_id in (self.projects.get_run(run_id) or {}).get("gateway_jobs") or []:
            normalized = str(job_id or "")
            if not normalized or normalized in seen_job_ids:
                continue
            try:
                job = self.gateway.get_job(normalized)
            except GatewayError:
                continue
            if isinstance(job, dict) and str(job.get("job_id") or "") == normalized:
                jobs.append(job)
                seen_job_ids.add(normalized)
        succeeded = {
            str(job.get("tool") or "")
            for job in jobs
            if str(job.get("status") or "") == "succeeded"
        }
        execution_plan = persisted_run.get("compiled_execution_plan") or persisted_run.get("agent_execution_plan")
        if isinstance(execution_plan, dict) and execution_plan.get("nodes"):
            required = {str(node.get("tool") or "") for node in execution_plan["nodes"]}
        else:
            capture_tool = "media.prepare_text_views" if project.get("mode") == "text" else "media.prepare_views"
            required = REQUIRED_PRODUCT_CHAIN_TOOLS | {capture_tool}
        if required - succeeded:
            return False
        package_job = next(
            (
                job
                for job in reversed(jobs)
                if job.get("tool") == "product.package" and job.get("status") == "succeeded"
            ),
            None,
        )
        if package_job is None or not any(
            str(artifact.get("name") or "").endswith(".zip")
            or artifact.get("media_type") == "application/zip"
            for artifact in package_job.get("artifacts") or []
        ):
            return False
        current = self._reconcile_run_gateway_jobs(
            run_id,
            self.projects.get_run(run_id) or {"run_id": run_id},
            jobs=jobs,
        )
        quality_evidence = self._quality_review_evidence(list(current.get("gateway_jobs") or []))
        if quality_evidence is None:
            return False
        terminal_stage = _furthest_artifact_stage(
            list(current.get("artifacts") or []),
            default="print_assemble",
        )
        existing_gate_ids = {
            str(gate.get("gate_id") or "")
            for gate in current.get("quality_gates") or []
            if isinstance(gate, dict)
        }
        if quality_evidence["gate_id"] not in existing_gate_ids:
            self.ingest_agent_event(
                run_id,
                {
                    "event_type": "gate_result",
                    "agent_role": "quality_reviewer",
                    "stage": terminal_stage,
                    "payload": {
                        "gate_id": quality_evidence["gate_id"],
                        "status": quality_evidence["status"],
                        "required": True,
                        "score": quality_evidence["score"],
                        "summary": quality_evidence["summary"],
                        "diagnostics": quality_evidence["diagnostics"],
                        "gateway_job_id": quality_evidence["job_id"],
                    },
                },
            )
        if quality_evidence["status"] != "passed":
            diagnostics = list(quality_evidence["diagnostics"])
            self.projects.update_run(
                run_id,
                {"current_stage": terminal_stage, "final_claim_level": "diagnostic"},
            )
            self.ingest_agent_event(
                run_id,
                {
                    "event_type": "handoff",
                    "agent_role": "coordinator",
                    "stage": terminal_stage,
                    "payload": {
                        "title": "Product chain recovered with diagnostic quality evidence",
                        "summary": (
                            "Every mandatory ToolJob and final package succeeded, but the persisted quality "
                            "report did not meet the fabrication-ready threshold."
                        ),
                        "external_agent_run_id": external_run_id,
                        "tool_job_ids": list(current.get("gateway_jobs") or []),
                        "quality_gate_passed": False,
                        "claim_level": "diagnostic",
                        "diagnostics": diagnostics + ["Hermes terminal JSON was malformed and was recovered from ToolJobs"],
                    },
                },
            )
            if self._request_agentic_repair(
                run_id,
                trigger="quality_gate_failed",
                diagnostics=diagnostics + [str(quality_evidence.get("summary") or "quality gate failed")],
            ):
                return True
            self.orchestrator.open_human_review(
                run_id,
                stage=terminal_stage,
                artifact_ids=[
                    str(artifact.get("artifact_id"))
                    for artifact in current.get("artifacts") or []
                    if artifact.get("artifact_id")
                ],
                diagnostics=diagnostics,
                title="Product package is ready with diagnostic quality evidence",
                summary="The final package exists, but the required quality score did not pass.",
            )
            return True
        self.projects.update_run(
            run_id,
            {
                "current_stage": terminal_stage, "final_claim_level": "fabrication_ready",
                "agentic_loop": {
                    **dict((self.projects.get_run(run_id) or {}).get("agentic_loop") or {}),
                    "status": "completed",
                },
            },
        )
        server_owned_completion = external_run_id == "server-dag"
        completion_title = (
            "服务端确定性 DAG 完成全部必需 ToolJob"
            if server_owned_completion
            else "Product chain recovered from authoritative ToolJobs"
        )
        completion_summary = (
            "服务端确定性 DAG 完成全部必需 ToolJob"
            if server_owned_completion
            else (
                "NemoHermes completed every mandatory product ToolJob; its final response transport "
                "failed after packaging, so the BFF deterministically reconciled the persisted evidence."
            )
        )
        completion_diagnostics = (
            ["服务端确定性 DAG 的持久化 ToolJob 证据已完成对账"]
            if server_owned_completion
            else ["Hermes final-response transport failed after the complete server-gated chain"]
        )
        self.ingest_agent_event(
            run_id,
            {
                "event_type": "completion",
                "agent_role": "coordinator",
                "stage": terminal_stage,
                "payload": {
                    "title": completion_title,
                    "summary": completion_summary,
                    "external_agent_run_id": external_run_id,
                    "tool_job_ids": list(current.get("gateway_jobs") or []),
                    "quality_gate_passed": True,
                    "claim_level": "fabrication_ready",
                    "diagnostics": completion_diagnostics,
                },
            },
        )
        return True

    def _quality_review_evidence(self, job_ids: list[str]) -> dict[str, Any] | None:
        for job_id in reversed(job_ids):
            job = self.gateway.get_job(job_id)
            quality_tool = str(job.get("tool") or "")
            if quality_tool not in {"quality.review", "quality.house_review"}:
                continue
            report_artifact = next(
                (
                    artifact
                    for artifact in job.get("artifacts") or []
                    if str(artifact.get("name") or "").endswith("quality_report.json")
                ),
                None,
            )
            diagnostics: list[str] = []
            report: dict[str, Any] = {}
            if report_artifact is None:
                diagnostics.append(f"{quality_tool} did not publish quality_report.json")
            else:
                try:
                    data, _media_type, truncated = self.gateway.artifact_content(
                        str(report_artifact["artifact_id"]), max_bytes=2 * 1024 * 1024
                    )
                    if truncated:
                        raise ValueError("quality report exceeds 2 MiB")
                    parsed = json.loads(data.decode("utf-8"))
                    if not isinstance(parsed, dict):
                        raise ValueError("quality report must be a JSON object")
                    report = parsed
                except (GatewayError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
                    diagnostics.append(f"quality report is unreadable: {exc}")
            hard_failures = [str(value) for value in report.get("hard_failures") or [] if str(value)]
            diagnostics.extend(hard_failures)
            passed = (
                str(job.get("status") or "") == "succeeded"
                and bool(report.get("passes_70_target"))
                and not hard_failures
            )
            score = report.get("score")
            return {
                "gate_id": f"{quality_tool}:{job_id}",
                "job_id": job_id,
                "status": "passed" if passed else "failed",
                "score": score,
                "summary": (
                    f"{quality_tool} score {score} passed the required product threshold"
                    if passed
                    else f"{quality_tool} score {score} did not pass the required product threshold"
                ),
                "diagnostics": list(dict.fromkeys(diagnostics)),
            }
        return None

    def _probe_agent(self, *, allow_runtime_attestation: bool = False) -> dict[str, Any]:
        if not self.agent.available:
            return {
                "status": "not_configured",
                "role": "hermes_agent",
                "agent_id": None,
                "registration_mode": "agentd_dynamic",
                "toolset_sha256": None,
                "tools": [],
                "diagnostics": ["NemoHermes CLI is not configured"],
            }
        try:
            health = self.agent.health()
            capabilities = self.agent.capabilities()
            diagnostics: list[str] = []
            if health.get("ok") is not True:
                diagnostics.extend(str(value) for value in health.get("diagnostics") or ["NemoHermes health check failed"])
            if health.get("role") != "nemohermes_dag":
                diagnostics.append(f"NemoHermes health role mismatch: {health.get('role')!r}")
            if capabilities.get("schema_version") != "1.0":
                diagnostics.append(f"NemoHermes capability schema mismatch: {capabilities.get('schema_version')!r}")
            if capabilities.get("role") != "hermes_agent":
                diagnostics.append(f"NemoHermes capability role mismatch: {capabilities.get('role')!r}")
            agent_id = str(capabilities.get("agent_id") or "")
            if not agent_id:
                diagnostics.append("NemoHermes capability response is missing agent_id")
            if self.settings.agentd_model != "qwen-local":
                diagnostics.append("LOWPOLY_AGENTD_MODEL must be qwen-local")
            if capabilities.get("model") != "qwen-local":
                diagnostics.append(f"NemoHermes model must be qwen-local, got {capabilities.get('model')!r}")
            if capabilities.get("inference_backend") != "local_vllm":
                diagnostics.append("NemoHermes inference backend is not local_vllm")
            dag = capabilities.get("dag")
            if not isinstance(dag, dict) or dag.get("enabled") is not True:
                diagnostics.append("agentd DAG orchestration is not enabled")
                dag = {}
            if dag.get("worker_model") != "qwen-local":
                diagnostics.append("agentd DAG worker model must be qwen-local")
            required_agents = {"hermes", "claude-code", "codex", "opencode"}
            if not required_agents.issubset(set(str(value) for value in dag.get("worker_agents") or [])):
                diagnostics.append("agentd DAG is missing one or more required worker agents")
            attestations: dict[str, Any] = {}
            if allow_runtime_attestation:
                for server, tools in (
                    (self.settings.agentd_mcp_server, REQUIRED_AGENTD_DAG_TOOLS),
                    (self.settings.lowpoly_mcp_server, DEFAULT_REQUIRED_MCP_TOOLS),
                ):
                    try:
                        attestations[server] = self.agent.probe_mcp_runtime(server, tools)
                    except AgentAdapterError as exc:
                        diagnostics.append(str(exc))
            diagnostics.extend(str(value) for value in capabilities.get("diagnostics") or [])
            return {
                "status": "available" if not diagnostics else "unavailable",
                "role": capabilities.get("role"),
                "agent_id": agent_id or None,
                "registration_mode": "agentd_dynamic",
                "toolset_sha256": None,
                "tools": [],
                "mcp_server": self.settings.lowpoly_mcp_server,
                "mcp_tools": list(DEFAULT_REQUIRED_MCP_TOOLS),
                "agentd_mcp_server": self.settings.agentd_mcp_server,
                "worker_model": self.settings.agentd_model,
                "runtime_attestations": attestations,
                "diagnostics": list(dict.fromkeys(diagnostics)),
            }
        except AgentAdapterError as exc:
            return {
                "status": "unavailable",
                "role": "hermes_agent",
                "agent_id": None,
                "registration_mode": "agentd_dynamic",
                "toolset_sha256": None,
                "tools": [],
                "diagnostics": [str(exc)],
            }

def _build_agent_execution_context(
    project: dict[str, Any],
    run: dict[str, Any],
    effective_capabilities: dict[str, Any],
    *,
    public_base_url: str,
) -> dict[str, Any]:
    permitted_specs = [
        {"name": str(item["name"]), "version": str(item["version"])}
        for item in effective_capabilities.get("tools") or []
        if item.get("available") and item.get("name") and item.get("version")
    ]
    sources: list[dict[str, Any]] = []
    for source in project.get("sources") or []:
        exported = {key: value for key, value in source.items() if key != "path"}
        exported["gateway_path"] = str(source.get("path") or "")
        for key in ("view_url", "download_url"):
            value = str(exported.get(key) or "")
            if value.startswith("/"):
                exported[key] = public_base_url + value
        sources.append(exported)
    agent = effective_capabilities.get("agent") or {}
    return {
        "intent": str(project.get("prompt") or ""),
        "manufacturing_route": str(project.get("manufacturing_route") or "template"),
        "include_cross_view_cartoon": bool(project.get("include_cross_view_cartoon")),
        "sources": sources,
        "permitted_tool_specs": permitted_specs,
        "capability_snapshot": {
            "toolset_sha256": _toolset_sha256(permitted_specs),
            "gateway_profile": str(effective_capabilities.get("profile") or run.get("execution_profile") or ""),
            "hermes_agent_id": str(agent.get("agent_id") or ""),
            "registration_mode": str(agent.get("registration_mode") or ""),
        },
    }


def _continuation_evidence_snapshot(run: dict[str, Any]) -> dict[str, Any]:
    artifacts: list[dict[str, Any]] = []
    artifact_fields = (
        "artifact_id",
        "name",
        "label",
        "kind",
        "uri",
        "media_type",
        "sha256",
        "size_bytes",
        "stage",
        "producer",
    )
    for artifact in run.get("artifacts") or []:
        if (
            not isinstance(artifact, dict)
            or not str(artifact.get("artifact_id") or "")
            or artifact.get("superseded_by_job_id")
            or not _continuation_artifact_relevant(artifact)
        ):
            continue
        artifacts.append(
            {
                key: artifact[key]
                for key in artifact_fields
                if artifact.get(key) not in (None, "")
            }
        )
    return {
        "current_stage": str(run.get("current_stage") or "provide_object"),
        "claim_level": str(run.get("final_claim_level") or "diagnostic"),
        "gateway_job_ids": list(
            dict.fromkeys(str(value) for value in run.get("gateway_jobs") or [] if str(value))
        ),
        "artifacts": artifacts,
        "quality_gates": [
            {
                key: item[key]
                for key in ("gate_id", "stage", "status", "required", "report_artifact_ids")
                if item.get(key) not in (None, "")
            }
            for item in run.get("quality_gates") or []
            if isinstance(item, dict)
        ],
        "review_tasks": [
            {
                key: item[key]
                for key in (
                    "review_id",
                    "stage",
                    "attempt",
                    "status",
                    "resolution",
                    "resolution_note",
                )
                if item.get(key) not in (None, "")
            }
            for item in run.get("review_tasks") or []
            if isinstance(item, dict)
        ],
        "last_human_remediation": (
            dict(run["last_human_remediation"])
            if isinstance(run.get("last_human_remediation"), dict)
            else None
        ),
    }


_CONTINUATION_REPORT_BASENAMES = {
    "preflight.json",
    "capture_manifest.json",
    "hunyuan_mv_input_manifest.json",
    "source_profile.json",
    "part_segments.json",
    "semantic_parts.json",
    "recipe.json",
    "primitive_graph.json",
    "primitive_graph_assembled.json",
    "connector_plan.json",
    "cut_plan.json",
    "assembly_plan.json",
    "quality_report.json",
    "quality_optimization_plan.json",
    "hunyuan_official_paint_quality_gate.json",
    "product_package_manifest.json",
}


def _continuation_artifact_relevant(artifact: dict[str, Any]) -> bool:
    """Keep the exact reusable product graph without replaying raw capture bulk."""
    name = str(artifact.get("name") or "")
    basename = Path(name).name
    kind = str(artifact.get("kind") or "")
    media_type = str(artifact.get("media_type") or "")
    producer = artifact.get("producer") if isinstance(artifact.get("producer"), dict) else {}
    producer_tool = str(producer.get("tool") or "")
    if basename in {"command.log", "tool_result.json"}:
        return False
    if kind in {"model", "manual", "dieline"} or media_type.startswith("model/") or basename.endswith((".glb", ".obj")):
        if producer_tool == "segment.p3sam" and basename != "p3sam_cleaned_mesh.glb":
            return False
        return True
    if basename in _CONTINUATION_REPORT_BASENAMES:
        return True
    return basename in {"layout.pdf", "layout.svg", "layout.dxf", "assembly_guide.html", "assembly_guide.svg"}


def _safe_filename(value: str) -> str:
    name = Path(value).name.replace("\x00", "")
    cleaned = "".join(character if character.isalnum() or character in {".", "-", "_"} else "_" for character in name)
    return cleaned[:120] or "upload.bin"


def _artifact_stage(artifact: dict[str, Any], *, fallback: str = "provide_object") -> str:
    producer = str((artifact.get("producer") or {}).get("tool") or "")
    name = str(artifact.get("name") or artifact.get("label") or artifact.get("uri") or "").lower()
    if producer in {"shape.hunyuan3d_2mv", "segment.p3sam", "texture.hunyuan3d_paint"}:
        return "inspect_3d"
    if producer in {"abstract.plan", "abstract.build", "connector.solve", "papercraft.cutplan", "papercraft.unfold"}:
        return "design_papercraft"
    if producer in {
        "manual.compile", "quality.review", "architecture.house_analyze",
        "papercraft.house_compile", "quality.house_review", "product.package",
    }:
        return "print_assemble"
    if producer == "papercraft.pipeline":
        if any(token in name for token in ("manual", "assembly", "quality", "package", ".zip")):
            return "print_assemble"
        if any(token in name for token in ("paper/", "layout", "dieline", "cut_plan", "connector", "abstract_mesh")):
            return "design_papercraft"
        if any(token in name for token in (".glb", ".gltf", ".obj", "part_segment", "texture")):
            return "inspect_3d"
    if producer in {"media.prepare_views", "media.prepare_text_views"}:
        if any(token in name for token in ("normalized/", "source_adaptation/", "capture_ingest")):
            return "provide_object"
        return "confirm_subject"
    return fallback if fallback in STAGES else "provide_object"


def _furthest_artifact_stage(artifacts: list[dict[str, Any]], *, default: str = "provide_object") -> str:
    candidates = [default] + [_artifact_stage(item, fallback=default) for item in artifacts]
    valid = [stage for stage in candidates if stage in STAGES]
    return max(valid, key=STAGES.index) if valid else "provide_object"


def _public_gateway_job(job: dict[str, Any]) -> dict[str, Any]:
    provenance = job.get("provenance") if isinstance(job.get("provenance"), dict) else {}
    error = job.get("error") if isinstance(job.get("error"), dict) else None
    return {
        "job_id": str(job.get("job_id") or ""),
        "tool": str(job.get("tool") or ""),
        "tool_version": str(job.get("tool_version") or ""),
        "profile": str(job.get("profile") or ""),
        "status": str(job.get("status") or "unknown"),
        "created_at": job.get("created_at"),
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "progress": job.get("progress"),
        "artifact_count": len(job.get("artifacts") or []),
        "diagnostics": [str(value) for value in job.get("diagnostics") or [] if str(value)],
        "client_request_id": str(provenance.get("client_request_id") or ""),
        "error": (
            {
                "code": str(error.get("code") or "gateway_job_failed"),
                "message": str(error.get("message") or "Gateway task failed"),
                "retryable": bool(error.get("retryable")),
            }
            if error
            else None
        ),
    }


def _agentd_dag_projection(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize agentd's authoritative record for the Product read model."""
    nodes = []
    for raw in payload.get("nodes") or []:
        if not isinstance(raw, dict):
            continue
        node = dict(raw)
        node["id"] = str(node.pop("node_id", node.get("id") or ""))
        nodes.append(node)
    return {
        key: value
        for key, value in {
            **payload,
            "coordinator": "agentd",
            "execution_authority": "agentd",
            "nodes": nodes,
        }.items()
        if key not in {"context", "output_contracts"}
    }


def _domain_tool_stage(tool: str) -> str:
    if tool in {"media.prepare_text_views", "media.prepare_views"}:
        return "confirm_subject"
    if tool in {"shape.hunyuan3d_2mv", "segment.p3sam"}:
        return "inspect_3d"
    if tool in {
        "abstract.plan", "abstract.build", "connector.solve", "papercraft.cutplan",
        "papercraft.unfold", "texture.hunyuan3d_paint", "architecture.house_analyze",
        "papercraft.house_compile",
    }:
        return "design_papercraft"
    return "print_assemble"


def _domain_tool_role(tool: str) -> str:
    if tool.startswith("media."):
        return "input_curator"
    if tool.startswith("shape."):
        return "reconstruction"
    if tool.startswith("segment."):
        return "part_analyst"
    if tool.startswith("texture."):
        return "texture_artist"
    if tool.startswith("abstract."):
        return "abstraction_engineer"
    if tool == "manual.compile":
        return "manual_compiler"
    if tool in {"quality.review", "quality.house_review"}:
        return "quality_reviewer"
    return "papercraft_engineer"


def _texture_artifact_contract(artifacts: list[dict[str, Any]]) -> dict[str, Any]:
    current = [
        artifact
        for artifact in artifacts
        if isinstance(artifact, dict) and not artifact.get("superseded_by_job_id")
    ]
    by_role: dict[str, list[str]] = {
        "base_geometry": [],
        "abstract_geometry": [],
        "texture_map": [],
        "textured_geometry": [],
    }
    final_abstract_geometry_ids: list[str] = []
    final_textured_geometry_seen = False
    paint_seen = False
    for artifact in current:
        artifact_id = str(artifact.get("artifact_id") or "")
        if not artifact_id:
            continue
        producer = str((artifact.get("producer") or {}).get("tool") or "")
        paint_seen = paint_seen or producer == "texture.hunyuan3d_paint"
        role = artifact_role_for(artifact)
        if role in by_role:
            by_role[role].append(artifact_id)
        basename = Path(str(artifact.get("name") or artifact.get("label") or "")).name.lower()
        if role == "abstract_geometry" and basename == "abstract_mesh.glb":
            final_abstract_geometry_ids.append(artifact_id)
        if role == "textured_geometry" and basename == "textured_abstract_mesh.glb":
            final_textured_geometry_seen = True
    uses_final_papercraft_geometry = final_textured_geometry_seen
    associated_base_ids = (
        final_abstract_geometry_ids
        if uses_final_papercraft_geometry
        else by_role["base_geometry"]
    )
    required_associations = {
        "base_geometry": associated_base_ids,
        "texture_map": by_role["texture_map"],
        "textured_geometry": by_role["textured_geometry"],
    }
    missing = [role for role, artifact_ids in required_associations.items() if not artifact_ids]
    if not paint_seen:
        status = "not_run"
        diagnostics: list[str] = []
    elif missing:
        status = "failed"
        diagnostics = ["texture artifact association is missing: " + ", ".join(missing)]
    else:
        status = "passed"
        diagnostics = []
    return {
        "schema_version": "1.0",
        "association_status": status,
        "base_geometry_artifact_ids": associated_base_ids,
        "texture_map_artifact_ids": by_role["texture_map"],
        "textured_geometry_artifact_ids": by_role["textured_geometry"],
        "input_geometry_role": (
            "final_papercraft_abstract_geometry"
            if uses_final_papercraft_geometry
            else "reconstruction_base_geometry"
        ),
        "diagnostics": diagnostics,
        "quality_claimed": False,
    }


def _supersede_replaced_artifacts(
    existing: list[dict[str, Any]],
    reconciled_jobs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    replacements: dict[str, str] = {}
    ordered_jobs = sorted(
        reconciled_jobs,
        key=lambda job: str(job.get("created_at") or ""),
    )
    for job in ordered_jobs:
        for artifact in job.get("artifacts") or []:
            producer = artifact.get("producer") or {}
            tool = str(producer.get("tool") or "")
            producer_job_id = str(producer.get("job_id") or "")
            if tool in REPLACEABLE_ARTIFACT_TOOLS and producer_job_id:
                replacements[tool] = producer_job_id
    result: list[dict[str, Any]] = []
    for artifact in existing:
        updated = dict(artifact)
        producer = updated.get("producer") or {}
        tool = str(producer.get("tool") or "")
        producer_job_id = str(producer.get("job_id") or "")
        replacement_job_id = replacements.get(tool)
        if replacement_job_id and producer_job_id and producer_job_id != replacement_job_id:
            updated["superseded_by_job_id"] = replacement_job_id
        elif replacement_job_id and producer_job_id == replacement_job_id:
            updated.pop("superseded_by_job_id", None)
        result.append(updated)
    return result


def _bounded_conversation_snapshot(
    run: dict[str, Any], project: dict[str, Any], events: list[dict[str, Any]],
) -> dict[str, Any]:
    def error_message(value: object) -> str:
        if isinstance(value, dict):
            return str(value.get("message") or value.get("code") or "")[:500]
        return str(value or "")[:500]

    execution_dag = run.get("execution_dag") or {}
    raw_nodes = execution_dag.get("nodes") if isinstance(execution_dag, dict) else []
    if isinstance(raw_nodes, dict):
        raw_nodes = [{"id": key, **(value if isinstance(value, dict) else {})} for key, value in raw_nodes.items()]
    nodes = [
        {
            "id": str(node.get("id") or node.get("node_id") or ""),
            "tool": str(node.get("tool") or ""),
            "status": str(node.get("status") or ""),
            "attempts": int(node.get("attempts") or 0),
            "error": error_message(node.get("error")),
        }
        for node in (raw_nodes or [])
        if isinstance(node, dict)
    ][:24]
    jobs = [
        {
            "job_id": str(job.get("job_id") or ""),
            "tool": str(job.get("tool") or job.get("tool_name") or ""),
            "status": str(job.get("status") or ""),
            "progress": job.get("progress"),
            "artifact_count": len(job.get("artifacts") or []),
            "diagnostics": [str(value)[:300] for value in (job.get("diagnostics") or [])[:3]],
            "error": error_message(job.get("error")),
        }
        for job in (run.get("gateway_jobs") or [])
        if isinstance(job, dict)
    ][-24:]
    artifacts = [
        {
            "artifact_id": str(artifact.get("artifact_id") or ""),
            "name": str(artifact.get("name") or artifact.get("label") or "")[:240],
            "kind": str(artifact.get("kind") or ""),
            "media_type": str(artifact.get("media_type") or ""),
            "producer_tool": str((artifact.get("producer") or {}).get("tool") or ""),
        }
        for artifact in (run.get("artifacts") or [])
        if isinstance(artifact, dict) and not artifact.get("superseded_by_job_id")
    ][-24:]
    recent_events = [
        {
            "sequence": event.get("sequence"),
            "event_type": str(event.get("event_type") or ""),
            "agent_role": str(event.get("agent_role") or ""),
            "stage": str(event.get("stage") or ""),
            "title": str((event.get("payload") or {}).get("title") or "")[:240],
            "summary": str((event.get("payload") or {}).get("summary") or "")[:500],
        }
        for event in events[-8:]
        if isinstance(event, dict)
    ]
    return {
        "run_id": str(run.get("run_id") or ""),
        "project_id": str(run.get("project_id") or ""),
        "project_prompt": str(project.get("prompt") or "")[:1000],
        "status": str(run.get("status") or ""),
        "current_stage": str(run.get("current_stage") or ""),
        "execution_profile": str(run.get("execution_profile") or ""),
        "updated_at": str(run.get("updated_at") or ""),
        "execution_dag": {
            "status": str(execution_dag.get("status") or "") if isinstance(execution_dag, dict) else "",
            "nodes": nodes,
        },
        "gateway_jobs": jobs,
        "gateway_job_count": len(run.get("gateway_jobs") or []),
        "artifacts": artifacts,
        "artifact_count": len(run.get("artifacts") or []),
        "quality_gates": list(run.get("quality_gates") or [])[-4:],
        "review_tasks": list(run.get("review_tasks") or [])[-4:],
        "recent_events": recent_events,
    }


def _toolset_sha256(tools: list[dict[str, Any]]) -> str:
    normalized = sorted(
        ({"name": str(item.get("name") or ""), "version": str(item.get("version") or "")} for item in tools),
        key=lambda item: (item["name"], item["version"]),
    )
    encoded = json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _native_tool_registered(native_tools: list[Any], required_name: str) -> bool:
    for value in native_tools:
        name = str(value or "")
        if name == required_name or name.endswith(f"__{required_name}"):
            return True
    return False
