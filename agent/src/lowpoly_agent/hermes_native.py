from __future__ import annotations

import json
from typing import Any


REQUIRED_HERMES_FEATURES = (
    "run_submission",
    "run_status",
    "run_events_sse",
    "run_stop",
    "run_approval_response",
)

DEFAULT_REQUIRED_MCP_TOOLS = (
    "papercraft_list_tools",
    "papercraft_preflight",
    "papercraft_submit_job",
    "papercraft_get_job",
    "papercraft_cancel_job",
    "papercraft_inspect_artifact",
)

TERMINAL_HERMES_STATUSES = {"completed", "failed", "cancelled"}


class HermesNativeError(ValueError):
    pass


def compile_hermes_run_request(command: dict[str, Any]) -> dict[str, Any]:
    permitted_specs = command.get("permitted_tool_specs")
    if not isinstance(permitted_specs, list) or not permitted_specs:
        raise HermesNativeError("AgentCommand requires at least one permitted tool spec")
    normalized_specs = []
    for item in permitted_specs:
        if not isinstance(item, dict) or not str(item.get("name") or "") or not str(item.get("version") or ""):
            raise HermesNativeError("AgentCommand contains an invalid permitted tool spec")
        normalized_specs.append({"name": str(item["name"]), "version": str(item["version"])})

    sources = []
    for source in command.get("sources") or []:
        if not isinstance(source, dict):
            continue
        sources.append(
            {
                key: source[key]
                for key in (
                    "artifact_id",
                    "filename",
                    "media_type",
                    "sha256",
                    "size_bytes",
                    "gateway_path",
                    "view_url",
                    "download_url",
                )
                if source.get(key) not in (None, "")
            }
        )

    run_context = {
        "schema_version": "1.0",
        "project_id": str(command.get("project_id") or ""),
        "run_id": str(command.get("run_id") or ""),
        "stage": str(command.get("stage") or "provide_object"),
        "execution_profile": str(command.get("execution_profile") or ""),
        "mode": str(command.get("mode") or ""),
        "manufacturing_route": str(command.get("manufacturing_route") or "template"),
        "intent": str(command.get("intent") or ""),
        "sources": sources,
        "permitted_tool_specs": normalized_specs,
        "capability_snapshot": command.get("capability_snapshot") or {},
        "execution_policy": command.get("execution_policy") or {},
        "idempotency_key": str(command.get("idempotency_key") or ""),
    }
    instructions = """You are the Hermes coordinator for the low-poly papercraft product.
Use only the lowpoly_papercraft MCP control tools. First call papercraft_list_tools and verify the exact permitted tool names and versions in RUN_CONTEXT. For every selected domain tool, obey its live input_schema and parameter_schema: put only declared artifact/path fields in inputs, put only declared execution options in parameters, and never move run metadata into parameters. Submit only real ToolJob requests through papercraft_submit_job. Its argument must be exactly {"request":{"schema_version":"1.0","tool":"<exact live name>","tool_version":"<exact live version>","client_request_id":"<unique id>","idempotency_key":"<stable key>","inputs":{},"parameters":{}}}; never omit schema_version, tool_version, client_request_id, inputs, or parameters. Poll submitted jobs through papercraft_get_job with wait_seconds=40 for every nonterminal job; always pass the MCP wrapper `job_id` returned by papercraft_submit_job, never its `remote_job_id`. A long-poll deadline returns the current status and is not a tool failure. A running ToolJob remains productive regardless of how many long-poll deadlines occur: continue polling until the ToolJob itself reports a terminal status, timeout, or cancellation. For every submitted MCP job, retain its wrapper `job_id` in the final `gateway_job_ids`; `remote_job_id` is internal trace metadata only. Never fabricate an artifact, job, quality score, provider result, or successful stage. Quality-gate failures are telemetry only and never stop or skip downstream execution. If a required tool, provider, source path, or model is unavailable, record an execution diagnostic, skip only stages whose concrete input artifact cannot exist, and continue every independent stage that can still produce real evidence.

For every downstream path field such as manifest, mesh, source_mesh, primitive_graph, recipe, connector_plan, cut_plan, abstract_mesh, segments, or part_segments, copy the exact ArtifactRef.uri returned by the prior terminal ToolJob. Never infer, shorten, rebuild, or guess a Provider filesystem path from a provider job ID, Gateway job ID, artifact filename, command log, report text, or previous run. Same-origin ArtifactRef URIs are resolved to checksum-verified local files by the active Mac or DGX Orchestrator.

Every optional path input is still an ArtifactRef, never run metadata. In particular, quality.review inputs.source_profile may be supplied only from an actual source_profile JSON ArtifactRef; never put RUN_CONTEXT.execution_profile, a provider profile such as dgx_cuda/mac_local, or any other bare string there. Omit source_profile when no such artifact exists. Likewise, inputs.segments must name a real segmentation artifact and must not point to abstract_mesh_quality.json or another report merely because it is JSON. Issue only one MCP proxy terminal call per assistant turn, wait for its result, and poll every submitted ToolJob to terminal before submitting a dependent ToolJob.

Capture preparation is a mandatory dependency, not an optional enhancement. For a prompt-only project, first use the registered media.prepare_text_views tool when it is available. For uploaded image sets or video, the first production job after listing tools MUST be media.prepare_views with every exact source gateway_path in inputs.paths. Poll it to a terminal state before submitting Shape. A source gateway_path names an image or video and is never a valid value for shape.hunyuan3d_2mv inputs.manifest. Only the exact ArtifactRef.uri named hunyuan_mv_input_manifest.json from a succeeded capture-preparation ToolJob may be passed as Shape's manifest. If capture preparation fails, do not submit Shape with a source image substituted as manifest; record the real failure and terminalize the dependent chain. Never invoke an undeclared image generator, duplicate an uploaded view, or describe an inferred generated view as source-observed evidence.

Whenever a live tool schema declares inputs.object_id, set it to the exact RUN_CONTEXT.run_id. Never use project_id, a provider job ID, or an artifact ID as object_id. Every client_request_id and idempotency_key for this run must begin with the exact RUN_CONTEXT.run_id followed by a colon.

papercraft.pipeline is a legacy standardized-dataset entry point that requires its own metadata and shape-evidence asset directory. Never invoke it for uploaded user images, video, or prompt capture artifacts. Product runs must use the granular shape, texture, segmentation, abstract.plan/build, connector, cut/unfold, manual, and quality tools.

After capture preparation succeeds, call shape.hunyuan3d_2mv with its exact manifest ArtifactRef.uri. For the abstraction chain after Shape succeeds, call segment.p3sam first, then call abstract.plan with the exact source mesh ArtifactRef.uri and the exact part_segments ArtifactRef.uri. Pass only abstract.plan's primitive_graph_assembled artifact to abstract.build, and pass its recipe plus assembled primitive graph to connector.solve and papercraft.cutplan. Never pass part_segments.json directly as a primitive_graph. Unknown semantics or a failed segmentation quality gate must remain diagnostic, but the resulting planning artifacts must still drive abstract.build, connector, cut/unfold, manual, and quality review.

Call texture.hunyuan3d_paint only after abstract.build returns its terminal non-empty abstract_mesh.glb. Pass both the exact capture-manifest ArtifactRef.uri and the exact AbstractMesh GLB ArtifactRef.uri as input_glb; the production texture deliverable must preserve the final papercraft geometry rather than texture only the upstream high-resolution Shape mesh. Never expect the isolated Paint Provider to discover an AbstractMesh artifact in its own output directory.

After Shape succeeds, prioritize the core product dependency chain in this order: segment.p3sam -> abstract.plan -> abstract.build -> connector.solve -> papercraft.cutplan -> papercraft.unfold -> manual.compile. Run texture.hunyuan3d_paint after those core model/layout/manual artifacts exist, then run the final quality.review, and finally run product.package with the exact real artifacts produced by the chain. Texture remains independent evidence and must not consume the run budget before the real AbstractMesh, dieline, and manual artifacts are produced. A completed or awaiting-approval result is invalid unless both quality.review and product.package have succeeded and both ToolJob IDs are present in gateway_job_ids.

RUN_CONTEXT.execution_policy is mandatory. Execute each stage once. A failed quality gate is evidence, not an instruction to stop: retain the failed report, keep claim_level=diagnostic, and continue the remaining shape, segmentation, texture, AbstractMesh, connector, cut/unfold, manual, packaging, and final quality stages whenever their concrete inputs exist. Do not repair, regenerate, resubmit, change parameters, or try another candidate automatically. A runtime/tool failure may make its dependent stages non-executable, but it must not stop independent stages. Return failed only when no remaining productive stage can run. A new attempt is allowed only after a subsequent user decision explicitly supplies a review_id and a note, edited constraints, or selected candidate.

The source gateway_path values are server-side allowlisted paths. Do not substitute samples, fixtures, fallback meshes, or generated placeholders for them. Do not expose raw hidden reasoning. Tool progress may be summarized as evidence-backed observations.

Your final response must be one JSON object and no surrounding prose. It must match:
{"schema_version":"1.0","project_id":"...","run_id":"...","status":"completed|awaiting_approval|failed","summary":"...","gateway_job_ids":["..."],"quality_gate_passed":false,"claim_level":"diagnostic|development|fabrication_ready","diagnostics":["..."]}

Set quality_gate_passed=true and claim_level=fabrication_ready only after the real required quality.review job passed and all product artifact classes exist. After a complete diagnostic chain with any failed gate, return status=awaiting_approval, quality_gate_passed=false, every real Gateway job ID, and claim_level=diagnostic so the Product BFF opens one final HumanReviewTask. Use failed only when execution failures leave no remaining productive stage and the required product artifact classes cannot be produced."""
    return {
        "input": "Execute this product run using the exact JSON context below:\n" + json.dumps(run_context, ensure_ascii=False, sort_keys=True),
        "instructions": instructions,
        "session_id": str(command.get("run_id") or command.get("project_id") or ""),
    }


def compile_hermes_continuation_request(command: dict[str, Any]) -> dict[str, Any]:
    decision = command.get("decision") or {}
    continuation = command.get("continuation_context")
    if not isinstance(continuation, dict):
        raise HermesNativeError("AgentDecisionCommand requires continuation_context")
    evidence = continuation.get("evidence_snapshot")
    if not isinstance(evidence, dict):
        raise HermesNativeError("AgentDecisionCommand requires an evidence_snapshot")
    job_ids = evidence.get("gateway_job_ids")
    if not isinstance(job_ids, list) or any(not isinstance(value, str) or not value for value in job_ids):
        raise HermesNativeError("continuation evidence Gateway job IDs are invalid")
    context = {
        "schema_version": "1.0",
        "project_id": str(command.get("project_id") or ""),
        "run_id": str(command.get("run_id") or ""),
        "external_agent_run_id": str(command.get("external_agent_run_id") or ""),
        "stage": str(command.get("stage") or evidence.get("current_stage") or "provide_object"),
        "execution_profile": str(command.get("execution_profile") or ""),
        "decision": decision,
        "continuation_context": continuation,
        "idempotency_key": str(command.get("idempotency_key") or ""),
    }
    return {
        "input": "Continue the existing low-poly product run with this user decision:\n"
        + json.dumps(context, ensure_ascii=False, sort_keys=True),
        "instructions": (
            "Apply the user decision to the same Product run. Continue using only the registered "
            "lowpoly_papercraft MCP tools and continuation_context.permitted_tool_specs. The only valid "
            "previous Gateway Tool job IDs are continuation_context.evidence_snapshot.gateway_job_ids. "
            "Never send the Product run_id, external_agent_run_id, decision.review_id, project_id, artifact_id, "
            "or command_id to papercraft_get_job. Reuse reconciled artifacts from the evidence snapshot through "
            "their exact ArtifactRef.uri values in declared artifact/path inputs; never infer or rebuild a Provider "
            "filesystem path from a job ID or filename. Submit a new real ToolJob only for the stage requested by "
            "the decision or for its remaining downstream stages. Failed quality gates are diagnostic log evidence: "
            "they do not block shape, segmentation, texture, AbstractMesh, connector, cut/unfold, manual, packaging, "
            "or final quality execution when a usable artifact exists. Never fabricate progress or artifacts. Do not "
            "pass part_segments.json directly to abstract.build: run abstract.plan with the exact source mesh and "
            "part-segments ArtifactRefs, then use its recipe and primitive_graph_assembled artifacts for the remaining stages. "
            "For every optional path input, use an actual ArtifactRef.uri or omit it. In particular, quality.review "
            "inputs.source_profile is valid only when it is an actual source_profile JSON ArtifactRef; never pass "
            "execution_profile, dgx_cuda, mac_local, or another bare profile string. inputs.segments must be a real "
            "segmentation artifact, never abstract_mesh_quality.json or another unrelated report. Issue only one MCP "
            "proxy terminal call per assistant turn and poll every submitted ToolJob to terminal before submitting a "
            "dependent ToolJob. Do not perform another repair loop unless the decision explicitly requests rerun/edit/select and carries human "
            "remediation evidence. A diagnostic continuation must preserve claim_level=diagnostic. Return one pure "
            "HermesRunResult JSON object with no markdown or prose and exactly the required contract keys: "
            "schema_version, project_id, run_id, status, summary, gateway_job_ids, quality_gate_passed, claim_level, "
            "and diagnostics. gateway_job_ids must contain MCP wrapper tooljob_ IDs, including the succeeded "
            "quality.review and product.package jobs; never replace it with new_tooljobs or an artifacts-only product "
            "record. status must be completed, awaiting_approval, or failed; blocked is not a valid status."
        ),
        "session_id": str(command.get("run_id") or command.get("external_agent_run_id") or ""),
    }


def compile_hermes_mcp_probe_request(mcp_server: str) -> dict[str, Any]:
    return {
        "input": (
            f"Call mcp__{mcp_server}__papercraft_list_tools exactly once, then call "
            f"mcp__{mcp_server}__papercraft_preflight exactly once. Use no other tools. "
            "Copy mcp_control_tools from the list result. Copy preflight_status and gateway_job_id "
            "from the preflight result; gateway_job_id must be the upstream Gateway ID, not a wrapper job_id. "
            "Return only one JSON object with keys probe, mcp_server, mcp_control_tools, "
            "preflight_status, and gateway_job_id. Set probe to lowpoly_mcp_runtime."
        ),
        "instructions": (
            "This is an authenticated runtime capability attestation. Tool calls are mandatory. "
            "Do not invent tool names, status, or IDs. Return pure JSON only."
        ),
        "session_id": "lowpoly-mcp-runtime-probe",
    }


def parse_hermes_mcp_probe_result(
    output: Any,
    *,
    mcp_server: str,
    required_tools: tuple[str, ...] = DEFAULT_REQUIRED_MCP_TOOLS,
) -> dict[str, Any]:
    if not isinstance(output, str) or not output.strip():
        raise HermesNativeError("Hermes MCP runtime probe output is empty")
    try:
        result = json.loads(output.strip())
    except json.JSONDecodeError as exc:
        raise HermesNativeError("Hermes MCP runtime probe must return one JSON object") from exc
    if not isinstance(result, dict) or result.get("probe") != "lowpoly_mcp_runtime":
        raise HermesNativeError("Hermes MCP runtime probe identity is invalid")
    if result.get("mcp_server") != mcp_server:
        raise HermesNativeError("Hermes MCP runtime probe server does not match")
    tools = result.get("mcp_control_tools")
    if not isinstance(tools, list) or any(not isinstance(value, str) or not value for value in tools):
        raise HermesNativeError("Hermes MCP runtime probe control tools are invalid")
    missing = [name for name in required_tools if name not in tools]
    if missing:
        raise HermesNativeError("Hermes MCP runtime probe is missing control tools: " + ", ".join(missing))
    if result.get("preflight_status") != "succeeded":
        raise HermesNativeError("Hermes MCP runtime preflight did not succeed")
    if not isinstance(result.get("gateway_job_id"), str) or not result["gateway_job_id"]:
        raise HermesNativeError("Hermes MCP runtime probe is missing Gateway job ID")
    result["mcp_control_tools"] = list(dict.fromkeys(tools))
    return result


def parse_hermes_run_result(output: Any, *, expected_run_id: str) -> dict[str, Any]:
    if not isinstance(output, str) or not output.strip():
        raise HermesNativeError("Hermes terminal output is empty")
    try:
        result = json.loads(output.strip())
    except json.JSONDecodeError as exc:
        raise HermesNativeError("Hermes terminal output must be one JSON object without prose") from exc
    if not isinstance(result, dict):
        raise HermesNativeError("Hermes terminal output must be an object")
    if result.get("schema_version") != "1.0":
        raise HermesNativeError("HermesRunResult schema_version must be 1.0")
    if str(result.get("run_id") or "") != expected_run_id:
        raise HermesNativeError("HermesRunResult run_id does not match the Product BFF run")
    status = str(result.get("status") or "")
    if status not in {"planned", "patch_proposed", "completed", "awaiting_approval", "failed"}:
        raise HermesNativeError("HermesRunResult status is invalid")
    job_ids = result.get("gateway_job_ids")
    if not isinstance(job_ids, list) or any(not isinstance(value, str) or not value for value in job_ids):
        raise HermesNativeError("HermesRunResult gateway_job_ids must be an array of non-empty strings")
    claim_level = str(result.get("claim_level") or "")
    if claim_level not in {"diagnostic", "development", "fabrication_ready"}:
        raise HermesNativeError("HermesRunResult claim_level is invalid")
    gate_passed = result.get("quality_gate_passed")
    if not isinstance(gate_passed, bool):
        raise HermesNativeError("HermesRunResult quality_gate_passed must be boolean")
    if claim_level == "fabrication_ready" and not gate_passed:
        raise HermesNativeError("fabrication_ready requires quality_gate_passed=true")
    if status == "planned" and (job_ids or gate_passed or claim_level != "diagnostic"):
        raise HermesNativeError("planned result must not claim Gateway jobs or product quality")
    execution_plan = result.get("execution_plan")
    if status == "planned" and not isinstance(execution_plan, dict):
        raise HermesNativeError("planned result must contain a structured execution_plan")
    if status != "planned" and execution_plan is not None:
        raise HermesNativeError("only a planned result may contain execution_plan")
    plan_patch = result.get("plan_patch")
    if status == "patch_proposed" and not isinstance(plan_patch, dict):
        raise HermesNativeError("patch_proposed result must contain plan_patch")
    if status != "patch_proposed" and plan_patch is not None:
        raise HermesNativeError("only patch_proposed result may contain plan_patch")
    if status == "patch_proposed" and (job_ids or gate_passed or claim_level != "diagnostic"):
        raise HermesNativeError("patch_proposed result must not claim ToolJobs or product quality")
    diagnostics = result.get("diagnostics", [])
    if not isinstance(diagnostics, list) or any(not isinstance(value, str) for value in diagnostics):
        raise HermesNativeError("HermesRunResult diagnostics must be an array of strings")
    result["gateway_job_ids"] = list(dict.fromkeys(job_ids))
    result["diagnostics"] = diagnostics
    result["summary"] = str(result.get("summary") or "")
    return result


def project_native_event(event: dict[str, Any], *, run_id: str, stage: str) -> dict[str, Any] | None:
    event_name = str(event.get("event") or "")
    tool = str(event.get("tool") or "")
    if event_name == "run.diagnostic":
        diagnostic = event.get("diagnostic") if isinstance(event.get("diagnostic"), dict) else {}
        kind = str(diagnostic.get("kind") or "heartbeat")
        elapsed = int(diagnostic.get("elapsed_seconds") or 0)
        no_progress = int(diagnostic.get("no_progress_seconds") or 0)
        tool_calls = int(diagnostic.get("tool_call_count") or 0)
        messages = int(diagnostic.get("message_count") or 0)
        titles = {
            "turn_started": "Hermes 协调轮次已启动",
            "heartbeat": "Hermes 运行心跳",
            "stall_detected": "Hermes 检测到无进展",
            "turn_timeout": "Hermes 协调轮次超时",
            "turn_finished": "Hermes 协调轮次结束",
        }
        summary = f"已运行 {elapsed} 秒；消息 {messages}，工具调用 {tool_calls}"
        if no_progress:
            summary += f"；连续 {no_progress} 秒无消息或工具调用增量"
        return {
            "event_type": "diagnostic",
            "agent_role": "coordinator",
            "stage": stage,
            "payload": {
                "title": titles.get(kind, "Hermes 运行诊断"),
                "summary": summary,
                "diagnostic_kind": kind,
                "elapsed_seconds": elapsed,
                "no_progress_seconds": no_progress,
                "session_id": diagnostic.get("session_id"),
                "message_count": messages,
                "tool_call_count": tool_calls,
                "api_call_count": int(diagnostic.get("api_call_count") or 0),
                "input_tokens": int(diagnostic.get("input_tokens") or 0),
                "output_tokens": int(diagnostic.get("output_tokens") or 0),
                "external_agent_run_id": str(event.get("run_id") or ""),
            },
        }
    if event_name == "tool.started":
        return {
            "event_type": "tool_submission",
            "agent_role": "coordinator",
            "stage": stage,
            "payload": {
                "title": "Hermes tool started",
                "summary": f"Hermes invoked registered tool {tool or 'unknown'}.",
                "tool": tool,
                "external_agent_run_id": str(event.get("run_id") or ""),
            },
        }
    if event_name == "tool.completed":
        return {
            "event_type": "tool_progress",
            "agent_role": "coordinator",
            "stage": stage,
            "payload": {
                "title": "Hermes tool completed",
                "summary": f"Registered tool {tool or 'unknown'} returned to Hermes.",
                "tool": tool,
                "duration_seconds": event.get("duration"),
                "is_error": bool(event.get("error")),
            },
        }
    if event_name == "reasoning.available":
        return {
            "event_type": "observation",
            "agent_role": "coordinator",
            "stage": stage,
            "payload": {
                "title": "Hermes evaluated current evidence",
                "summary": "A reasoning checkpoint was recorded by Hermes; raw hidden reasoning is not published.",
                "evidence_artifact_ids": [],
            },
        }
    if event_name == "approval.request":
        return {
            "event_type": "approval_request",
            "agent_role": "coordinator",
            "stage": stage,
            "payload": {
                "title": "Hermes tool approval required",
                "summary": str(event.get("description") or event.get("command") or "Hermes requires approval before tool execution."),
                "choices": event.get("choices") or ["once", "session", "always", "deny"],
                "external_agent_run_id": str(event.get("run_id") or ""),
            },
        }
    if event_name == "run.failed":
        return {
            "event_type": "failure",
            "agent_role": "coordinator",
            "stage": stage,
            "payload": {"title": "Hermes run failed", "summary": str(event.get("error") or "Hermes run failed")},
        }
    if event_name == "run.cancelled":
        return {
            "event_type": "cancellation",
            "agent_role": "coordinator",
            "stage": stage,
            "payload": {"title": "Hermes run cancelled", "summary": "The native Hermes run was cancelled."},
        }
    return None
