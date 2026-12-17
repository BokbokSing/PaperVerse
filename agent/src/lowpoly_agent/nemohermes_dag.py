from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .hermes_native import compile_hermes_continuation_request, compile_hermes_run_request
from .execution_plan import manufacturing_route_plan_template


DEFAULT_AGENTD_MCP_SERVER = "agentd"
DEFAULT_LOWPOLY_MCP_SERVER = "lowpoly_papercraft"
DEFAULT_LOCAL_MODEL = "qwen-local"
DEFAULT_EXTERNAL_MODEL = "stepfun"
# Local coding-agent harnesses often spend the first two turns bootstrapping the
# sandbox and analysing the bounded handoff.  Two turns can therefore terminate
# before the required JSON report is emitted even though inference is healthy.
# Four turns keeps the role bounded while leaving enough room for the schema-
# validated final response.
ROLE_MAX_TURNS = 4
REPAIR_ROLE_MAX_TURNS = 5
ROLE_REPORT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["summary", "decisions", "risks", "parameter_changes"],
    "properties": {
        "summary": {"type": "string", "minLength": 1, "maxLength": 1200},
        "decisions": {"type": "array", "maxItems": 8, "items": {"type": "string"}},
        "risks": {"type": "array", "maxItems": 8, "items": {"type": "string"}},
        "parameter_changes": {
            "type": "object",
            "maxProperties": 8,
            "additionalProperties": {
                "type": "object",
                "additionalProperties": False,
                "required": ["parameters", "reason"],
                "properties": {
                    "parameters": {"type": "object", "minProperties": 1, "maxProperties": 8},
                    "reason": {"type": "string", "minLength": 1, "maxLength": 500},
                    "evidence": {
                        "type": "array", "maxItems": 4,
                        "items": {"type": "string", "minLength": 1, "maxLength": 240},
                    },
                },
            },
        },
    },
}

REQUIRED_AGENTD_DAG_TOOLS = (
    "agentd_agent_list",
    "agentd_model_get",
    "agentd_dag_create",
    "agentd_dag_execute",
    "agentd_dag_status",
)

PLANNING_REPORT_ROLES = (
    "reconstruction_specialist",
    "fabrication_engineer",
    "quality_reviewer",
)

MULTIAGENT_ROLES = (
    {
        "id": "reconstruction_evidence",
        "agent": "claude-code",
        "model": DEFAULT_LOCAL_MODEL,
        "input_scope": "private",
        "persona": "Private reconstruction evidence analyst",
        "responsibility": (
            "Inspect the complete private Product request first. Extract only observable geometry, view coverage, "
            "ambiguities, dependency facts, and safe parameter ranges. The report is a declassified EvidenceSpec: "
            "never include user quotations, file paths, URLs, credentials, artifact bytes, hashes, or secret values."
        ),
        "depends_on": [],
    },
    {
        "id": "reconstruction_specialist",
        "agent": "opencode",
        "model": DEFAULT_EXTERNAL_MODEL,
        "input_scope": "sanitized",
        "persona": "Sanitized reconstruction architecture advisor",
        "routing": {
            "capability_class": "sanitized_planning",
            "fallback_agent": "claude-code",
            "fallback_on": ["execution_error", "schema_error", "timeout"],
        },
        "responsibility": (
            "Use only the sanitized reconstruction_evidence handoff and public capability vocabulary. Resolve the "
            "hard reconstruction ambiguities, dependency chain, failure boundaries, and evidence-backed safe "
            "parameters. Never request or infer private source material."
        ),
        "depends_on": ["reconstruction_evidence"],
    },
    {
        "id": "fabrication_engineer",
        "agent": "codex",
        "model": DEFAULT_LOCAL_MODEL,
        "input_scope": "private",
        "persona": "Papercraft fabrication constraints engineer",
        "responsibility": (
            "In parallel with reconstruction, use the private Product request and declassified EvidenceSpec to "
            "propose material, connector, cut-layout, unfolding, assembly, packaging, and safe-parameter constraints. "
            "Do not assume a final mesh or change server-owned topology; express geometry-dependent choices as bounded "
            "constraints for the trusted compiler."
        ),
        "depends_on": ["reconstruction_evidence"],
    },
    {
        "id": "quality_private_reviewer",
        "agent": "claude-code",
        "model": DEFAULT_LOCAL_MODEL,
        "input_scope": "private",
        "persona": "Private risk and acceptance-criteria analyst",
        "responsibility": (
            "In parallel with reconstruction and fabrication planning, inspect the complete private request and "
            "declassified EvidenceSpec. Independently derive failure modes, contradiction checks, acceptance criteria, "
            "quality-gate requirements, and one-attempt safeguards. Produce a declassified risk report without "
            "quotations, paths, URLs, credentials, artifact bytes, hashes, or secret values."
        ),
        "depends_on": ["reconstruction_evidence"],
    },
    {
        "id": "quality_reviewer",
        "agent": "opencode",
        "model": DEFAULT_EXTERNAL_MODEL,
        "input_scope": "sanitized",
        "persona": "Independent sanitized adversarial reviewer",
        "routing": {
            "capability_class": "sanitized_adversarial_review",
            "fallback_agent": "claude-code",
            "fallback_on": ["execution_error", "schema_error", "timeout"],
        },
        "responsibility": (
            "Join the sanitized reconstruction, fabrication-constraint, and private-risk handoffs. Adversarially check cross-report "
            "contradictions, dependency omissions, unsafe parameters, quality-gate bypasses, and correlated review "
            "risk. Record an explicit APPROVE or REJECT decision without requesting private evidence."
        ),
        "depends_on": ["reconstruction_specialist", "fabrication_engineer", "quality_private_reviewer"],
    },
)


def compile_nemohermes_run_prompt(
    command: dict[str, Any],
    *,
    model: str = DEFAULT_LOCAL_MODEL,
    agentd_mcp_server: str = DEFAULT_AGENTD_MCP_SERVER,
    lowpoly_mcp_server: str = DEFAULT_LOWPOLY_MCP_SERVER,
) -> str:
    native = compile_hermes_run_request(command)
    return _compile_prompt(
        command,
        native,
        model=model,
        agentd_mcp_server=agentd_mcp_server,
        lowpoly_mcp_server=lowpoly_mcp_server,
        continuation=False,
    )


def compile_nemohermes_continuation_prompt(
    command: dict[str, Any],
    *,
    model: str = DEFAULT_LOCAL_MODEL,
    agentd_mcp_server: str = DEFAULT_AGENTD_MCP_SERVER,
    lowpoly_mcp_server: str = DEFAULT_LOWPOLY_MCP_SERVER,
) -> str:
    is_repair = str((command.get("decision") or {}).get("action") or "") == "agentic_repair"
    native_command = command
    if is_repair:
        continuation = dict(command.get("continuation_context") or {})
        continuation["evidence_snapshot"] = _bounded_repair_evidence(
            continuation.get("evidence_snapshot") or {}
        )
        native_command = {**command, "continuation_context": continuation}
    native = compile_hermes_continuation_request(native_command)
    if is_repair:
        return _compile_agentic_repair_prompt(
            command,
            native,
            model=model,
            agentd_mcp_server=agentd_mcp_server,
        )
    return _compile_continuation_prompt(
        native,
        model=model,
        agentd_mcp_server=agentd_mcp_server,
        lowpoly_mcp_server=lowpoly_mcp_server,
    )


def _compile_agentic_repair_prompt(
    command: dict[str, Any], native: dict[str, Any], *, model: str, agentd_mcp_server: str,
) -> str:
    if model != DEFAULT_LOCAL_MODEL:
        raise ValueError(f"NemoHermes DAG model must be {DEFAULT_LOCAL_MODEL!r}")
    run_id = str(command.get("run_id") or "")
    continuation = command.get("continuation_context") or {}
    base_plan = continuation.get("base_execution_plan")
    base_sha = str(continuation.get("base_plan_sha256") or "")
    repair_round = int(continuation.get("repair_round") or 1)
    evidence_json = json.dumps(
        _bounded_repair_evidence(continuation.get("evidence_snapshot") or {}),
        ensure_ascii=False,
        sort_keys=True,
    )
    if not isinstance(base_plan, dict) or not base_sha:
        raise ValueError("agentic repair requires the immutable base plan and hash")
    dag_id = _safe_dag_id(f"lowpoly-{run_id}-repair-{repair_round}")
    tasks = [
        {
            "id": "evidence_diagnostician", "agent": "opencode", "model": DEFAULT_LOCAL_MODEL,
            "persona": "Artifact and failure diagnostician", "depends_on": [], "max_turns": REPAIR_ROLE_MAX_TURNS, "max_retries": 0,
            "metadata": {"privacy_scope": "private", "external_payload": False},
            "description": (
                "Inspect only the supplied reconciled ToolJob/ArtifactRef evidence and failure diagnostics. "
                "Identify the earliest causal node and safe parameter-level remediation. Return concise JSON "
                "of at most 800 characters with keys summary, observations, retry_nodes, parameter_changes. "
                "Also produce a declassified diagnosis without paths, URLs, credentials, hashes, artifact bytes, "
                "or verbatim logs for the downstream advisor. Do not call domain tools. "
                f"EVIDENCE={evidence_json}"
            ),
        },
        {
            "id": "repair_advisor", "agent": "opencode", "model": DEFAULT_EXTERNAL_MODEL,
            "persona": "Sanitized failure-recovery advisor", "depends_on": ["evidence_diagnostician"],
            "max_turns": REPAIR_ROLE_MAX_TURNS, "max_retries": 0,
            "metadata": {
                "privacy_scope": "sanitized",
                "external_payload": True,
                "capability_class": "sanitized_failure_recovery_planning",
                "fallback_agent": "claude-code",
                "fallback_on": ["execution_error", "schema_error", "timeout"],
            },
            "description": (
                "Use only the sanitized diagnostician handoff. Challenge the causal diagnosis and recommend safe "
                "parameter-level remediation without requesting raw evidence. Return JSON with keys summary, "
                "decisions, risks, parameter_changes. Do not call domain tools."
            ),
            "output_schema": json.dumps(ROLE_REPORT_SCHEMA, separators=(",", ":")),
        },
        {
            "id": "repair_planner", "agent": "codex", "model": DEFAULT_LOCAL_MODEL,
            "persona": "Bounded execution-plan repair implementer",
            "depends_on": ["evidence_diagnostician", "repair_advisor"],
            "max_turns": REPAIR_ROLE_MAX_TURNS, "max_retries": 0,
            "metadata": {"privacy_scope": "private", "external_payload": False},
            "description": (
                "Consume both the private diagnosis and sanitized advisor handoffs and propose only safe full parameter "
                "replacement(s) for existing non-capture nodes and/or explicit retries. Capture may only appear in "
                "retry_nodes when the authoritative failed DAG node is capture; never change capture parameters. "
                "Do not change tools, versions, "
                "dependencies, inputs, deliverables, or quality policy. Return concise JSON with keys reason, "
                "observations, operations, retry_nodes, at most 1000 characters. Do not call domain tools. "
                f"EVIDENCE={evidence_json}"
            ),
        },
    ]
    arguments = {"dag_id": dag_id, "tasks": tasks}
    patch_template = {
        "schema_version": "1.0",
        "patch_id": f"{run_id}:plan-patch:{repair_round}",
        "run_id": run_id,
        "base_plan_sha256": base_sha,
        "reason": "REPLACE_WITH_EVIDENCE_BACKED_REASON",
        "observations": ["REPLACE_WITH_RECONCILED_OBSERVATION"],
        "operations": [],
        "retry_nodes": [],
    }
    return f"""NEMOHERMES_AGENTIC_REPAIR
You are NemoHermes performing bounded repair round {repair_round} for an existing Product run.

INVARIANTS
- The coordinator, diagnostician, and repair implementer use local {model}. Only repair_advisor may use
  {DEFAULT_EXTERNAL_MODEL}, and it receives only the declassified diagnostician handoff.
- Create and execute exactly the ordered three-role DAG below through {agentd_mcp_server}.
- Observe only reconciled ToolJobs, ArtifactRefs, quality reports, and diagnostics in PRODUCT_REQUEST.
- Do not call any domain tool. You may only propose a PlanPatch; Product BFF compiles it and agentd executes it.
- Preserve the base plan topology. Operations may only be replace_parameters for existing non-capture nodes.
- Use at most 8 operations and 4 retry nodes. Retry capture only when the authoritative failed DAG node is capture;
  never replace capture parameters. Do not exceed the stated repair budget.
- Return exactly one HermesRunResult JSON object with status=patch_proposed, gateway_job_ids=[],
  quality_gate_passed=false, claim_level=diagnostic, and plan_patch matching PLAN_PATCH_TEMPLATE.

MANDATORY LOCAL MCP CALLS
- The trusted runner staged the exact three-role create payload at `/tmp/lowpoly_dag_create.json`.
- Invoke MCP only with `/opt/hermes/.venv/bin/python /sandbox/nemohermes_mcp_stdio_proxy.py`; do not call
  terminal tools by any other route and do not inspect, edit, copy, or recreate the staged payload.
- Call `agentd --call agentd_dag_create --arguments-file /tmp/lowpoly_dag_create.json` exactly once.
- Call `agentd --call agentd_dag_execute --arguments-json '{{"dag_id":"{dag_id}"}}'` exactly once.
- Poll `agentd --call agentd_dag_status --arguments-json '{{"dag_id":"{dag_id}"}}'` until
  `is_running=false`; all required nodes must be `completed` before proposing the PlanPatch.
- Once `is_running=false`, never poll the repair DAG again. If any node failed or was skipped, return
  a failed HermesRunResult immediately and name the terminal nodes in diagnostics.
- If create, execute, status, a role, its assigned model, or the privacy boundary fails, return a failed
  HermesRunResult. Never continue by free-form reasoning and never reroute private evidence externally.

DAG_CREATE_ARGUMENTS
{json.dumps(arguments, ensure_ascii=False, sort_keys=True, separators=(',', ':'))}

PRODUCT_REQUEST
{native['input']}

BASE_EXECUTION_PLAN
{json.dumps(base_plan, ensure_ascii=False, sort_keys=True, separators=(',', ':'))}

PLAN_PATCH_TEMPLATE
{json.dumps(patch_template, ensure_ascii=False, sort_keys=True, separators=(',', ':'))}
"""


def _bounded_repair_evidence(evidence: dict[str, Any]) -> dict[str, Any]:
    """Keep repair prompts small while retaining immutable provenance evidence."""
    artifacts: list[dict[str, Any]] = []
    preferred = {
        "quality_report.json",
        "quality_optimization_plan.json",
        "product_package_manifest.json",
        "hunyuan_official_paint_quality_gate.json",
        "assembly_plan.json",
        "cut_plan.json",
        "primitive_graph.json",
        "part_segments.json",
    }
    candidates = [item for item in evidence.get("artifacts") or [] if isinstance(item, dict)]
    candidates.sort(key=lambda item: (Path(str(item.get("name") or "")).name not in preferred, str(item.get("name") or "")))
    for item in candidates[:16]:
        producer = item.get("producer") if isinstance(item.get("producer"), dict) else {}
        compact = {
            key: item[key]
            for key in ("artifact_id", "name", "kind", "media_type", "sha256", "size_bytes", "stage")
            if item.get(key) not in (None, "")
        }
        if producer:
            compact["producer"] = {
                key: producer[key]
                for key in ("tool", "tool_version", "job_id", "profile")
                if producer.get(key) not in (None, "")
            }
        artifacts.append(compact)
    return {
        "current_stage": str(evidence.get("current_stage") or ""),
        "repair_trigger": str(evidence.get("repair_trigger") or ""),
        "diagnostics": list(evidence.get("diagnostics") or [])[:8],
        "gateway_job_ids": list(evidence.get("gateway_job_ids") or [])[-16:],
        "quality_gates": list(evidence.get("quality_gates") or [])[-8:],
        "artifacts": artifacts,
    }


def _compile_continuation_prompt(
    native: dict[str, Any],
    *,
    model: str,
    agentd_mcp_server: str,
    lowpoly_mcp_server: str,
) -> str:
    if model != DEFAULT_LOCAL_MODEL:
        raise ValueError(f"NemoHermes DAG model must be {DEFAULT_LOCAL_MODEL!r}")
    return f"""NEMOHERMES_CONTINUATION
You are NemoHermes continuing an existing low-poly papercraft Product run after an explicit user decision.

CONTINUATION INVARIANTS
- Your inference route remains the local {model} backend. Never use an API-hosted language model or cloud fallback.
- The hybrid multi-agent planning DAG was already completed for this Product run. Do not call any {agentd_mcp_server} MCP tool, do not create or execute another DAG, and do not repeat specialist analysis.
- Use only the existing reconciled Gateway ToolJob IDs and exact ArtifactRef.uri values in PRODUCT_REQUEST, plus newly submitted ToolJobs through {lowpoly_mcp_server}.
- Call domain control tools only through `/opt/hermes/.venv/bin/python /sandbox/nemohermes_mcp_stdio_proxy.py {lowpoly_mcp_server} --call TOOL --arguments-json JSON`.
- The only permitted domain control tool names are papercraft_list_tools, papercraft_preflight, papercraft_submit_job, papercraft_get_job, papercraft_cancel_job, and papercraft_inspect_artifact. Never guess another MCP tool name.
- Do not inspect prompt transport files or proxy source. All authoritative continuation context is inline below.
- Reuse every succeeded stage. Submit each remaining downstream stage at most once and poll its wrapper job_id until terminal.
- Return exactly one HermesRunResult JSON object and no prose.

PRODUCT_REQUEST
{native['input']}

PRODUCT_INSTRUCTIONS
{native['instructions']}
"""


def _compile_prompt(
    command: dict[str, Any],
    native: dict[str, Any],
    *,
    model: str,
    agentd_mcp_server: str,
    lowpoly_mcp_server: str,
    continuation: bool,
) -> str:
    if model != DEFAULT_LOCAL_MODEL:
        raise ValueError(f"NemoHermes DAG model must be {DEFAULT_LOCAL_MODEL!r}")
    run_id = str(command.get("run_id") or command.get("project_id") or "lowpoly")
    suffix = "continuation" if continuation else "run"
    dag_id = _safe_dag_id(f"lowpoly-{run_id}-{suffix}")
    context = {
        "product_run_id": run_id,
        "dag_id": dag_id,
        "agentd_mcp_server": agentd_mcp_server,
        "lowpoly_mcp_server": lowpoly_mcp_server,
        "coordinator_model": model,
        "required_models": [DEFAULT_LOCAL_MODEL, DEFAULT_EXTERNAL_MODEL],
        "privacy_routing": {
            "private": DEFAULT_LOCAL_MODEL,
            "sanitized_advisor": DEFAULT_EXTERNAL_MODEL,
            "external_payload_forbidden": [
                "raw user text", "source paths", "URLs", "credentials", "artifact bytes", "hashes",
            ],
        },
        "roles": [
            {
                **role,
                "max_turns": ROLE_MAX_TURNS,
                "max_retries": 1,
                "output_schema": json.dumps(ROLE_REPORT_SCHEMA, separators=(",", ":")),
            }
            for role in MULTIAGENT_ROLES
        ],
    }
    native_input = str(native["input"])
    _, separator, native_json = native_input.partition("\n")
    if not separator:
        raise ValueError("Hermes native input is missing its JSON context")
    product_request = json.loads(native_json)
    plan_mode = str(product_request.get("sources") and "images" or "text") if not command.get("mode") else str(command["mode"])
    manufacturing_route = str(command.get("manufacturing_route") or product_request.get("manufacturing_route") or "template")
    include_cross_view_cartoon = bool(
        command.get("include_cross_view_cartoon")
        or product_request.get("include_cross_view_cartoon")
    )
    plan_template = manufacturing_route_plan_template(
        run_id=run_id,
        mode=plan_mode,
        permitted_tool_specs=list(command.get("permitted_tool_specs") or []),
        manufacturing_route=manufacturing_route,
        include_cross_view_cartoon=include_cross_view_cartoon,
    )
    dag_create_arguments = {
        "dag_id": dag_id,
        "tasks": [
            {
                "id": role["id"],
                "agent": role["agent"],
                "model": role["model"],
                "persona": role["persona"],
                "description": (
                    f"{role['responsibility']} "
                    + (
                        "PRIVATE_PRODUCT_REQUEST: "
                        f"{json.dumps(product_request, ensure_ascii=False, sort_keys=True, separators=(',', ':'))}. "
                        if role["input_scope"] == "private"
                        else "SANITIZED_INPUT_ONLY: consume UPSTREAM_HANDOFFS; no Product request fields are exposed. "
                    )
                    + (
                    f"The user selected manufacturing_route={manufacturing_route}; audit exactly that route. "
                    "The server-approved execution uses media.prepare_text_views for a text-mode project even when "
                    "sources is empty; that is valid prompt-to-multiview capture. Never propose papercraft.pipeline, "
                    "undeclared files or direct provider paths. Return only one JSON object of at most 1200 characters with exactly "
                    "these keys: summary (string), decisions (array of short strings), risks (array of short strings), "
                    "parameter_changes (object; use {} when empty). Each change must be keyed by an existing node id and equal "
                    "{parameters:{safe_name:value},reason:string,evidence:[short strings]}; partial parameter maps are allowed. "
                    "Safe parameters are shape.steps/octree_resolution/seed; segment.seed; abstract_plan.complexity_budget; "
                    "abstract_build VSA controls (never backend or fallback_backend); connector.joint_type_policy/assembly_clearance_mm; "
                    "cutplan.glue_tab_width_mm/tab_side; unfold and quality paper/tab_width_mm; "
                    "manual.instruction_granularity; texture.conditioning_view; package.deliverable_profile. "
                    "Never propose route, topology, dependency, input, provider, path, credential, timeout, or device changes. "
                    "Treat the injected UPSTREAM_HANDOFFS section as authoritative "
                    "input whenever this role has dependencies. Do not inspect or write files and do not invoke tools."
                    )
                ),
                "depends_on": role["depends_on"],
                "metadata": {
                    "privacy_scope": role["input_scope"],
                    "external_payload": role["input_scope"] == "sanitized",
                    **dict(role.get("routing") or {}),
                },
                "max_turns": ROLE_MAX_TURNS,
                "max_retries": 1,
                "output_schema": json.dumps(ROLE_REPORT_SCHEMA, separators=(",", ":")),
            }
            for role in MULTIAGENT_ROLES
        ],
    }
    mode = "user-decision continuation" if continuation else "new product run"
    if continuation:
        step_six = (
            f"Synthesize the three role reports yourself. Then use the same local proxy with "
            f"SERVER={lowpoly_mcp_server} for real domain jobs, following PRODUCT_INSTRUCTIONS exactly."
        )
        execution_handoff = f"PRODUCT_INSTRUCTIONS\n{native['instructions']}"
    else:
        step_six = (
            f"The user selected manufacturing_route={manufacturing_route}. Use EXECUTION_PLAN_TEMPLATE exactly; "
            "route selection is not yours to infer or change. Synthesize the three role reports into its "
            "planning_reports, replacing every "
            "REPLACE_WITH_ROLE_REPORT value with the corresponding concise JSON role output. Preserve the exact "
            "mandatory nodes, tools, versions, dependencies, symbolic input bindings, quality gates, deliverables, "
            "and failure policy. The server has already compiled the user's include_cross_view_cartoon selection "
            "into the template; never add or remove that lane based on free-form prompt interpretation. "
            "You may change only the declared safe parameter values when a role report provides "
            "a concrete reason. Do not call any domain tool. The Product BFF owns the persistent ToolJob DAG. Return "
            "one HermesRunResult with status=planned, gateway_job_ids=[], quality_gate_passed=false, "
            "claim_level=diagnostic, execution_plan=<the completed ExecutionPlan object>, and concise diagnostics. "
            "Return that JSON directly as the assistant response. Do not call terminal, do not write a file, and do "
            "not run a command to format or emit the final JSON."
        )
        execution_handoff = (
            "SERVER_EXECUTION_HANDOFF\n"
            "Do not execute Shape, segmentation, texture, AbstractMesh, connector, cut/unfold, manual, quality, "
            "or packaging tools. The Product BFF deterministically schedules those ToolJobs after this planning result."
        )
    return f"""You are NemoHermes, the only coordinator for this low-poly papercraft {mode}.

PRIVACY-FIRST HYBRID INFERENCE CONTRACT
- Your coordinator inference route always remains the local {model} backend.
- Private worker nodes use {DEFAULT_LOCAL_MODEL}. Only nodes explicitly marked privacy_scope=sanitized may use
  {DEFAULT_EXTERNAL_MODEL} (Step 3.7 Flash); they receive no raw Product request, source path, URL, credential,
  artifact bytes, hash, or unredacted log.
- Never route a private node to an API-hosted model and never use an external fallback for a local failure.
- Never invoke a worker directly. All specialist work must be created and executed through the host-local {agentd_mcp_server} MCP DAG tools.
- Call host-local MCP tools only through `/opt/hermes/.venv/bin/python /sandbox/nemohermes_mcp_stdio_proxy.py`. Replace SERVER with the literal `agentd` or `{lowpoly_mcp_server}`; never pass the word `SERVER`.
- For small calls use `agentd --call TOOL --arguments-json JSON`. The trusted runner has already staged the exact agentd_dag_create payload at `/tmp/lowpoly_dag_create.json`; call `agentd --call agentd_dag_create --arguments-file /tmp/lowpoly_dag_create.json` exactly once. Do not create, edit, inspect, format, copy, or delete that file. Do not use shell redirection, pipes, cat, command substitution, or formatting/inspection commands.
- The proxy contains a fixed allowlist for {agentd_mcp_server} and {lowpoly_mcp_server}; do not edit it, supply a URL, or make any hosted API request.

MANDATORY MULTIAGENT DAG
1. Call agentd_agent_list through the local proxy and verify hermes, claude-code, codex, and opencode are registered.
2. Call agentd_model_get for both agent_name={DEFAULT_LOCAL_MODEL} and agent_name={DEFAULT_EXTERNAL_MODEL}. Verify
   both are sandboxed, the local profile resolves to host-local vLLM, and the external profile is reserved for
   sanitized nodes.
3. Call agentd_dag_create through the local proxy exactly once using DAG_SPEC.dag_id and every DAG_SPEC role as an
   fork-join team. Copy each role's id, agent, model, persona, responsibility, depends_on, metadata, max_turns,
   max_retries, and output_schema. Private descriptions contain PRODUCT_REQUEST; sanitized descriptions must not.
4. Call agentd_dag_execute through the local proxy exactly once.
5. Poll agentd_dag_status through the local proxy until is_running=false. Read every node's status and output. Do not continue to domain execution unless every node completed with schema-valid output.
   Once is_running=false, never poll the DAG again. If any node is failed, skipped, or not completed, immediately return one failed HermesRunResult naming those nodes in diagnostics.
6. {step_six}
7. If the DAG, required model, required agent, MCP server, privacy boundary, or domain execution plane is unavailable,
   return a failed HermesRunResult with a diagnostic. Never weaken privacy scope or bypass the server-owned plan.

DAG_SPEC
{json.dumps(context, ensure_ascii=False, sort_keys=True)}

DAG_CREATE_ARGUMENTS
{json.dumps(dag_create_arguments, ensure_ascii=False, sort_keys=True, separators=(',', ':'))}

PRODUCT_REQUEST
{native['input']}

EXECUTION_PLAN_TEMPLATE
{json.dumps(plan_template, ensure_ascii=False, sort_keys=True)}

HOUSE_V22_EXECUTION_PLAN_TEMPLATE
{json.dumps(plan_template if manufacturing_route == "house_v22" else {}, ensure_ascii=False, sort_keys=True)}

OPTIONAL_CROSSVIEW_CARTOON_LANE
When eligible, insert after shape exactly one node: crossview_cartoon uses image.cross_view_cartoon_five,
depends_on=[shape], inputs.input_glb=shape.shape_mesh, and parameters={{}}. Add crossview_cartoon to package.depends_on
and package.inputs.artifacts.upstream_artifacts.node_ids. Add
{{"node_id":"crossview_cartoon","output":"contact_sheet","required":true}} to deliverables. This lane ends at five
machine-gated PNG views and always requires human identity/anatomy review; it does not replace Shape, P3-SAM,
AbstractMesh, texture, manufacturing, quality, or package nodes. Never insert it for an ordinary papercraft request.

{execution_handoff}
"""


def _safe_dag_id(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_-]+", "-", value).strip("-")
    return normalized[:120] or "lowpoly-run"
