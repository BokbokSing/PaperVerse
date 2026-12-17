#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import secrets
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


FORBIDDEN_EVIDENCE = (
    '"fixture"',
    '"mock"',
    "synthetic_placeholder",
    "sample_artifact",
    "fallback_mesh",
    "copied_processed_obj",
)
MODEL_TOOLS = {"shape.hunyuan3d_2mv", "segment.p3sam", "texture.hunyuan3d_paint"}


class AcceptanceError(RuntimeError):
    pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run fixture-forbidden acceptance through local NemoHermes, agentd DAG, Qwen, and independent Providers.")
    parser.add_argument("--bff-url", default="http://127.0.0.1:8810")
    parser.add_argument("--agentd-url", "--gateway-url", dest="agentd_url", default="http://127.0.0.1:9119")
    parser.add_argument("--domain-url", "--orchestrator-url", dest="domain_url", default="http://127.0.0.1:8791")
    parser.add_argument("--provider", action="append", default=[], help="provider_id=http://host:port; defaults to the three local Provider ports")
    parser.add_argument("--input", action="append", type=Path, default=[])
    parser.add_argument("--mode", choices=["text", "images", "video"], default="images")
    parser.add_argument("--prompt", default="保持主体关键特征，生成可打印、可剪裁、可拼装的低多边形纸模。")
    parser.add_argument("--profile", choices=["mac_local", "dgx_cuda"], default="mac_local")
    parser.add_argument("--timeout-seconds", type=float, default=8 * 60 * 60)
    parser.add_argument("--poll-seconds", type=float, default=3.0)
    parser.add_argument("--auto-approve", action="store_true")
    parser.add_argument(
        "--resume-run-id",
        help="resume and verify an existing product run without creating a new project or run",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    _validate_input_mode(args.mode, args.input)

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "kind": "real_product_acceptance",
        "status": "started",
        "started_at": _now(),
        "fixture_allowed": False,
        "endpoints": {
            "bff": args.bff_url.rstrip("/"),
            "agentd": args.agentd_url.rstrip("/"),
            "domain": args.domain_url.rstrip("/"),
            "nemohermes": "local-cli",
        },
        "inputs": [],
        "services": {},
        "jobs": [],
        "artifacts": [],
        "checks": {},
    }
    try:
        inputs = _input_evidence(args.input)
        report["inputs"] = inputs
        providers = _provider_endpoints(args.provider)
        report["endpoints"]["providers"] = providers
        _probe_services(args, providers, report)
        if args.resume_run_id:
            run = _json_request(
                "GET", f"{args.bff_url.rstrip('/')}/api/v2/runs/{args.resume_run_id}"
            )
            project = _json_request(
                "GET",
                f"{args.bff_url.rstrip('/')}/api/v2/projects/{run['project_id']}",
            )
        else:
            project = _create_project(args, inputs)
            run = _json_request(
                "POST",
                f"{args.bff_url.rstrip('/')}/api/v2/projects/{project['project_id']}/runs",
                {"execution_profile": args.profile},
            )
        report["project"] = project
        _verify_source_evidence(project, inputs)
        report["run"] = run
        run = _wait_for_run(args, run, report)
        report["run"] = run
        if run.get("status") != "completed":
            raise AcceptanceError(f"real product run did not complete: {run.get('status')}")
        if not run.get("external_agent_run_id"):
            raise AcceptanceError("completed run is missing the NemoHermes DAG run ID")
        _collect_runtime_evidence(args, run, report)
        _verify_product_outputs(run, report)
        report["status"] = "passed"
        report["finished_at"] = _now()
        _write_report(args.output, report)
        print(json.dumps({"status": "passed", "report": str(args.output.resolve()), "run_id": run["run_id"]}, ensure_ascii=False))
        return 0
    except Exception as exc:
        report["status"] = "failed"
        report["finished_at"] = _now()
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        _write_report(args.output, report)
        print(json.dumps({"status": "failed", "report": str(args.output.resolve()), "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


def _validate_input_mode(mode: str, inputs: list[Path]) -> None:
    if mode == "text" and inputs:
        raise AcceptanceError("text acceptance is prompt-only and does not accept --input")
    if mode == "images" and not inputs:
        raise AcceptanceError("images acceptance requires at least one --input")
    if mode == "video" and len(inputs) != 1:
        raise AcceptanceError("video acceptance requires exactly one --input")


def _probe_services(args: argparse.Namespace, providers: dict[str, str], report: dict[str, Any]) -> None:
    agentd_token = os.environ.get("AGENTD_DOMAIN_TOKEN", os.environ.get("LOWPOLY_GATEWAY_TOKEN", ""))
    domain_token = os.environ.get("LOWPOLY_WORKER_TOKEN", "")
    services = {
        "bff_health": _json_request("GET", f"{args.bff_url.rstrip('/')}/healthz"),
        "bff_capabilities": _json_request("GET", f"{args.bff_url.rstrip('/')}/api/v2/capabilities"),
        "nemohermes_attestation": _json_request("POST", f"{args.bff_url.rstrip('/')}/api/v2/system/agent-attestation", {}),
        "agentd_health": _json_request("GET", f"{args.agentd_url.rstrip('/')}/healthz", token=agentd_token),
        "agentd_capabilities": _json_request("GET", f"{args.agentd_url.rstrip('/')}/v1/capabilities", token=agentd_token),
        "domain_health": _json_request("GET", f"{args.domain_url.rstrip('/')}/healthz", token=domain_token),
        "domain_capabilities": _json_request("GET", f"{args.domain_url.rstrip('/')}/v1/capabilities", token=domain_token),
    }
    for provider_id, url in providers.items():
        token = os.environ.get(_provider_token_env(provider_id), "")
        services[f"provider_{provider_id}_health"] = _json_request("GET", f"{url}/healthz", token=token)
        services[f"provider_{provider_id}_capabilities"] = _json_request("GET", f"{url}/v1/capabilities", token=token)
    for label, payload in services.items():
        _assert_real(label, payload)
    bff_agent = services["bff_health"].get("agent") or {}
    if bff_agent.get("status") != "available" or not str(bff_agent.get("agent_id") or "").startswith("nemohermes:"):
        raise AcceptanceError("NemoHermes DAG health identity is unavailable or invalid")
    attested = services["nemohermes_attestation"]
    if attested.get("status") != "available":
        raise AcceptanceError(f"NemoHermes MCP attestation failed: {attested.get('agent', {}).get('diagnostics')}")
    attested_agent = attested.get("agent") or {}
    if attested_agent.get("worker_model") != "qwen-local":
        raise AcceptanceError("NemoHermes DAG workers are not fixed to qwen-local")
    if set((attested_agent.get("runtime_attestations") or {})) != {"agentd", "lowpoly_papercraft"}:
        raise AcceptanceError("NemoHermes did not attest both required local MCP servers")
    if services["domain_health"].get("role") != "orchestrator":
        raise AcceptanceError("domain execution-provider role is invalid")
    gateway = services["agentd_capabilities"]
    nemohermes = services["bff_capabilities"].get("agent") or {}
    gateway_tools = {str(item.get("name")): item for item in gateway.get("tools", [])}
    failures = []
    optional_tools = {"media.prepare_text_views"} if args.input else set()
    for name, tool in gateway_tools.items():
        if name in optional_tools:
            continue
        if not tool.get("available"):
            failures.append(f"Gateway tool unavailable: {name}: {tool.get('diagnostics')}")
    if nemohermes.get("registration_mode") != "agentd_dynamic":
        failures.append("NemoHermes is not using agentd_dynamic domain capability closure")
    if not gateway_tools:
        failures.append("Gateway exposes no tools")
    for provider_id in providers:
        health = services[f"provider_{provider_id}_health"]
        capabilities = services[f"provider_{provider_id}_capabilities"]
        if health.get("role") != "provider" or health.get("provider_id") != provider_id:
            failures.append(f"Provider identity mismatch: {provider_id}")
        if not capabilities.get("tools") or not all(item.get("available") for item in capabilities["tools"]):
            failures.append(f"Provider unavailable: {provider_id}")
    report["services"] = services
    report["checks"]["pre_selection_capability_closure"] = {"status": "passed" if not failures else "failed", "failures": failures}
    if failures:
        raise AcceptanceError("; ".join(failures))


def _create_project(args: argparse.Namespace, inputs: list[dict[str, Any]]) -> dict[str, Any]:
    boundary = f"----lowpoly-real-{secrets.token_hex(12)}"
    body = bytearray()
    for name, value in (("mode", args.mode), ("prompt", args.prompt)):
        body.extend(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode("utf-8"))
    for evidence in inputs:
        path = Path(evidence["path"])
        media_type = evidence["media_type"]
        body.extend(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"files\"; filename=\"{path.name}\"\r\nContent-Type: {media_type}\r\n\r\n".encode("utf-8")
        )
        body.extend(path.read_bytes())
        body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode("utf-8"))
    return _json_request(
        "POST",
        f"{args.bff_url.rstrip('/')}/api/v2/projects",
        raw=bytes(body),
        content_type=f"multipart/form-data; boundary={boundary}",
    )


def _wait_for_run(args: argparse.Namespace, run: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    deadline = time.monotonic() + args.timeout_seconds
    decided: set[tuple[str, str]] = set()
    while time.monotonic() < deadline:
        run = _json_request("GET", f"{args.bff_url.rstrip('/')}/api/v2/runs/{run['run_id']}")
        report["run"] = run
        status = str(run.get("status") or "")
        if status in {"completed", "failed", "cancelled"}:
            return run
        if status == "awaiting_agent" and run.get("capability_blockers"):
            raise AcceptanceError(f"run blocked before NemoHermes DAG selection: {run['capability_blockers']}")
        if _is_approval_status(status) and args.auto_approve:
            stage = str(run.get("current_stage") or "")
            payload = _automatic_decision(run)
            key = (str(payload.get("review_id") or ""), str(payload["action"]))
            if key not in decided:
                _json_request(
                    "POST",
                    f"{args.bff_url.rstrip('/')}/api/v2/runs/{run['run_id']}/decisions",
                    payload,
                )
                decided.add(key)
        time.sleep(max(0.2, args.poll_seconds))
    raise AcceptanceError(f"real product run exceeded timeout of {args.timeout_seconds} seconds")


def _is_approval_status(status: str) -> bool:
    return status in {"awaiting_approval", "awaiting_human_review"}


def _automatic_decision(run: dict[str, Any]) -> dict[str, str]:
    stage = str(run.get("current_stage") or "")
    status = str(run.get("status") or "")
    if status != "awaiting_human_review":
        return {
            "action": "approve",
            "stage": stage,
            "note": "Automated real-product acceptance after persisted server-side gate evidence",
        }
    active = next(
        (
            review
            for review in reversed(run.get("review_tasks") or [])
            if str(review.get("status") or "") in {"open", "active", "pending"}
        ),
        None,
    )
    if not active or not active.get("review_id"):
        raise AcceptanceError("awaiting_human_review has no active review task")
    allowed = {str(action) for action in active.get("allowed_actions") or []}
    if "rerun" in allowed:
        action = "rerun"
        note = (
            "Automated acceptance remediation: reuse all succeeded persisted ToolJobs and exact "
            "ArtifactRefs, then continue only the remaining downstream stages."
        )
    elif "continue_diagnostic" in allowed:
        action = "continue_diagnostic"
        note = "Automated acceptance requests the documented diagnostic continuation."
    elif "approve" in allowed:
        action = "approve"
        note = "Automated real-product acceptance after persisted server-side gate evidence."
    else:
        raise AcceptanceError(f"active review has no safe automated action: {sorted(allowed)}")
    return {
        "action": action,
        "stage": stage,
        "review_id": str(active["review_id"]),
        "note": note,
    }


def _collect_runtime_evidence(args: argparse.Namespace, run: dict[str, Any], report: dict[str, Any]) -> None:
    gateway_token = os.environ.get("AGENTD_DOMAIN_TOKEN", os.environ.get("LOWPOLY_GATEWAY_TOKEN", ""))
    events = _json_request("GET", f"{args.bff_url.rstrip('/')}/api/v2/runs/{run['run_id']}/events").get("events", [])
    manifest = _json_request("GET", f"{args.bff_url.rstrip('/')}/api/v2/runs/{run['run_id']}/viewer-manifest")
    _assert_real("Agent events", events)
    _assert_real("viewer manifest", manifest)
    report["events"] = events
    report["viewer_manifest"] = manifest
    jobs = []
    artifacts = []
    for job_id in run.get("gateway_jobs") or []:
        job = _json_request("GET", f"{args.agentd_url.rstrip('/')}/v1/jobs/{job_id}", token=gateway_token)
        _assert_real(f"Gateway job {job_id}", job)
        jobs.append(job)
    historical_attempts = _validate_job_attempts(run, jobs)
    report["historical_job_attempts"] = historical_attempts
    for job in jobs:
        job_id = str(job.get("job_id") or "")
        if job.get("status") != "succeeded":
            continue
        if job.get("tool") in MODEL_TOOLS and not job.get("provenance", {}).get("provider_id"):
            raise AcceptanceError(f"model job is missing independent Provider provenance: {job_id}")
        for artifact in job.get("artifacts") or []:
            artifact_id = str(artifact.get("artifact_id") or "")
            if not artifact_id:
                raise AcceptanceError(f"job {job_id} contains artifact without artifact_id")
            content, _ = _bytes_request(
                "GET",
                f"{args.agentd_url.rstrip('/')}/v1/artifacts/{artifact_id}/content",
                token=gateway_token,
                timeout=60 * 60,
            )
            actual_sha = _verify_artifact_content(artifact, content)
            evidence = {**artifact, "verified_sha256": actual_sha, "gateway_job_id": job_id, "tool": job.get("tool")}
            _assert_real(f"artifact {artifact_id}", evidence)
            artifacts.append(evidence)
    report["jobs"] = jobs
    report["artifacts"] = artifacts


def _validate_job_attempts(run: dict[str, Any], jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    human_authorized_retry = any(
        str(review.get("resolution") or "") in {"rerun_requested", "continued_diagnostic"}
        for review in run.get("review_tasks") or []
        if isinstance(review, dict)
    )
    agentic_authorized_retry = any(
        isinstance(item, dict)
        and isinstance(item.get("patch"), dict)
        and str((item.get("patch") or {}).get("patch_id") or "").startswith(f"{run.get('run_id')}:plan-patch:")
        and bool(item.get("compiled_plan_sha256"))
        and bool(item.get("rerun_nodes"))
        for item in (run.get("agentic_loop") or {}).get("history", [])
        if isinstance((run.get("agentic_loop") or {}), dict)
    )
    authorized_retry = human_authorized_retry or agentic_authorized_retry
    historical: list[dict[str, Any]] = []
    for index, job in enumerate(jobs):
        status = str(job.get("status") or "")
        if status == "succeeded":
            continue
        tool = str(job.get("tool") or "")
        replacement = next(
            (
                candidate
                for candidate in jobs[index + 1 :]
                if str(candidate.get("tool") or "") == tool
                and str(candidate.get("status") or "") == "succeeded"
            ),
            None,
        )
        if replacement is None:
            raise AcceptanceError(
                f"Gateway job has no later succeeded replacement: {job.get('job_id')}: {status}"
            )
        if not authorized_retry:
            raise AcceptanceError(
                f"Gateway retry was not authorized by persisted human review or Agentic PlanPatch: {job.get('job_id')}"
            )
        historical.append({
            "job_id": str(job.get("job_id") or ""),
            "tool": tool,
            "status": status,
            "replacement_job_id": str(replacement.get("job_id") or ""),
            "error": job.get("error"),
        })
    return historical


def _verify_artifact_content(artifact: dict[str, Any], content: bytes) -> str:
    artifact_id = str(artifact.get("artifact_id") or "")
    actual_sha = hashlib.sha256(content).hexdigest()
    if actual_sha != artifact.get("sha256"):
        raise AcceptanceError(f"artifact checksum mismatch: {artifact_id}")
    declared_size = artifact.get("size_bytes")
    if isinstance(declared_size, bool) or not isinstance(declared_size, int) or declared_size < 0:
        raise AcceptanceError(f"artifact has invalid declared size: {artifact_id}")
    if len(content) != declared_size:
        raise AcceptanceError(f"artifact size mismatch: {artifact_id}")
    return actual_sha


def _verify_product_outputs(run: dict[str, Any], report: dict[str, Any]) -> None:
    artifacts = report["artifacts"]
    searchable = [
        f"{item.get('name', item.get('label', ''))} {item.get('uri', '')}".lower()
        for item in artifacts
    ]
    media = [str(item.get("media_type") or "").lower() for item in artifacts]
    checks = {
        "nemohermes_dag_run_id": bool(run.get("external_agent_run_id")),
        "real_gateway_jobs": bool(report["jobs"]),
        "generated_3d": any(value.startswith("model/") or name.endswith((".glb", ".gltf")) for value, name in zip(media, searchable)),
        "textured_3d": any((value.startswith("model/") or name.endswith((".glb", ".gltf"))) and any(key in name for key in ("texture", "paint", "textured")) for value, name in zip(media, searchable)),
        "part_segments": any(any(key in name for key in ("part_segment", "p3sam", "semantic_part")) for name in searchable),
        "abstract_mesh": any("abstract_mesh" in name or "abstractmesh" in name for name in searchable),
        "printable_dieline": any(any(key in name for key in ("dieline", "layout", "cut_plan", ".svg", ".pdf", ".dxf")) for name in searchable),
        "assembly_manual": any(any(key in name for key in ("manual", "instruction", "assembly_plan")) for name in searchable),
        "product_package": any(value == "application/zip" or "product_package" in name for value, name in zip(media, searchable)),
        "quality_report": any("quality" in name and (value == "application/json" or name.endswith(".json")) for value, name in zip(media, searchable)),
        "fabrication_ready_claim": run.get("final_claim_level") == "fabrication_ready",
        "required_quality_gates_passed": bool(run.get("quality_gates")) and all(
            str(gate.get("status")).lower() == "passed" for gate in run.get("quality_gates") or [] if gate.get("required", True)
        ),
    }
    report["checks"]["product_outputs"] = checks
    missing = [name for name, passed in checks.items() if not passed]
    if missing:
        raise AcceptanceError(f"real product output evidence is incomplete: {', '.join(missing)}")


def _verify_source_evidence(project: dict[str, Any], inputs: list[dict[str, Any]]) -> None:
    expected = {(Path(item["path"]).name, item["sha256"], item["size_bytes"]) for item in inputs}
    actual = {(str(item.get("filename")), str(item.get("sha256")), int(item.get("size_bytes") or 0)) for item in project.get("sources") or []}
    if actual != expected:
        raise AcceptanceError("BFF source evidence does not match real local inputs")


def _input_evidence(paths: list[Path]) -> list[dict[str, Any]]:
    evidence = []
    for raw in paths:
        path = raw.expanduser().resolve()
        if not path.is_file():
            raise AcceptanceError(f"real input does not exist: {path}")
        data = path.read_bytes()
        if not data:
            raise AcceptanceError(f"real input is empty: {path}")
        evidence.append({
            "path": str(path),
            "media_type": mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            "size_bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
        })
    return evidence


def _provider_endpoints(values: list[str]) -> dict[str, str]:
    result = {
        "hunyuan_shape": "http://127.0.0.1:8801",
        "p3sam": "http://127.0.0.1:8802",
        "hunyuan_paint": "http://127.0.0.1:8803",
    }
    for value in values:
        if "=" not in value:
            raise AcceptanceError(f"invalid --provider value: {value}")
        provider_id, url = value.split("=", 1)
        result[provider_id.strip()] = url.rstrip("/")
    return result


def _provider_token_env(provider_id: str) -> str:
    return f"LOWPOLY_PROVIDER_{provider_id.upper()}_TOKEN"


def _assert_real(label: str, payload: Any) -> None:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).lower()
    marker = next((value for value in FORBIDDEN_EVIDENCE if value in encoded), None)
    if marker:
        raise AcceptanceError(f"{label} contains forbidden non-product evidence marker: {marker}")


def _json_request(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    token: str = "",
    raw: bytes | None = None,
    content_type: str = "application/json",
    timeout: float = 60.0,
) -> dict[str, Any]:
    if raw is not None and payload is not None:
        raise ValueError("payload and raw are mutually exclusive")
    data = raw if raw is not None else json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = content_type
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise AcceptanceError(f"{method} {url} failed: {exc}") from exc
    if not isinstance(result, dict):
        raise AcceptanceError(f"{method} {url} did not return a JSON object")
    return result


def _bytes_request(method: str, url: str, *, token: str = "", timeout: float = 60.0) -> tuple[bytes, str]:
    headers = {"Accept": "*/*"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with urlopen(Request(url, headers=headers, method=method), timeout=timeout) as response:
            return response.read(), str(response.headers.get("Content-Type") or "application/octet-stream")
    except (HTTPError, URLError, TimeoutError) as exc:
        raise AcceptanceError(f"{method} {url} failed: {exc}") from exc


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


if __name__ == "__main__":
    raise SystemExit(main())
