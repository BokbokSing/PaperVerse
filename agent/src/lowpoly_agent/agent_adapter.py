from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Protocol

from .nemohermes_dag import (
    DEFAULT_AGENTD_MCP_SERVER,
    DEFAULT_LOCAL_MODEL,
    DEFAULT_LOWPOLY_MCP_SERVER,
    compile_nemohermes_continuation_prompt,
    compile_nemohermes_run_prompt,
)


TERMINAL_STATUSES = {"completed", "failed", "cancelled"}
ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
RUNNER_DIAGNOSTIC_PREFIX = "LOWPOLY_DIAGNOSTIC "


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AgentAdapterError(RuntimeError):
    pass


class AgentAdapter(Protocol):
    @property
    def available(self) -> bool: ...

    def dispatch(self, command: dict[str, Any]) -> dict[str, Any]: ...

    def submit_decision(self, external_run_id: str, command: dict[str, Any]) -> dict[str, Any]: ...

    def converse(self, prompt: str, *, expected_run_id: str) -> dict[str, Any]: ...

    def health(self) -> dict[str, Any]: ...

    def capabilities(self) -> dict[str, Any]: ...

    def toolsets(self) -> dict[str, Any]: ...

    def run_status(self, external_run_id: str) -> dict[str, Any]: ...

    def stream_events(self, external_run_id: str) -> Iterator[dict[str, Any]]: ...

    def probe_mcp_runtime(self, mcp_server: str, required_tools: tuple[str, ...]) -> dict[str, Any]: ...


class NemoHermesDagAdapter:
    def __init__(
        self,
        nemohermes_path: Path,
        *,
        sandbox: str,
        state_root: Path,
        timeout: float = 21600.0,
        model: str = DEFAULT_LOCAL_MODEL,
        agentd_mcp_server: str = DEFAULT_AGENTD_MCP_SERVER,
        lowpoly_mcp_server: str = DEFAULT_LOWPOLY_MCP_SERVER,
        node_binary: str = "node",
    ):
        if model != DEFAULT_LOCAL_MODEL:
            raise AgentAdapterError(f"only local model {DEFAULT_LOCAL_MODEL!r} is allowed")
        self.nemohermes_path = nemohermes_path.expanduser().resolve()
        self.sandbox = sandbox
        self.state_root = state_root.expanduser().resolve() / "nemohermes-runs"
        self.timeout = max(30.0, float(timeout))
        self.model = model
        self.agentd_mcp_server = agentd_mcp_server
        self.lowpoly_mcp_server = lowpoly_mcp_server
        self.node_binary = node_binary
        self._runs: dict[str, dict[str, Any]] = {}
        self._events: dict[str, list[dict[str, Any]]] = {}
        self._processes: dict[str, subprocess.Popen[str]] = {}
        self._lock = threading.RLock()
        self.state_root.mkdir(parents=True, exist_ok=True)

    @property
    def available(self) -> bool:
        return self.nemohermes_path.is_file() and shutil.which(self.node_binary) is not None

    def dispatch(self, command: dict[str, Any]) -> dict[str, Any]:
        if not self.available:
            raise AgentAdapterError("NemoHermes CLI is not configured or Node.js is unavailable")
        try:
            prompt = compile_nemohermes_run_prompt(
                command,
                model=self.model,
                agentd_mcp_server=self.agentd_mcp_server,
                lowpoly_mcp_server=self.lowpoly_mcp_server,
            )
        except (TypeError, ValueError) as exc:
            raise AgentAdapterError(str(exc)) from exc
        return self._start(prompt, product_run_id=str(command.get("run_id") or ""))

    def submit_decision(self, external_run_id: str, command: dict[str, Any]) -> dict[str, Any]:
        action = str((command.get("decision") or {}).get("action") or "").lower()
        if action == "stop":
            return self._stop(external_run_id)
        if not self.available:
            raise AgentAdapterError("NemoHermes CLI is not configured or Node.js is unavailable")
        try:
            prompt = compile_nemohermes_continuation_prompt(
                command,
                model=self.model,
                agentd_mcp_server=self.agentd_mcp_server,
                lowpoly_mcp_server=self.lowpoly_mcp_server,
            )
        except (TypeError, ValueError) as exc:
            raise AgentAdapterError(str(exc)) from exc
        return self._start(prompt, product_run_id=str(command.get("run_id") or ""))

    def converse(self, prompt: str, *, expected_run_id: str) -> dict[str, Any]:
        """Run one tool-free Hermes turn beside the product execution DAG."""
        if not self.available:
            raise AgentAdapterError("NemoHermes CLI is not configured or Node.js is unavailable")
        command = self._base_command() + [
            self.sandbox,
            "exec",
            "--stdin",
            "--timeout",
            "120",
            "--",
            "bash",
            "-lc",
            'prompt="$(cat)"; exec hermes chat -Q --ignore-rules --yolo '
            '--max-turns 1 -t "" --source tool -q "$prompt"',
        ]
        try:
            completed = subprocess.run(
                command,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=150.0,
                check=False,
                env={**os.environ, "NEMOCLAW_NO_POLICY_HINT": "1", "HERMES_MAX_TOKENS": "1200"},
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise AgentAdapterError(f"NemoHermes conversation failed: {exc}") from exc
        if completed.returncode != 0:
            raise AgentAdapterError(
                "NemoHermes conversation failed: "
                + self._diagnostic(completed.stderr or completed.stdout)
            )
        return _extract_conversation_json(completed.stdout, expected_run_id=expected_run_id)

    def health(self) -> dict[str, Any]:
        diagnostics: list[str] = []
        if not self.available:
            diagnostics.append("NemoHermes CLI is not configured or Node.js is unavailable")
            return {
                "ok": False,
                "role": "nemohermes_dag",
                "status": "unavailable",
                "sandbox": self.sandbox,
                "model": self.model,
                "inference_backend": "local_vllm",
                "diagnostics": diagnostics,
            }
        completed = self._run_cli([self.sandbox, "status"], timeout=30.0)
        output = ANSI_ESCAPE_RE.sub("", completed.stdout + "\n" + completed.stderr)
        hermes_running = (
            "Hermes Agent: running" in output
            or "Harness:  Hermes Agent (gateway)" in output
            or "Harness: Hermes Agent (gateway)" in output
        )
        checks = {
            "sandbox is not Ready": "Phase: Ready" in output,
            "Hermes Agent is not running": hermes_running,
            "local inference is not healthy": "Inference: healthy" in output,
            "NemoHermes is not routed to a Qwen model": re.search(r"Model:\s+.*Qwen", output, re.IGNORECASE) is not None,
        }
        diagnostics.extend(message for message, passed in checks.items() if not passed)
        # Current NemoClaw returns a non-zero status for advisory version
        # verification failures even when the sandbox, harness and inference
        # route are all live. Treat the concrete runtime checks above as the
        # health contract; retain the exit code only when one of them failed.
        if completed.returncode != 0 and diagnostics:
            diagnostics.append(f"NemoHermes status exited with code {completed.returncode}")
        return {
            "ok": not diagnostics,
            "role": "nemohermes_dag",
            "status": "available" if not diagnostics else "unavailable",
            "sandbox": self.sandbox,
            "model": self.model,
            "inference_backend": "local_vllm",
            "diagnostics": diagnostics,
        }

    def capabilities(self) -> dict[str, Any]:
        health = self.health()
        return {
            "schema_version": "1.0",
            "role": "hermes_agent",
            "agent_id": f"nemohermes:{self.sandbox}",
            "registration_mode": "agentd_dynamic",
            "model": self.model,
            "inference_backend": "local_vllm",
            "dag": {
                "enabled": True,
                "mcp_server": self.agentd_mcp_server,
                "worker_agents": ["hermes", "claude-code", "codex", "opencode"],
                "worker_model": self.model,
            },
            "domain_mcp_server": self.lowpoly_mcp_server,
            "tools": [],
            "diagnostics": list(health.get("diagnostics") or []),
        }

    def toolsets(self) -> dict[str, Any]:
        return {
            "object": "list",
            "platform": "nemohermes",
            "data": [
                {"name": self.agentd_mcp_server, "enabled": True},
                {"name": self.lowpoly_mcp_server, "enabled": True},
            ],
        }

    def run_status(self, external_run_id: str) -> dict[str, Any]:
        with self._lock:
            run = self._runs.get(external_run_id)
            if run is None:
                run = self._load_run(external_run_id)
                if run is not None:
                    self._runs[external_run_id] = run
            if run is None:
                raise AgentAdapterError(f"NemoHermes run not found: {external_run_id}")
            return dict(run)

    def stream_events(self, external_run_id: str) -> Iterator[dict[str, Any]]:
        cursor = 0
        while True:
            with self._lock:
                events = list(self._events.get(external_run_id, []))
                run = self._runs.get(external_run_id)
            while cursor < len(events):
                yield dict(events[cursor])
                cursor += 1
            if run and str(run.get("status") or "") in TERMINAL_STATUSES and cursor >= len(events):
                return
            if run is None:
                self.run_status(external_run_id)
            time.sleep(0.2)

    def probe_mcp_runtime(self, mcp_server: str, required_tools: tuple[str, ...]) -> dict[str, Any]:
        completed = self._run_cli(
            [
                self.sandbox,
                "exec",
                "--timeout",
                "90",
                "--",
                "/opt/hermes/.venv/bin/python",
                "/sandbox/nemohermes_mcp_stdio_proxy.py",
                mcp_server,
                "--list",
            ],
            timeout=120.0,
        )
        output = completed.stdout + "\n" + completed.stderr
        if completed.returncode != 0 or '"result"' not in output:
            raise AgentAdapterError(f"NemoHermes MCP test failed for {mcp_server}: {self._diagnostic(output)}")
        missing = [tool for tool in required_tools if tool not in output]
        if missing:
            raise AgentAdapterError(f"NemoHermes MCP {mcp_server} is missing tools: {', '.join(missing)}")
        return {
            "mcp_server": mcp_server,
            "required_tools": list(required_tools),
            "connected": True,
            "local_model": self.model,
        }

    def _start(self, prompt: str, *, product_run_id: str) -> dict[str, Any]:
        self._sync_runtime_scripts()
        external_run_id = f"nemoclaw-{uuid.uuid4().hex[:16]}"
        run = {
            "object": "nemohermes.dag_run",
            "run_id": external_run_id,
            "product_run_id": product_run_id,
            "status": "queued",
            "output": "",
            "error": None,
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "diagnostic": None,
        }
        with self._lock:
            self._runs[external_run_id] = run
            self._events[external_run_id] = []
            self._persist_run(run)
        threading.Thread(
            target=self._execute,
            args=(external_run_id, prompt),
            daemon=True,
            name=f"nemohermes-{external_run_id}",
        ).start()
        return dict(run)

    def _sync_runtime_scripts(self) -> None:
        """Upload the exact checked-out runner before every sandbox execution."""
        agent_root = Path(os.environ.get("LOWPOLY_AGENT_ROOT", "/workspace/low-poly/agent"))
        docker = os.environ.get("LOWPOLY_DOCKER_BIN", "/usr/bin/docker")
        container = self._run_docker(
            [docker, "ps", "--filter", f"label=openshell.ai/sandbox-name={self.sandbox}", "-q"],
            timeout=30.0,
        )
        container_ids = [value.strip() for value in container.stdout.splitlines() if value.strip()]
        if container.returncode != 0 or len(container_ids) != 1:
            detail = self._diagnostic(container.stdout + "\n" + container.stderr)
            raise AgentAdapterError(
                f"NemoHermes sandbox container resolution failed for {self.sandbox}: {detail}"
            )
        container_id = container_ids[0]
        for name in ("nemohermes_mcp_stdio_proxy.py", "run_nemohermes_until_terminal.py"):
            source = agent_root / "scripts" / name
            if not source.is_file():
                raise AgentAdapterError(f"NemoHermes runtime script is missing: {source}")
            completed = self._run_docker(
                [docker, "cp", str(source), f"{container_id}:/sandbox/{name}"],
                timeout=60.0,
            )
            if completed.returncode != 0:
                detail = self._diagnostic(completed.stdout + "\n" + completed.stderr)
                raise AgentAdapterError(f"NemoHermes runtime script sync failed for {name}: {detail}")
        permissions = self._run_docker(
            [
                docker, "exec", container_id, "sh", "-lc",
                "chown sandbox:sandbox /sandbox/nemohermes_mcp_stdio_proxy.py "
                "/sandbox/run_nemohermes_until_terminal.py && "
                "chmod 755 /sandbox/nemohermes_mcp_stdio_proxy.py "
                "/sandbox/run_nemohermes_until_terminal.py",
            ],
            timeout=30.0,
        )
        if permissions.returncode != 0:
            detail = self._diagnostic(permissions.stdout + "\n" + permissions.stderr)
            raise AgentAdapterError(f"NemoHermes runtime script permission sync failed: {detail}")

    @staticmethod
    def _run_docker(args: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise AgentAdapterError(f"Docker runtime sync failed: {exc}") from exc

    def _execute(self, external_run_id: str, prompt: str) -> None:
        self._update_run(external_run_id, status="running", started_at=_utc_now())
        self._append_event(external_run_id, {"event": "run.started", "run_id": external_run_id})
        command = self._base_command() + [
            self.sandbox,
            "exec",
            "--stdin",
            "--timeout",
            str(int(self.timeout)),
            "--",
            "bash",
            "-lc",
            # Hermes 0.18 one-shot may exit successfully after a tool batch
            # without emitting its final response. The sandbox runner resumes
            # that exact persisted session until a terminal result exists.
            "export NEMOCLAW_NO_POLICY_HINT=1; exec /opt/hermes/.venv/bin/python /sandbox/run_nemohermes_until_terminal.py",
        ]
        try:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                # This diagnostic is emitted by the host-side NemoClaw wrapper,
                # so setting it only inside the sandbox cannot suppress a stale
                # denied-flow hint. The sandbox still blocks non-local egress.
                env={**os.environ, "NEMOCLAW_NO_POLICY_HINT": "1"},
            )
            with self._lock:
                self._processes[external_run_id] = process
            assert process.stdin is not None and process.stdout is not None and process.stderr is not None
            process.stdin.write(prompt)
            process.stdin.close()
            stdout_lines: list[str] = []
            stderr_lines: list[str] = []

            def consume_stdout() -> None:
                assert process.stdout is not None
                stdout_lines.extend(iter(process.stdout.readline, ""))

            def consume_stderr() -> None:
                assert process.stderr is not None
                for line in iter(process.stderr.readline, ""):
                    if line.startswith(RUNNER_DIAGNOSTIC_PREFIX):
                        try:
                            diagnostic = json.loads(line[len(RUNNER_DIAGNOSTIC_PREFIX):])
                        except json.JSONDecodeError:
                            stderr_lines.append(line)
                            continue
                        if isinstance(diagnostic, dict):
                            self._update_run(external_run_id, diagnostic=diagnostic)
                            self._append_event(
                                external_run_id,
                                {"event": "run.diagnostic", "run_id": external_run_id, "diagnostic": diagnostic},
                            )
                            continue
                    stderr_lines.append(line)

            readers = [
                threading.Thread(target=consume_stdout, daemon=True, name=f"{external_run_id}-stdout"),
                threading.Thread(target=consume_stderr, daemon=True, name=f"{external_run_id}-stderr"),
            ]
            for reader in readers:
                reader.start()
            process.wait(timeout=self.timeout + 30.0)
            for reader in readers:
                reader.join(timeout=5.0)
            stdout = "".join(stdout_lines)
            stderr = "".join(stderr_lines)
            if process.returncode == 0:
                output = _extract_terminal_json(stdout)
                terminal = self._update_run(external_run_id, status="completed", output=output, error=None)
                self._append_event(
                    external_run_id,
                    {"event": "run.completed", "run_id": external_run_id, **terminal},
                )
            else:
                error = self._diagnostic(stderr or stdout)
                terminal = self._update_run(external_run_id, status="failed", error=error)
                self._append_event(
                    external_run_id,
                    {"event": "run.failed", "run_id": external_run_id, "error": error, **terminal},
                )
        except subprocess.TimeoutExpired:
            with self._lock:
                process = self._processes.get(external_run_id)
            if process is not None:
                process.terminate()
            terminal = self._update_run(external_run_id, status="failed", error="NemoHermes DAG run timed out")
            self._append_event(
                external_run_id,
                {"event": "run.failed", "run_id": external_run_id, "error": terminal["error"], **terminal},
            )
        except (OSError, AgentAdapterError, ValueError) as exc:
            terminal = self._update_run(external_run_id, status="failed", error=str(exc))
            self._append_event(
                external_run_id,
                {"event": "run.failed", "run_id": external_run_id, "error": str(exc), **terminal},
            )
        finally:
            with self._lock:
                self._processes.pop(external_run_id, None)

    def _stop(self, external_run_id: str) -> dict[str, Any]:
        with self._lock:
            process = self._processes.get(external_run_id)
        if process is not None and process.poll() is None:
            process.terminate()
        terminal = self._update_run(external_run_id, status="cancelled", error=None)
        self._append_event(
            external_run_id,
            {"event": "run.cancelled", "run_id": external_run_id, **terminal},
        )
        return terminal

    def _run_cli(self, args: list[str], *, timeout: float) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run(
                self._base_command() + args,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise AgentAdapterError(f"NemoHermes CLI failed: {exc}") from exc

    def _base_command(self) -> list[str]:
        return [self.node_binary, str(self.nemohermes_path)]

    def _update_run(self, external_run_id: str, **updates: Any) -> dict[str, Any]:
        with self._lock:
            run = self._runs.get(external_run_id)
            if run is None:
                raise AgentAdapterError(f"NemoHermes run not found: {external_run_id}")
            run.update(updates)
            run["updated_at"] = _utc_now()
            if str(run.get("status") or "") in TERMINAL_STATUSES and not run.get("finished_at"):
                run["finished_at"] = run["updated_at"]
            self._persist_run(run)
            return dict(run)

    def _append_event(self, external_run_id: str, event: dict[str, Any]) -> None:
        with self._lock:
            record = dict(event)
            record.setdefault("created_at", _utc_now())
            self._events.setdefault(external_run_id, []).append(record)

    def _persist_run(self, run: dict[str, Any]) -> None:
        path = self.state_root / f"{run['run_id']}.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)

    def _load_run(self, external_run_id: str) -> dict[str, Any] | None:
        if not external_run_id or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for character in external_run_id):
            raise AgentAdapterError("invalid NemoHermes run ID")
        path = self.state_root / f"{external_run_id}.json"
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AgentAdapterError(f"invalid persisted NemoHermes run: {exc}") from exc
        return payload if isinstance(payload, dict) else None

    @staticmethod
    def _diagnostic(output: str) -> str:
        compact = " ".join(str(output or "").strip().split())
        return compact[-2000:] or "no diagnostic output"


class UnconfiguredAgentAdapter:
    @property
    def available(self) -> bool:
        return False

    def dispatch(self, command: dict[str, Any]) -> dict[str, Any]:
        del command
        raise AgentAdapterError("NemoHermes CLI is not configured")

    def submit_decision(self, external_run_id: str, command: dict[str, Any]) -> dict[str, Any]:
        del external_run_id, command
        raise AgentAdapterError("NemoHermes CLI is not configured")

    def converse(self, prompt: str, *, expected_run_id: str) -> dict[str, Any]:
        del prompt, expected_run_id
        raise AgentAdapterError("NemoHermes CLI is not configured")

    def health(self) -> dict[str, Any]:
        return {"ok": False, "role": "nemohermes_dag", "status": "not_configured", "diagnostics": ["NemoHermes CLI is not configured"]}

    def capabilities(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "role": "hermes_agent",
            "agent_id": "unconfigured",
            "registration_mode": "agentd_dynamic",
            "model": DEFAULT_LOCAL_MODEL,
            "tools": [],
            "diagnostics": ["NemoHermes CLI is not configured"],
        }

    def toolsets(self) -> dict[str, Any]:
        return {"object": "list", "platform": "unconfigured", "data": []}

    def run_status(self, external_run_id: str) -> dict[str, Any]:
        del external_run_id
        raise AgentAdapterError("NemoHermes CLI is not configured")

    def stream_events(self, external_run_id: str) -> Iterator[dict[str, Any]]:
        del external_run_id
        if False:
            yield {}
        raise AgentAdapterError("NemoHermes CLI is not configured")

    def probe_mcp_runtime(self, mcp_server: str, required_tools: tuple[str, ...]) -> dict[str, Any]:
        del mcp_server, required_tools
        raise AgentAdapterError("NemoHermes CLI is not configured")


def build_agent_adapter(
    nemohermes_path: Path,
    *,
    sandbox: str,
    state_root: Path,
    timeout: float,
    model: str = DEFAULT_LOCAL_MODEL,
    agentd_mcp_server: str = DEFAULT_AGENTD_MCP_SERVER,
    lowpoly_mcp_server: str = DEFAULT_LOWPOLY_MCP_SERVER,
    node_binary: str = "node",
) -> AgentAdapter:
    if str(nemohermes_path):
        return NemoHermesDagAdapter(
            nemohermes_path,
            sandbox=sandbox,
            state_root=state_root,
            timeout=timeout,
            model=model,
            agentd_mcp_server=agentd_mcp_server,
            lowpoly_mcp_server=lowpoly_mcp_server,
            node_binary=node_binary,
        )
    return UnconfiguredAgentAdapter()


def _extract_terminal_json(output: str) -> str:
    stripped = str(output or "").strip()
    if not stripped:
        raise AgentAdapterError("NemoHermes returned empty output")
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    for index, character in enumerate(stripped):
        if character != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(stripped[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            candidates.append(payload)
    required = {
        "schema_version",
        "project_id",
        "run_id",
        "status",
        "gateway_job_ids",
        "quality_gate_passed",
        "claim_level",
    }
    ordered = list(reversed(candidates))
    for payload in ordered:
        # A planned HermesRunResult contains a nested ExecutionPlan which also
        # has schema_version and run_id.  Requiring the complete result
        # envelope prevents the nested plan from being mistaken for the
        # terminal coordinator response.
        if required.issubset(payload):
            return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    # Keep compatibility with diagnostic adapters that emit the historical
    # minimal envelope.  Requiring status in this fallback still excludes a
    # nested ExecutionPlan, which intentionally has no run-result status.
    minimal = {"schema_version", "run_id", "status"}
    for payload in ordered:
        if minimal.issubset(payload):
            return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    raise AgentAdapterError("NemoHermes output did not contain a HermesRunResult JSON object")


def _extract_conversation_json(output: str, *, expected_run_id: str) -> dict[str, Any]:
    stripped = ANSI_ESCAPE_RE.sub("", str(output or "")).strip()
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    for index, character in enumerate(stripped):
        if character != "{":
            continue
        try:
            payload, _ = decoder.raw_decode(stripped[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            candidates.append(payload)
    intents = {
        "progress",
        "explain_failure",
        "retry_guidance",
        "parameter_guidance",
        "open_artifacts",
        "general",
    }
    actions = {"none", "open_progress", "open_artifacts"}
    for payload in reversed(candidates):
        if not {"schema_version", "run_id", "intent", "reply", "ui_action"}.issubset(payload):
            continue
        if payload.get("schema_version") != "1.0" or str(payload.get("run_id") or "") != expected_run_id:
            continue
        intent = str(payload.get("intent") or "")
        action = str(payload.get("ui_action") or "")
        reply = str(payload.get("reply") or "").strip()
        if intent not in intents or action not in actions or not reply:
            continue
        return {
            "schema_version": "1.0",
            "run_id": expected_run_id,
            "intent": intent,
            "reply": reply[:2000],
            "ui_action": action,
            "read_only": True,
        }
    raise AgentAdapterError("NemoHermes output did not contain a valid read-only conversation response")
