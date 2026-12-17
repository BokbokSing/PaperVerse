"""agentd DAG Engine — deterministic task graph execution.

Accepts a declarative task graph, topologically sorts it, executes
independent nodes in parallel waves, handles failures with retry,
tracks progress, and aggregates results.

This is PURE CODE — no LLM decisions inside. The LLM decides WHAT
tasks to create; the engine guarantees HOW they execute.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import sqlite3
import subprocess
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

# Ensure agentd_core is importable
import sys as _sys
_agentd_home = str(Path.home() / ".agentd")
if _agentd_home not in _sys.path:
    _sys.path.insert(0, _agentd_home)
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

# ── Circuit Breaker ────────────────────────────────────────────────

@dataclass
class CircuitBreaker:
    """Per-agent failure protection. After N consecutive failures, the agent
    enters OPEN state and won't be called for `cooldown_seconds`. After cooldown,
    allows one trial (HALF_OPEN). Success resets to CLOSED; failure re-opens."""
    agent_name: str
    failure_threshold: int = 5
    cooldown_seconds: int = 120
    _failures: int = 0
    _last_failure_time: float = 0.0
    _state: str = "CLOSED"  # CLOSED, OPEN, HALF_OPEN

    def can_execute(self) -> bool:
        if self._state == "CLOSED":
            return True
        if self._state == "OPEN":
            if time.time() - self._last_failure_time > self.cooldown_seconds:
                self._state = "HALF_OPEN"
                return True
            return False
        return True  # HALF_OPEN — allow trial

    def record_success(self) -> None:
        self._failures = 0
        self._state = "CLOSED"

    def record_failure(self) -> None:
        self._failures += 1
        self._last_failure_time = time.time()
        if self._state == "HALF_OPEN" or self._failures >= self.failure_threshold:
            self._state = "OPEN"
            logger.warning("Circuit breaker OPEN for %s (%d failures, cooldown %ds)",
                          self.agent_name, self._failures, self.cooldown_seconds)


# ── DAG State Persistence ──────────────────────────────────────────

class DAGStore:
    """Persist DAG execution state to SQLite for crash recovery and idempotency."""

    def __init__(self, db_path: str = ""):
        self._db_path = db_path or str(Path.home() / ".agentd" / "dag_state.db")
        self._db: Optional[sqlite3.Connection] = None
        self._lock = threading.Lock()

    def open(self) -> None:
        self._db = sqlite3.connect(self._db_path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.executescript("""
        CREATE TABLE IF NOT EXISTS dag_runs (
            dag_id TEXT PRIMARY KEY,
            status TEXT NOT NULL DEFAULT 'running',
            total_nodes INTEGER DEFAULT 0,
            completed_nodes INTEGER DEFAULT 0,
            failed_nodes INTEGER DEFAULT 0,
            wave INTEGER DEFAULT 0,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS dag_nodes (
            dag_id TEXT NOT NULL,
            node_id TEXT NOT NULL,
            agent TEXT NOT NULL,
            model TEXT DEFAULT '',
            description TEXT DEFAULT '',
            status TEXT DEFAULT 'pending',
            execution_hash TEXT DEFAULT '',
            result TEXT DEFAULT '',
            error TEXT DEFAULT '',
            attempts INTEGER DEFAULT 0,
            iteration INTEGER DEFAULT 0,
            started_at TEXT DEFAULT NULL,
            completed_at TEXT DEFAULT NULL,
            primary_agent TEXT DEFAULT '',
            routing_events TEXT DEFAULT '[]',
            PRIMARY KEY (dag_id, node_id)
        );
        """)
        columns = {
            row["name"] for row in self._db.execute("PRAGMA table_info(dag_nodes)").fetchall()
        }
        if "primary_agent" not in columns:
            self._db.execute("ALTER TABLE dag_nodes ADD COLUMN primary_agent TEXT DEFAULT ''")
        if "routing_events" not in columns:
            self._db.execute("ALTER TABLE dag_nodes ADD COLUMN routing_events TEXT DEFAULT '[]'")
        self._db.commit()

    def close(self) -> None:
        if self._db:
            self._db.close()

    def save_run(self, state: 'DAGState') -> None:
        with self._lock:
            summary = state.summary()
            self._db.execute(
            "INSERT OR REPLACE INTO dag_runs (dag_id, status, total_nodes, completed_nodes, failed_nodes, wave, updated_at) VALUES (?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)",
            (state.group_id, "running" if summary["pending"] > 0 or summary["running"] > 0 else "complete",
             summary["total"], summary["completed"], summary["failed"], summary["wave"])
        )
        for nid, node in state.nodes.items():
            exec_hash = self._compute_hash(node)
            self._db.execute(
                "INSERT OR REPLACE INTO dag_nodes (dag_id, node_id, agent, model, description, status, execution_hash, result, error, attempts, iteration, primary_agent, routing_events) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (state.group_id, nid, node.agent, node.model, node.description[:500],
                 node.status, exec_hash,
                 (node.result or "")[:2000], (node.error or "")[:500],
                 node.attempts, node.iteration,
                 str(node.metadata.get("primary_agent") or node.agent),
                 json.dumps(node.metadata.get("routing_events") or [], separators=(",", ":")))
            )
        self._db.commit()

    def load_run(self, dag_id: str, node_map: Dict[str, 'DAGNode']) -> Optional['DAGState']:
        """Load a previously saved DAG run. Returns None if not found."""
        with self._lock:
            run_row = self._db.execute(
            "SELECT * FROM dag_runs WHERE dag_id=?", (dag_id,)
        ).fetchone()
        if not run_row:
            return None

        for nid, node in node_map.items():
            node_row = self._db.execute(
                "SELECT * FROM dag_nodes WHERE dag_id=? AND node_id=?", (dag_id, nid)
            ).fetchone()
            if not node_row:
                continue
            current_hash = self._compute_hash(node)
            saved_hash = node_row["execution_hash"]
            if saved_hash == current_hash:
                # Idempotent: same input, same status — restore
                node.metadata["primary_agent"] = str(node_row["primary_agent"] or node.agent)
                node.status = node_row["status"]
                node.result = node_row["result"]
                node.error = node_row["error"]
                node.attempts = node_row["attempts"]
                node.iteration = node_row["iteration"]
                node.completed_at = node_row["completed_at"]
                node.agent = node_row["agent"]
                try:
                    node.metadata["routing_events"] = json.loads(node_row["routing_events"] or "[]")
                except json.JSONDecodeError:
                    node.metadata["routing_events"] = []
                node.metadata["effective_agent"] = node.agent
            # If hash differs, node content changed — must re-run

        # Rebuild state
        downstream: Dict[str, List[str]] = defaultdict(list)
        indegree: Dict[str, int] = {}
        for n in node_map.values():
            indegree[n.id] = sum(1 for d in n.depends_on if d in node_map)
            for dep in n.depends_on:
                if dep in node_map:
                    downstream[dep].append(n.id)

        # Adjust indegree: completed nodes no longer block downstream
        for nid, node in node_map.items():
            if node.status == "completed":
                for child in downstream.get(nid, []):
                    indegree[child] = max(0, indegree.get(child, 0) - 1)

        state = DAGState(
            nodes=node_map,
            edges=dict(downstream),
            indegree=indegree,
            wave=run_row["wave"],
            group_id=dag_id,
        )
        return state

    @staticmethod
    def _compute_hash(node: 'DAGNode') -> str:
        """Hash of the node's input parameters. Same hash = same task = idempotent."""
        primary_agent = str(node.metadata.get("primary_agent") or node.agent)
        content = f"{node.id}|{node.description}|{primary_agent}|{node.model}|{node.workdir}"
        return hashlib.sha256(content.encode()).hexdigest()[:16]


# Circuit breaker registry (per-agent)
# Approximate cost per 1K output tokens
MODEL_COST_PER_1K = {
    "opus": 0.015, "sonnet": 0.003, "haiku": 0.0008, "fable": 0.0005,
    "deepseek-v4-pro": 0.002, "deepseek-v4-flash": 0.0005,
    "step-3.7-flash": 0.001, "claude-sonnet-4": 0.003, "claude-opus-4": 0.015,
}

_circuit_breakers: Dict[str, CircuitBreaker] = {}
_store: Optional[DAGStore] = None


def get_store() -> DAGStore:
    global _store
    if _store is None:
        _store = DAGStore()
        _store.open()
    return _store


def get_breaker(agent_name: str) -> CircuitBreaker:
    if agent_name not in _circuit_breakers:
        _circuit_breakers[agent_name] = CircuitBreaker(agent_name)
    return _circuit_breakers[agent_name]

logger = logging.getLogger(__name__)

EXTERNAL_MODELS = frozenset({"stepfun"})
CLAUDE_STEP_CAPABILITIES = frozenset({
    "sanitized_code_analysis",
    "sanitized_cross_file_diagnosis",
    "sanitized_tool_loop",
})
_EXTERNAL_FORBIDDEN = re.compile(
    r"(?:PRIVATE_PRODUCT_REQUEST|file://|https?://|/(?:home|Users|var|workspace|tmp)/|"
    r"(?:api[_-]?key|token|secret|authorization)\s*[:=]|\b[a-fA-F0-9]{64}\b)",
    re.IGNORECASE,
)


def _sanitize_external_handoff(value: Any) -> Any:
    """Redact transport-sensitive material before an external-model handoff."""
    if isinstance(value, dict):
        sanitized: Dict[str, Any] = {}
        for key, item in value.items():
            lowered = str(key).lower()
            if any(part in lowered for part in ("path", "url", "uri", "token", "secret", "key", "hash", "sha")):
                sanitized[str(key)] = "[redacted]"
            else:
                sanitized[str(key)] = _sanitize_external_handoff(item)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_external_handoff(item) for item in value[:32]]
    if isinstance(value, str):
        return _EXTERNAL_FORBIDDEN.sub("[redacted]", value)[:2000]
    return value


def _enforce_external_privacy(node: "DAGNode", description: str) -> None:
    if node.model not in EXTERNAL_MODELS:
        return
    if node.metadata.get("privacy_scope") != "sanitized" or node.metadata.get("external_payload") is not True:
        raise ValueError(f"external model node '{node.id}' is missing the sanitized privacy contract")
    if _EXTERNAL_FORBIDDEN.search(description):
        raise ValueError(f"external model node '{node.id}' contains forbidden private payload material")


def _safe_exception_message(exc: Exception) -> str:
    """Return bounded diagnostics without serializing credential-bearing argv."""
    text = str(exc).strip()
    text = re.sub(r"--env\s+\S+", "--env [redacted]", text)
    text = re.sub(
        r"(?i)((?:api[_-]?key|token|secret|authorization)\s*[:=])\s*\S+",
        r"\1[redacted]",
        text,
    )
    text = _EXTERNAL_FORBIDDEN.sub("[redacted]", text)
    return text[:500] or type(exc).__name__


def _record_routing_event(
    node: "DAGNode", *, kind: str, from_agent: str, to_agent: str, reason: str,
) -> None:
    events = node.metadata.setdefault("routing_events", [])
    events.append({
        "kind": kind,
        "from_agent": from_agent,
        "to_agent": to_agent,
        "model": node.model,
        "reason": reason,
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    node.metadata["effective_agent"] = to_agent


def _apply_capability_route(node: "DAGNode") -> None:
    """Select Claude+Step only for explicitly sanitized code/tool workloads."""
    node.metadata.setdefault("primary_agent", node.agent)
    capability = str(node.metadata.get("capability_class") or "")
    if capability not in CLAUDE_STEP_CAPABILITIES:
        node.metadata["effective_agent"] = node.agent
        return
    if node.model != "stepfun":
        raise ValueError(f"capability route '{capability}' requires model 'stepfun'")
    _enforce_external_privacy(node, node.description)
    if node.agent != "claude-code":
        previous = node.agent
        node.agent = "claude-code"
        _record_routing_event(
            node,
            kind="capability_route",
            from_agent=previous,
            to_agent=node.agent,
            reason=capability,
        )


def _apply_declared_fallback(node: "DAGNode", failure_kind: str) -> bool:
    fallback_agent = str(node.metadata.get("fallback_agent") or "")
    fallback_on = {str(item) for item in (node.metadata.get("fallback_on") or [])}
    if (
        not fallback_agent
        or fallback_agent == node.agent
        or failure_kind not in fallback_on
        or node.metadata.get("fallback_used")
    ):
        return False
    if node.model in EXTERNAL_MODELS:
        _enforce_external_privacy(node, node.description)
    previous = node.agent
    node.agent = fallback_agent
    node.status = "pending"
    node.error = None
    node.metadata["fallback_used"] = True
    _record_routing_event(
        node,
        kind="failure_fallback",
        from_agent=previous,
        to_agent=fallback_agent,
        reason=failure_kind,
    )
    logger.warning(
        "DAG node %s routed from %s to %s after %s",
        node.id, previous, fallback_agent, failure_kind,
    )
    return True


# ── data model ─────────────────────────────────────────────────────────

@dataclass
class DAGNode:
    """A single task node in the DAG."""
    id: str
    description: str
    agent: str                          # 'claude-code', 'hermes', 'codex', 'opencode'
    # Model config name (for example: qwen-local, deepseek, stepfun).
    # Unregistered names such as sonnet are passed through without sandbox config.
    model: str = "sonnet"
    persona: Optional[str] = None
    workdir: str = "."
    max_turns: int = 50
    max_retries: int = 1                # Retry count on failure
    depends_on: List[str] = field(default_factory=list)

    # Conditional branching
    condition: Optional[str] = None      # Python expr: "result.returncode == 0" or "'APPROVED' in stdout"
    on_success: Optional[str] = None     # Node ID to execute if condition is true
    on_failure: Optional[str] = None     # Node ID to execute if condition is false

    # Review loop: when a review fails, loop back to fix node instead of skipping
    loop_back_to: Optional[str] = None   # Node ID to restart on failure
    max_iterations: int = 3              # Max times the loop can execute

    # Budget & cost
    estimated_cost_usd: float = 0.0     # Estimated cost for this node
    actual_cost_usd: float = 0.0        # Actual cost (set after execution)

    # Saga compensation
    compensate: Optional[str] = None     # Shell command to undo this node's work

    # Human-in-the-loop
    require_approval: bool = False       # Pause before executing this node

    # Schema validation
    output_schema: Optional[str] = None  # JSON schema to validate output against

    # Dynamic task expansion
    expand_tasks: Optional[str] = None   # Python expr returning list of new DAGNode dicts

    metadata: Dict[str, Any] = field(default_factory=dict)

    # Runtime state
    status: str = "pending"             # pending → waiting_approval → running → completed / failed / skipped
    result: Optional[str] = None
    error: Optional[str] = None
    attempts: int = 0
    iteration: int = 0                   # Current loop iteration
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    task_id: Optional[str] = None       # External process id
    elapsed_seconds: float = 0.0        # How long the node took


@dataclass
class DAGState:
    """Mutable state for a running DAG execution."""
    nodes: Dict[str, DAGNode]
    edges: Dict[str, List[str]]         # id → [downstream_ids]
    indegree: Dict[str, int]            # id → count of unfinished upstream
    wave: int = 0
    group_id: Optional[str] = None

    def all_done(self) -> bool:
        return all(n.status in ("completed", "failed", "skipped") for n in self.nodes.values())

    def failed_nodes(self) -> List[DAGNode]:
        return [n for n in self.nodes.values() if n.status == "failed"]

    def completed_nodes(self) -> List[DAGNode]:
        return [n for n in self.nodes.values() if n.status == "completed"]

    def summary(self) -> Dict[str, Any]:
        total = len(self.nodes)
        completed = len(self.completed_nodes())
        failed = len(self.failed_nodes())
        pending = sum(1 for n in self.nodes.values() if n.status == "pending")
        running = sum(1 for n in self.nodes.values() if n.status == "running")
        return {
            "wave": self.wave,
            "total": total,
            "completed": completed,
            "failed": failed,
            "pending": pending,
            "running": running,
            "nodes": {nid: {
                          "status": n.status,
                          "agent": n.agent,
                          "model": n.model,
                          "attempts": n.attempts,
                          "routing": {
                              "primary_agent": n.metadata.get("primary_agent", n.agent),
                              "effective_agent": n.metadata.get("effective_agent", n.agent),
                              "events": list(n.metadata.get("routing_events") or []),
                          },
                          # Worker CLIs can prepend verbose transport/debug text.
                          # The role contract requires a concise JSON report at
                          # the end, so retain that tail without feeding tens of
                          # thousands of duplicate tokens back to NemoHermes.
                          "output": n.result[-4000:] if n.result else None,
                          "output_truncated": bool(n.result and len(n.result) > 4000),
                          "error": n.error,
                      }
                      for nid, n in self.nodes.items()},
        }


# ── executor ───────────────────────────────────────────────────────────

def _make_run_command(node: DAGNode) -> List[str]:
    """Build the CLI command for this node's agent."""
    # Translate standard tool names in task description to agent-native names
    desc = node.description
    handoffs = node.metadata.get("upstream_handoffs")
    if handoffs and node.model in EXTERNAL_MODELS:
        handoffs = _sanitize_external_handoff(handoffs)
    if handoffs:
        desc += (
            "\n\nUPSTREAM_HANDOFFS (authoritative outputs from completed dependencies; "
            "consume them, do not repeat their work):\n"
            + json.dumps(handoffs, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )
    _enforce_external_privacy(node, desc)
    try:
        from translator import get_translator
        t = get_translator()
        desc = t.translate_task(desc, node.agent)
    except ImportError:
        pass

    # Check whether the selected model is configured for sandbox execution.
    use_sandbox = False
    db = None
    try:
        from agentd_core import AgentdDB, model_config_get
        db = AgentdDB()
        db.open()
        cfg = model_config_get(db, node.model)
        if cfg and cfg.get("sandbox", False):
            use_sandbox = True
    except Exception:
        pass
    finally:
        if db is not None:
            db.close()

    # Build context hint with tool mappings
    context_hint = ""
    try:
        from translator import get_translator
        t = get_translator()
        context_hint = t.agent_prompt_context(node.agent)
    except ImportError:
        pass

    if node.agent == "claude-code":
        cmd = ["claude", "-p", desc,
               "--output-format", "text",
               "--max-turns", str(node.max_turns),
               "--permission-mode", "bypassPermissions"]
        if node.persona:
            cmd += ["--append-system-prompt", f"You are a {node.persona}."]
        if context_hint:
            cmd += ["--append-system-prompt", context_hint]
        if node.model == "stepfun":
            # Claude Code 2.1.x does not consistently turn
            # ANTHROPIC_AUTH_TOKEN into the Bearer header expected by Step.
            # Build the header inside the sandbox from OpenShell's opaque
            # provider placeholder; the gateway replaces only that placeholder
            # with the real credential at the TLS-terminating boundary.
            cmd = [
                "sh", "-lc",
                'export ANTHROPIC_CUSTOM_HEADERS="Authorization: Bearer '
                '$ANTHROPIC_AUTH_TOKEN"; exec claude "$@"',
                "agentd-claude-step",
            ] + cmd[1:]

    elif node.agent == "hermes":
        if node.model == "qwen-local":
            # The execution image has no Hermes CLI. Preserve the Hermes role
            # while using the Claude harness against the same local Qwen route.
            cmd = ["claude", "-p", desc,
                   "--output-format", "text",
                   "--max-turns", str(node.max_turns),
                   "--permission-mode", "bypassPermissions"]
            if node.persona:
                cmd += ["--append-system-prompt", f"You are a {node.persona}."]
        else:
            cmd = ["hermes", "chat", "-q", desc, "--yolo"]

    elif node.agent == "codex":
        if node.model == "qwen-local":
            cmd = ["/usr/local/bin/agent-codex", "exec", "--skip-git-repo-check", "--sandbox", "read-only", "--ephemeral",
                   "--color", "never", desc]
        else:
            cmd = ["codex", "exec", "--skip-git-repo-check", "--yolo", desc]

    elif node.agent == "opencode":
        if node.model == "qwen-local":
            cmd = ["/usr/local/bin/agent-opencode", "run", "--model",
                   "qwen-local/nvidia/Qwen3.6-35B-A3B-NVFP4", "--agent", "plan", desc]
        elif node.model == "stepfun":
            cmd = ["/usr/local/bin/agent-opencode", "run", "--model",
                   "stepfun/step-3.7-flash", "--agent", "plan", desc]
        else:
            cmd = ["opencode", "run", desc, "--model", f"openrouter/anthropic/{node.model}"]

    else:
        raise ValueError(f"Unknown agent: {node.agent}")

    # Wrap in OpenShell sandbox if enabled (per-node, --no-keep)
    if use_sandbox:
        os_cmd = ["openshell", "sandbox", "create",
                  "--from", "agentd-sandbox:latest",
                  "--no-keep"]
        policy_path = Path(
            os.environ.get(
                "AGENTD_OPENSHELL_POLICY",
                str(Path.home() / ".agentd" / "sandbox" / "policy.yaml"),
            )
        )
        if policy_path.is_file():
            # Provider policies cover hosted defaults only. The explicit
            # agentd policy is what permits the isolated worker harness to
            # reach the host-local vLLM endpoint while keeping external APIs
            # denied.
            os_cmd += ["--policy", str(policy_path)]
        provider_name = {
            "claude-code": {
                "qwen-local": "claude-code",
                "stepfun": "stepfun-claude",
            }.get(node.model),
            "codex": None if node.model == "qwen-local" else "codex",
            "hermes": "claude-code" if node.model == "qwen-local" else None,
            "opencode": None,
        }.get(node.agent)
        if provider_name:
            os_cmd += ["--provider", provider_name]
        # Inject auth from model_env as --env flags
        sandbox_env = node.metadata.get("sandbox_env", {})
        provider_managed_env = set()
        if node.agent == "claude-code" and node.model == "stepfun":
            # OpenShell stores the real Step credential in the dedicated
            # provider and injects an opaque ANTHROPIC_AUTH_TOKEN placeholder.
            # Passing either Anthropic credential explicitly would override
            # that placeholder or trigger Claude-provider auto-discovery.
            provider_managed_env = {
                "ANTHROPIC_API_KEY",
                "ANTHROPIC_AUTH_TOKEN",
            }
        for k, v in sandbox_env.items():
            if v and k not in provider_managed_env:  # Only inject non-empty values
                os_cmd += ["--env", f"{k}={v}"]
        os_cmd += ["--"]
        cmd = os_cmd + cmd

    return cmd


def _run_node(node: DAGNode, agent_env: Optional[Dict[str, str]] = None) -> str:
    """Execute one node synchronously. Returns result text or raises on error."""

    node.metadata["_last_failure_kind"] = "configuration_error"
    node.metadata.setdefault("primary_agent", node.agent)
    node.metadata["effective_agent"] = node.agent

    # Resolve model config before command construction so OpenShell receives the
    # same environment as host execution. Explicit per-agent values take precedence.
    from agentd_core import model_config_apply
    model_env = model_config_apply(node.model, workdir=node.workdir, instance_id=node.id)
    effective_env = dict(model_env)
    effective_env["AGENTD_MODEL"] = node.model
    if node.model == "qwen-local":
        effective_env.setdefault("VLLM_API_KEY", "local")
    if agent_env:
        effective_env.update(agent_env)
    if effective_env:
        node.metadata.setdefault("sandbox_env", {})
        node.metadata["sandbox_env"].update(effective_env)

    # Upload workdir files to sandbox before execution
    sandbox_id = node.metadata.get("sandbox_name")
    if sandbox_id and os.path.isdir(node.workdir):
        try:
            subprocess.run(
                ["openshell", "sandbox", "upload", sandbox_id, node.workdir, "/workspace/"],
                capture_output=True, text=True, timeout=30,
                stdin=subprocess.DEVNULL,
            )
        except Exception as e:
            logger.warning("DAG node %s: upload failed: %s", node.id, e)

    cmd = _make_run_command(node)
    node.metadata["_last_failure_kind"] = "execution_error"
    logger.info("DAG node %s [%s/%s]: %s", node.id, node.agent, node.model, " ".join(cmd[:8]) + "...")

    node.status = "running"
    node.attempts += 1
    node.started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _start = time.time()

    # Check circuit breaker
    breaker = get_breaker(node.agent)
    if not breaker.can_execute():
        node.error = f"Circuit breaker OPEN for {node.agent}"
        node.status = "failed"
        raise RuntimeError(node.error)

    # Start with parent environment
    env = os.environ.copy()
    env.update(effective_env)
    if effective_env:
        logger.info("DAG node %s: model '%s' applied (%d vars)", node.id, node.model, len(effective_env))

    try:
        result = subprocess.run(
            cmd,
            cwd=node.workdir,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            env=env,
            timeout=min(node.max_turns * 60, 1800),  # Cap at 30 min
        )
        node.elapsed_seconds = time.time() - _start
        if result.returncode == 0:
            node.result = result.stdout
            if node.output_schema:
                import jsonschema
                node.metadata["_last_failure_kind"] = "schema_error"
                schema = json.loads(node.output_schema)
                output_data = _extract_json_output(node.result or "", schema=schema)
                jsonschema.validate(output_data, schema)
                node.result = json.dumps(output_data, ensure_ascii=False, separators=(",", ":"))
                logger.info("DAG node %s: schema validation passed", node.id)
            node.error = None
            node.metadata.pop("_last_failure_kind", None)
            node.status = "completed"
            node.completed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

            # Download sandbox output to host
            sandbox_id = node.metadata.get("sandbox_name")
            if sandbox_id:
                try:
                    subprocess.run(
                        ["openshell", "sandbox", "download", sandbox_id, "/workspace/", node.workdir],
                        capture_output=True, text=True, timeout=30,
                        stdin=subprocess.DEVNULL,
                    )
                    logger.info("DAG node %s: downloaded sandbox output to %s", node.id, node.workdir)
                except Exception as e:
                    logger.warning("DAG node %s: download failed: %s", node.id, e)
            # Estimate cost: ~2K tokens per turn * turns used
            cost_per_1k = MODEL_COST_PER_1K.get(node.model, 0.003)
            est_tokens = node.max_turns * 2000  # rough: 2K per turn
            node.estimated_cost_usd = (est_tokens / 1000) * cost_per_1k
            breaker.record_success()

            # Evaluate condition if set (SAFE: no eval, only string matching)
            if node.condition:
                cond_result = _safe_eval_condition(node.condition, result)

                if cond_result:
                    logger.info("DAG node %s: condition PASSED → on_success=%s", node.id, node.on_success)
                    node.metadata["condition_result"] = "success"
                    node.metadata["route_to"] = node.on_success
                else:
                    logger.info("DAG node %s: condition FAILED → on_failure=%s", node.id, node.on_failure)
                    node.metadata["condition_result"] = "failure"
                    node.metadata["route_to"] = node.on_failure

            return result.stdout

        else:
            stderr_msg = result.stderr.strip() if result.stderr else ""
            stdout_msg = result.stdout.strip()[:200] if result.stdout else ""
            node.error = stderr_msg or stdout_msg or f"Exit code {result.returncode}"
            node.status = "failed"
            node.completed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            breaker.record_failure()
            raise RuntimeError(node.error)
    except subprocess.TimeoutExpired:
        node.error = f"Timeout after {node.max_turns * 60}s"
        node.metadata["_last_failure_kind"] = "timeout"
        node.status = "failed"
        breaker.record_failure()
        # TimeoutExpired stringifies the full argv. OpenShell argv contains
        # per-node --env credentials, so never allow that exception object to
        # escape into logs, DAG state, or the Product UI.
        raise RuntimeError(node.error) from None
    except Exception as exc:
        node.error = str(exc)
        node.status = "failed"
        breaker.record_failure()
        raise


def execute_dag(
    nodes: List[DAGNode],
    on_progress: Optional[Callable[[DAGState], None]] = None,
    group_id: Optional[str] = None,
    agent_env: Optional[Dict[str, Dict[str, str]]] = None,
    max_budget_usd: float = 0.0,
    resume: bool = True,
    sandbox_name: Optional[str] = None,
    sandbox_image: str = "agentd-sandbox:latest",
) -> DAGState:
    """Execute a task DAG with topological ordering, parallel waves, and durability.

    Args:
        nodes: All task nodes.
        on_progress: Called after each node/wave completes.
        group_id: Grouping key. Used for state persistence.
        agent_env: agent_name → {ENV_VAR: value} for auth injection.
        max_budget_usd: Max total cost in USD. 0 = no limit.
        resume: If True, attempt to resume from previously saved state.

    Returns:
        DAGState with final statuses and results.
    """
    # Build indexes
    node_map = {n.id: n for n in nodes}
    all_ids = set(node_map.keys())

    for n in nodes:
        for dep in n.depends_on:
            if dep not in all_ids:
                raise ValueError(f"Node '{n.id}' depends on unknown node '{dep}'")

    # Try to resume from durable store
    store = get_store()
    downstream: Dict[str, List[str]] = defaultdict(list)
    indegree: Dict[str, int] = {}
    saved_state = None

    if resume and group_id:
        saved_state = store.load_run(group_id, node_map)
        if saved_state:
            logger.info("DAG %s: resuming from saved state (wave %d, %d/%d completed)",
                       group_id, saved_state.wave,
                       len(saved_state.completed_nodes()), len(node_map))
            state = saved_state
            downstream = defaultdict(list)
            indegree = dict(state.indegree)
            # Rebuild downstream from dependencies
            for n in nodes:
                for dep in n.depends_on:
                    downstream[dep].append(n.id)
        else:
            for n in nodes:
                for dep in n.depends_on:
                    downstream[dep].append(n.id)
                indegree[n.id] = sum(1 for d in n.depends_on if d in all_ids)
            state = DAGState(nodes=node_map, edges=dict(downstream), indegree=indegree, group_id=group_id)
    else:
        for n in nodes:
            for dep in n.depends_on:
                downstream[dep].append(n.id)
            indegree[n.id] = sum(1 for d in n.depends_on if d in all_ids)
        state = DAGState(nodes=node_map, edges=dict(downstream), indegree=indegree, group_id=group_id)

    # Ready queue: nodes with indegree == 0 AND status == "pending"
    ready = deque(
        nid for nid, deg in indegree.items()
        if deg == 0 and node_map[nid].status == "pending"
    )
    if not ready and not saved_state:
        raise ValueError("DAG has no entry points (all nodes have dependencies)")

    # Sandbox: use pre-created sandbox if provided (caller creates it before execute_dag)
    if sandbox_name:
        for n in nodes:
            n.metadata["sandbox_name"] = sandbox_name
        sandbox_created = True  # Caller is responsible for creation and cleanup

    # Budget tracking
    total_cost_est = 0.0
    wave = state.wave

    while ready:
        wave += 1
        state.wave = wave
        wave_nodes = [node_map[nid] for nid in ready]
        ready.clear()

        # Dependencies are not merely scheduling edges: every downstream worker
        # receives the schema-validated reports produced by its direct upstreams.
        for node in wave_nodes:
            handoffs: Dict[str, Any] = {}
            for dependency_id in node.depends_on:
                dependency = node_map[dependency_id]
                if dependency.status != "completed" or not dependency.result:
                    continue
                try:
                    handoffs[dependency_id] = json.loads(dependency.result)
                except json.JSONDecodeError:
                    handoffs[dependency_id] = dependency.result[-4000:]
            if handoffs:
                encoded = json.dumps(handoffs, ensure_ascii=False)
                if len(encoded) > 12000:
                    raise ValueError(f"Upstream handoff payload for '{node.id}' exceeds 12000 characters")
                node.metadata["upstream_handoffs"] = handoffs

        logger.info("DAG wave %d: %d nodes (%s)", wave, len(wave_nodes),
                     ", ".join(n.id for n in wave_nodes))

        # Budget check
        if max_budget_usd > 0:
            spent = sum(n.estimated_cost_usd for n in node_map.values() if n.status == "completed")
            wave_cost_est = sum(
                MODEL_COST_PER_1K.get(n.model, 0.003) * n.max_turns * 2
                for n in wave_nodes
            )
            if spent + wave_cost_est > max_budget_usd:
                logger.warning("Budget cap reached: spent=%.4f, would spend ~%.4f, cap=%.4f",
                             spent, wave_cost_est, max_budget_usd)
                for node in wave_nodes:
                    node.status = "skipped"
                    node.error = f"Budget cap (${max_budget_usd}) would be exceeded"
                if on_progress:
                    on_progress(state)
                break

        # Approval gate: if any node requires approval, set status and notify
        for node in wave_nodes:
            if node.require_approval and node.status == "pending":
                node.status = "waiting_approval"
                logger.info("DAG node %s: waiting for human approval", node.id)
        waiting = [n for n in wave_nodes if n.status == "waiting_approval"]
        if waiting:
            if on_progress:
                on_progress(state)
            continue  # Don't execute — wait for approval

        # Parallel execution via threads
        threads = []
        for node in wave_nodes:
            if node.status != "pending":
                continue
            node_auth = agent_env.get(node.agent, {}) if agent_env else {}
            t = threading.Thread(target=_execute_with_retry, args=(node, node_auth))
            t.start()
            threads.append((node, t))

        for node, t in threads:
            t.join()

            # Dynamic task expansion (safe: JSON only, no eval)
            if node.status == "completed" and node.expand_tasks:
                try:
                    # expand_tasks must be a JSON array of task dicts
                    new_tasks = json.loads(node.expand_tasks)
                    if isinstance(new_tasks, list):
                        for i, task_dict in enumerate(new_tasks):
                            if not isinstance(task_dict, dict):
                                continue
                            new_id = f"{node.id}_expanded_{i}"
                            new_node = DAGNode(
                                id=new_id, description=task_dict.get("description", ""),
                                agent=task_dict.get("agent", node.agent),
                                model=task_dict.get("model", node.model),
                                depends_on=task_dict.get("depends_on", [node.id]),
                                workdir=node.workdir,
                            )
                            node_map[new_id] = new_node
                            downstream[node.id].append(new_id)
                            indegree[new_id] = 1
                            ready.append(new_id)
                            logger.info("DAG node %s: expanded → %s", node.id, new_id)
                except (json.JSONDecodeError, Exception) as e:
                    logger.warning("DAG node %s: expand_tasks parse error: %s", node.id, e)

            if node.status == "completed":
                route_to = node.metadata.get("route_to")
                if route_to and route_to in node_map:
                    target = node_map[route_to]
                    if target.status == "pending":
                        state.indegree[route_to] = max(0, state.indegree.get(route_to, 0) - 1)
                        if state.indegree[route_to] <= 0:
                            ready.append(route_to)
                else:
                    for downstream_id in downstream.get(node.id, []):
                        state.indegree[downstream_id] -= 1
                        if state.indegree[downstream_id] <= 0:
                            ready.append(downstream_id)

            elif node.status == "failed":
                # Run compensation if defined
                if node.compensate:
                    try:
                        logger.info("DAG node %s: running compensation: %s", node.id, node.compensate)
                        comp_cmd = node.compensate.split()
                        comp_result = subprocess.run(
                            comp_cmd, cwd=node.workdir,
                            capture_output=True, text=True, timeout=120,
                        )
                        node.metadata["compensation_result"] = comp_result.stdout[:500]
                    except Exception as e:
                        node.metadata["compensation_error"] = str(e)

                if node.loop_back_to and node.iteration < node.max_iterations:
                    back_to = node_map.get(node.loop_back_to)
                    if back_to and back_to.status in ("completed", "failed"):
                        logger.info("DAG node %s: review loop → restarting %s (%d/%d)",
                                    node.id, node.loop_back_to, node.iteration + 1, node.max_iterations)
                        back_to.status = "pending"
                        back_to.error = None
                        node.iteration += 1
                        node.status = "pending"
                        node.error = None
                        ready.append(node.loop_back_to)
                        continue
                _skip_downstream(node.id, downstream, node_map)

            # Persist state after each node (durability)
            if group_id:
                try:
                    store.save_run(state)
                except Exception as e:
                    logger.error("DAG persistence save failed: %s", e)

        if on_progress:
            on_progress(state)

    # Note: sandbox lifecycle (create/delete) is managed by the caller (MCP server/daemon).
    # execute_dag only uses the sandbox via sandbox_name parameter.

    # Final save
    if group_id:
        try:
            store.save_run(state)
        except Exception:
            pass

    return state


def _execute_with_retry(node: DAGNode, agent_env: Optional[Dict[str, str]] = None) -> None:
    """Run a node with retry logic and one declared, auditable harness fallback."""
    try:
        _apply_capability_route(node)
    except Exception as exc:
        node.status = "failed"
        node.error = str(exc)
        node.metadata["_last_failure_kind"] = "configuration_error"
        logger.error("DAG node %s capability routing failed: %s", node.id, exc)
        return
    last_error: Optional[Exception] = None
    for attempt in range(node.max_retries + 1):
        try:
            _run_node(node, agent_env)
            return
        except Exception as exc:
            last_error = exc
            if attempt < node.max_retries:
                logger.warning(
                    "DAG node %s failed (attempt %d/%d): %s",
                    node.id, attempt + 1, node.max_retries + 1, _safe_exception_message(exc),
                )
                time.sleep(2)  # Brief backoff before retry
            else:
                logger.error(
                    "DAG node %s failed after %d attempts: %s",
                    node.id, node.max_retries + 1, _safe_exception_message(exc),
                )
    failure_kind = str(node.metadata.get("_last_failure_kind") or "execution_error")
    if _apply_declared_fallback(node, failure_kind):
        try:
            # Do not pass the primary harness's explicit environment to the
            # fallback. Model credentials are resolved independently by AgentD.
            _run_node(node, None)
            return
        except Exception as exc:
            last_error = exc
            logger.error(
                "DAG node %s fallback %s failed after %s: %s",
                node.id, node.agent, failure_kind, _safe_exception_message(exc),
            )
    # Command construction and sandbox preparation happen before _run_node
    # marks a node running. Ensure such failures cannot remain pending while
    # execute_dag incorrectly reports a terminal run.
    node.status = "failed"
    node.error = _safe_exception_message(last_error or RuntimeError("worker failed"))
    node.completed_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _extract_json_output(output: str, *, schema: Optional[Dict[str, Any]] = None) -> Any:
    """Extract a worker's final JSON object while tolerating CLI transport text."""
    stripped = output.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    objects: List[tuple[int, int, Any]] = []
    for index, character in enumerate(stripped):
        if character not in "[{":
            continue
        try:
            value, consumed = decoder.raw_decode(stripped[index:])
            objects.append((index + consumed, consumed, value))
        except (json.JSONDecodeError, ValueError):
            continue
    objects.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if schema:
        import jsonschema
        for _, _, value in objects:
            try:
                jsonschema.validate(value, schema)
                return value
            except jsonschema.ValidationError:
                continue
    if objects:
        return objects[0][2]
    raise ValueError("worker output does not contain a terminal JSON object")


def _safe_eval_condition(condition: str, result: subprocess.CompletedProcess) -> bool:
    """Safely evaluate a condition string WITHOUT using Python eval().

    Supports these patterns (case-insensitive):
      - "'TEXT' in stdout"      — check if text is in stdout
      - "'TEXT' not in stdout"  — check if text is NOT in stdout
      - "returncode == N"       — check exit code
      - "returncode != N"       — check exit code not equal
    """
    cond = condition.strip()
    stdout = (result.stdout or "").strip()
    returncode = result.returncode

    # "'TEXT' in stdout"
    import re as _re
    match = _re.match(r"^'([^']*)'\s+in\s+stdout$", cond, _re.IGNORECASE)
    if match:
        return match.group(1) in stdout

    # "'TEXT' not in stdout"
    match = _re.match(r"^'([^']*)'\s+not\s+in\s+stdout$", cond, _re.IGNORECASE)
    if match:
        return match.group(1) not in stdout

    # "returncode == N"
    match = _re.match(r"^returncode\s*==\s*(-?\d+)$", cond)
    if match:
        return returncode == int(match.group(1))

    # "returncode != N"
    match = _re.match(r"^returncode\s*!=\s*(-?\d+)$", cond)
    if match:
        return returncode != int(match.group(1))

    # Fallback: treat as plain string, check if it's in stdout
    logger.warning("DAG condition using fallback substring match: %s", cond[:80])
    return cond in stdout


def approve_node(dag_id: str, node_id: str, node_map: Optional[Dict[str, DAGNode]] = None) -> bool:
    """Approve a node waiting for human approval. Updates BOTH database AND memory state."""
    store = get_store()
    node_data = store._db.execute(
        "SELECT * FROM dag_nodes WHERE dag_id=? AND node_id=?", (dag_id, node_id)
    ).fetchone()
    if node_data and node_data["status"] == "waiting_approval":
        store._db.execute(
            "UPDATE dag_nodes SET status='pending' WHERE dag_id=? AND node_id=?",
            (dag_id, node_id)
        )
        store._db.commit()
        # Also update in-memory state so the execution loop sees it
        if node_map and node_id in node_map:
            node_map[node_id].status = "pending"
        return True
    return False


def _skip_downstream(node_id: str, downstream: Dict[str, List[str]], node_map: Dict[str, DAGNode]) -> None:
    """Recursively mark all downstream nodes as skipped when an upstream fails."""
    queue = deque(downstream.get(node_id, []))
    while queue:
        nid = queue.popleft()
        node = node_map[nid]
        if node.status != "pending":
            continue
        node.status = "skipped"
        node.error = f"Skipped: upstream dependency '{node_id}' failed"
        queue.extend(downstream.get(nid, []))


# ── domain-specific helpers ────────────────────────────────────────────

def dag_from_task_list(
    tasks: List[Dict[str, Any]],
    default_agent: str = "claude-code",
    default_model: str = "sonnet",
    workdir: str = ".",
) -> List[DAGNode]:
    """Convert a list of task dictionaries into DAGNodes.

    Each dict should have:
      - id: str (required)
      - description: str (required)
      - depends_on: List[str] (optional)
      - agent: str (optional, default 'claude-code')
      - model: str (optional, default 'sonnet')
      - persona: str (optional)
    """
    nodes = []
    for t in tasks:
        nodes.append(DAGNode(
            id=t["id"],
            description=t["description"],
            agent=t.get("agent", default_agent),
            model=t.get("model", default_model),
            persona=t.get("persona"),
            depends_on=t.get("depends_on", []),
            workdir=workdir,
            max_turns=t.get("max_turns", 50),
            max_retries=t.get("max_retries", 1),
            output_schema=t.get("output_schema"),
            metadata=dict(t.get("metadata") or {}),
        ))
    return nodes


def dag_from_plan(plan_text: str, **defaults) -> List[DAGNode]:
    """Parse a task plan from structured text.

    Supports two formats:

    Single-line (each task on one line):
      t1: "description" agent: claude-code model: opus depends_on: [t0]

    Multi-line (fields can span lines; tasks separated by blank lines):
      t1: "description"
      agent: claude-code
      model: opus
      depends_on: [t0]
    """
    # Try JSON first
    plan_text_stripped = plan_text.strip()
    if plan_text_stripped.startswith("{"):
        try:
            data = json.loads(plan_text_stripped)
            tasks = data.get("tasks", [data] if isinstance(data, dict) else data)
            if isinstance(tasks, list):
                nodes = []
                for t in tasks:
                    kwargs = {**defaults, **t}
                    nodes.append(DAGNode(**{k: v for k, v in kwargs.items()
                                           if k in DAGNode.__dataclass_fields__}))
                return nodes
        except json.JSONDecodeError:
            pass

    # Split whenever a new task definition starts. This supports consecutive
    # single-line tasks as well as multi-line fields with or without blank lines.
    nodes = []
    blocks: List[List[str]] = []
    current: List[str] = []
    task_start = re.compile(r'^\S+:\s*"')
    for raw_line in plan_text_stripped.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if task_start.match(line):
            if current:
                blocks.append(current)
            current = [line]
        elif current:
            current.append(line)
    if current:
        blocks.append(current)

    for block_lines in blocks:
        node = _parse_task_block("\n".join(block_lines), defaults)
        if node:
            nodes.append(node)

    return nodes


def _parse_task_block(block_text: str, defaults: Dict[str, Any]) -> Optional[DAGNode]:
    """Parse a multi-line task block."""
    # First line must have id and description
    first_match = re.match(r'^(\S+):\s*"(.*?)"\s*(.*)', block_text.split("\n")[0])
    if not first_match:
        return None

    task_id, description, first_rest = first_match.groups()
    # Combine all remaining lines for key:value parsing
    rest_lines = block_text[block_text.index("\n") + 1:] if "\n" in block_text else ""
    rest = first_rest + " " + rest_lines.replace("\n", " ")

    return _build_node(task_id, description, rest, defaults)


def _parse_task_line(line: str, defaults: Dict[str, Any]) -> Optional[DAGNode]:
    """Parse a single-line task definition."""
    match = re.match(r'^(\S+):\s*"(.*?)"\s*(.*)', line)
    if not match:
        return None
    task_id, description, rest = match.groups()
    return _build_node(task_id, description, rest, defaults)


def _build_node(task_id: str, description: str, rest: str, defaults: Dict[str, Any]) -> DAGNode:
    """Build a DAGNode from parsed task fields."""
    kwargs: Dict[str, Any] = {"id": task_id, "description": description}
    kwargs.update(defaults)

    # depends_on: [a, b]
    dep_match = re.search(r'depends_on:\s*\[([^\]]*)\]', rest)
    if dep_match:
        deps = [d.strip() for d in dep_match.group(1).split(",") if d.strip()]
        kwargs["depends_on"] = deps

    for field, pattern in [
        ("agent", r'agent:\s*(\S+)'),
        ("model", r'model:\s*(\S+)'),
        ("persona", r'persona:\s*(\S+)'),
        ("on_success", r'on_success:\s*(\S+)'),
        ("on_failure", r'on_failure:\s*(\S+)'),
        ("loop_back_to", r'loop_back_to:\s*(\S+)'),
    ]:
        m = re.search(pattern, rest)
        if m:
            kwargs[field] = m.group(1)

    for int_field, int_pattern in [
        ("max_turns", r'max_turns:\s*(\d+)'),
        ("max_retries", r'max_retries:\s*(\d+)'),
        ("max_iterations", r'max_iterations:\s*(\d+)'),
    ]:
        m = re.search(int_pattern, rest)
        if m:
            kwargs[int_field] = int(m.group(1))

    for float_field, float_pattern in [
        ("estimated_cost_usd", r'estimated_cost_usd:\s*([\d.]+)'),
    ]:
        m = re.search(float_pattern, rest)
        if m:
            kwargs[float_field] = float(m.group(1))

    for quoted_field, quoted_pattern in [
        ("condition", r'condition:\s*"([^"]*)"'),
        ("compensate", r'compensate:\s*"([^"]*)"'),
        ("expand_tasks", r'expand_tasks:\s*"([^"]*)"'),
    ]:
        m = re.search(quoted_pattern, rest)
        if m:
            kwargs[quoted_field] = m.group(1)

    for bool_field in ["require_approval"]:
        if f'{bool_field}:' in rest:
            kwargs[bool_field] = True

    # output_schema: JSON block
    schema_match = re.search(r'output_schema:\s*(\{[^}]+\})', rest)
    if schema_match:
        kwargs["output_schema"] = schema_match.group(1)

    return DAGNode(**{k: v for k, v in kwargs.items()
                      if k in DAGNode.__dataclass_fields__})
