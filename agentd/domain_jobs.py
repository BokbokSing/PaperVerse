"""Deterministic ToolJob control plane for isolated model providers."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import sqlite3
import threading
import time
import urllib.error
import urllib.request
import re
from pathlib import Path
from typing import Any


TERMINAL = {"succeeded", "failed", "cancelled", "timed_out"}

# Compatibility aliases accepted at the agent-facing ToolJob boundary. Providers
# still receive only the canonical contract fields, so retries and request hashes
# remain deterministic even when an LLM uses a common shorthand.
INPUT_ALIASES: dict[str, dict[str, str]] = {
    "abstract.plan": {"mesh": "source_mesh"},
}


class DomainJobError(RuntimeError):
    pass


class DomainJobController:
    def __init__(self, home: Path | None = None, registry_path: Path | None = None):
        self.home = (home or Path(os.environ.get("AGENTD_HOME", "~/.agentd"))).expanduser().resolve()
        self.registry_path = (registry_path or Path(
            os.environ.get("AGENTD_PROVIDER_REGISTRY", self.home / "providers.json")
        )).expanduser().resolve()
        self.db_path = Path(os.environ.get("AGENTD_DOMAIN_DB", self.home / "domain_jobs.db")).expanduser().resolve()
        self.artifact_cache_root = Path(
            os.environ.get("AGENTD_ARTIFACT_CACHE_ROOT", self.home / "artifact-cache")
        ).expanduser().resolve()
        self.artifact_cache_root.mkdir(parents=True, exist_ok=True)
        self.gpu_total_gb = float(os.environ.get("AGENTD_GPU_TOTAL_GB", "128"))
        self.gpu_reserve_gb = float(os.environ.get("AGENTD_GPU_RESERVE_GB", "48"))
        if self.gpu_total_gb <= 0 or not 0 <= self.gpu_reserve_gb < self.gpu_total_gb:
            raise DomainJobError("invalid DGX GPU memory budget")
        self._lock = threading.RLock()
        self._providers = self._load_registry()
        self._open()

    def _open(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS tool_jobs (
                  job_id TEXT PRIMARY KEY,
                  idempotency_key TEXT UNIQUE,
                  request_sha256 TEXT NOT NULL,
                  provider_id TEXT NOT NULL,
                  remote_job_id TEXT NOT NULL,
                  tool TEXT NOT NULL,
                  tool_version TEXT NOT NULL,
                  status TEXT NOT NULL,
                  dag_id TEXT,
                  dag_node_id TEXT,
                  deadline_at REAL NOT NULL,
                  request_json TEXT NOT NULL,
                  response_json TEXT NOT NULL,
                  created_at REAL NOT NULL,
                  updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS artifacts (
                  artifact_id TEXT PRIMARY KEY,
                  job_id TEXT NOT NULL,
                  provider_id TEXT NOT NULL,
                  sha256 TEXT NOT NULL,
                  metadata_json TEXT NOT NULL,
                  FOREIGN KEY(job_id) REFERENCES tool_jobs(job_id)
                );
                CREATE TABLE IF NOT EXISTS execution_dags (
                  dag_id TEXT PRIMARY KEY,
                  plan_id TEXT NOT NULL,
                  plan_sha256 TEXT NOT NULL,
                  request_sha256 TEXT NOT NULL,
                  status TEXT NOT NULL,
                  attempt INTEGER NOT NULL,
                  context_json TEXT NOT NULL,
                  output_contracts_json TEXT NOT NULL,
                  failure_policy_json TEXT NOT NULL,
                  cancel_requested INTEGER NOT NULL DEFAULT 0,
                  error_json TEXT,
                  created_at REAL NOT NULL,
                  updated_at REAL NOT NULL,
                  finished_at REAL
                );
                CREATE TABLE IF NOT EXISTS execution_nodes (
                  dag_id TEXT NOT NULL,
                  node_id TEXT NOT NULL,
                  tool TEXT NOT NULL,
                  tool_version TEXT NOT NULL,
                  depends_on_json TEXT NOT NULL,
                  inputs_json TEXT NOT NULL,
                  parameters_json TEXT NOT NULL,
                  status TEXT NOT NULL,
                  job_id TEXT,
                  attempts INTEGER NOT NULL DEFAULT 0,
                  reused INTEGER NOT NULL DEFAULT 0,
                  diagnostics_json TEXT NOT NULL DEFAULT '[]',
                  created_at REAL NOT NULL,
                  updated_at REAL NOT NULL,
                  PRIMARY KEY(dag_id, node_id),
                  FOREIGN KEY(dag_id) REFERENCES execution_dags(dag_id)
                );
                CREATE TABLE IF NOT EXISTS execution_dag_revisions (
                  dag_id TEXT NOT NULL,
                  revision INTEGER NOT NULL,
                  plan_id TEXT NOT NULL,
                  plan_sha256 TEXT NOT NULL,
                  plan_json TEXT NOT NULL,
                  nodes_snapshot_json TEXT NOT NULL,
                  reason TEXT NOT NULL,
                  created_at REAL NOT NULL,
                  PRIMARY KEY(dag_id, revision)
                );
                CREATE TABLE IF NOT EXISTS resource_leases (
                  resource_key TEXT PRIMARY KEY,
                  dag_id TEXT NOT NULL,
                  node_id TEXT NOT NULL,
                  job_id TEXT,
                  acquired_at REAL NOT NULL,
                  expires_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS gpu_memory_leases (
                  lease_id TEXT PRIMARY KEY,
                  resource_key TEXT NOT NULL,
                  memory_gb REAL NOT NULL,
                  dag_id TEXT NOT NULL,
                  node_id TEXT NOT NULL,
                  job_id TEXT,
                  acquired_at REAL NOT NULL,
                  expires_at REAL NOT NULL,
                  UNIQUE(resource_key, dag_id, node_id)
                );
                CREATE TABLE IF NOT EXISTS artifact_retention (
                  artifact_id TEXT PRIMARY KEY,
                  policy TEXT NOT NULL,
                  retain_until REAL NOT NULL,
                  legal_hold INTEGER NOT NULL DEFAULT 0,
                  created_at REAL NOT NULL,
                  updated_at REAL NOT NULL,
                  FOREIGN KEY(artifact_id) REFERENCES artifacts(artifact_id)
                );
                CREATE TABLE IF NOT EXISTS artifact_cleanup (
                  artifact_id TEXT PRIMARY KEY,
                  state TEXT NOT NULL,
                  marked_at REAL NOT NULL,
                  grace_until REAL NOT NULL,
                  verified_at REAL,
                  deleted_at REAL,
                  reason TEXT NOT NULL,
                  error TEXT,
                  FOREIGN KEY(artifact_id) REFERENCES artifacts(artifact_id)
                );
                """
            )
            now = time.time()
            missing = db.execute(
                "SELECT a.artifact_id, a.metadata_json FROM artifacts a "
                "LEFT JOIN artifact_retention r ON r.artifact_id=a.artifact_id "
                "WHERE r.artifact_id IS NULL"
            ).fetchall()
            for artifact_id, metadata_json in missing:
                policy, days = _retention_policy(json.loads(metadata_json))
                db.execute(
                    "INSERT INTO artifact_retention VALUES (?,?,?,?,?,?)",
                    (artifact_id, policy, now + days * 86400, 0, now, now),
                )
        self._dag_threads: dict[str, threading.Thread] = {}
        self._recover_execution_dags()

    def submit_dag(self, request: dict[str, Any]) -> dict[str, Any]:
        """Persist and execute a deterministic ToolJob DAG.

        The caller supplies a validated immutable plan.  agentd owns every
        mutable execution transition after this boundary.
        """
        dag_id = str(request.get("dag_id") or "").strip()
        plan = request.get("plan")
        if not dag_id or not isinstance(plan, dict):
            raise DomainJobError("dag_id and plan are required")
        if str(plan.get("run_id") or "") != dag_id:
            raise DomainJobError("plan run_id must match dag_id")
        nodes = plan.get("nodes")
        if not isinstance(nodes, list) or not nodes:
            raise DomainJobError("plan nodes must be a non-empty array")
        canonical_plan = json.dumps(plan, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        plan_sha256 = hashlib.sha256(canonical_plan.encode("utf-8")).hexdigest()
        expected_sha256 = str(request.get("plan_sha256") or "")
        if expected_sha256 and expected_sha256 != plan_sha256:
            raise DomainJobError("plan_sha256 verification failed")
        request_projection = {
            "dag_id": dag_id,
            "plan_sha256": plan_sha256,
            "context": request.get("context") or {},
            "output_contracts": request.get("output_contracts") or {},
            "parameter_overlays": request.get("parameter_overlays") or {},
        }
        request_sha256 = hashlib.sha256(
            json.dumps(request_projection, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        node_ids: set[str] = set()
        for raw in nodes:
            if not isinstance(raw, dict):
                raise DomainJobError("plan node must be an object")
            node_id = str(raw.get("id") or "")
            if not node_id or node_id in node_ids:
                raise DomainJobError(f"invalid or duplicate plan node: {node_id!r}")
            dependencies = raw.get("depends_on") or []
            if not isinstance(dependencies, list) or any(str(item) not in node_ids for item in dependencies):
                raise DomainJobError(f"node dependencies must reference earlier nodes: {node_id}")
            node_ids.add(node_id)
        now = time.time()
        with self._lock, sqlite3.connect(self.db_path) as db:
            existing = db.execute(
                "SELECT plan_sha256, request_sha256, status, attempt FROM execution_dags WHERE dag_id=?", (dag_id,)
            ).fetchone()
            changed_request = bool(existing and (existing[0] != plan_sha256 or existing[1] != request_sha256))
            is_revision = bool(changed_request and request.get("allow_plan_revision") is True)
            if changed_request and not is_revision:
                raise DomainJobError("dag_id was already used with a different immutable plan or context")
            if is_revision:
                if existing[2] not in TERMINAL | {"completed"}:
                    raise DomainJobError("a running DAG cannot be revised")
                if str(request.get("base_plan_sha256") or "") != str(existing[0]):
                    raise DomainJobError("DAG revision base_plan_sha256 is stale")
                revision = int(request.get("revision") or 0)
                current_revision = int(db.execute(
                    "SELECT COALESCE(MAX(revision),1) FROM execution_dag_revisions WHERE dag_id=?", (dag_id,)
                ).fetchone()[0])
                if revision != current_revision + 1:
                    raise DomainJobError("DAG revision number is not monotonic")
            attempt = int(existing[3]) + 1 if existing else 1
            if existing and existing[2] in {"queued", "running", "cancelling"}:
                return self.dag_status(dag_id, refresh=True)
            if existing:
                if is_revision:
                    db.execute(
                        "UPDATE execution_dags SET plan_id=?, plan_sha256=?, request_sha256=?, status='queued', "
                        "attempt=?, context_json=?, output_contracts_json=?, failure_policy_json=?, cancel_requested=0, "
                        "error_json=NULL, updated_at=?, finished_at=NULL WHERE dag_id=?",
                        (
                            str(plan.get("plan_id") or dag_id), plan_sha256, request_sha256, attempt,
                            json.dumps(request.get("context") or {}, ensure_ascii=False),
                            json.dumps(request.get("output_contracts") or {}, ensure_ascii=False),
                            json.dumps(plan.get("failure_policy") or {}, ensure_ascii=False), now, dag_id,
                        ),
                    )
                else:
                    db.execute(
                        "UPDATE execution_dags SET status='queued', attempt=?, cancel_requested=0, error_json=NULL, updated_at=?, finished_at=NULL WHERE dag_id=?",
                        (attempt, now, dag_id),
                    )
            else:
                db.execute(
                    "INSERT INTO execution_dags VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        dag_id, str(plan.get("plan_id") or dag_id), plan_sha256, request_sha256,
                        "queued", attempt, json.dumps(request.get("context") or {}, ensure_ascii=False),
                        json.dumps(request.get("output_contracts") or {}, ensure_ascii=False),
                        json.dumps(plan.get("failure_policy") or {}, ensure_ascii=False), 0, None, now, now, None,
                    ),
                )
            prior_rows = db.execute(
                "SELECT node_id,tool,tool_version,depends_on_json,inputs_json,parameters_json,status,job_id "
                "FROM execution_nodes WHERE dag_id=?", (dag_id,),
            ).fetchall()
            prior_by_id = {str(row[0]): row for row in prior_rows}
            revision_number = int(request.get("revision") or 1)
            db.execute(
                "INSERT OR IGNORE INTO execution_dag_revisions VALUES (?,?,?,?,?,?,?,?)",
                (
                    dag_id, revision_number, str(plan.get("plan_id") or dag_id), plan_sha256,
                    canonical_plan,
                    json.dumps([dict(zip(
                        ("node_id","tool","tool_version","depends_on_json","inputs_json","parameters_json","status","job_id"), row
                    )) for row in prior_rows], ensure_ascii=False),
                    str(request.get("revision_reason") or ("initial plan" if revision_number == 1 else "agentic repair")),
                    now,
                ),
            )
            reuse = bool((plan.get("failure_policy") or {}).get("reuse_succeeded_nodes", True))
            parameter_overlays = request.get("parameter_overlays") or {}
            dirty = {str(value) for value in request.get("rerun_nodes") or []}
            desired_by_id: dict[str, tuple[str, str, str, str, str]] = {}
            for raw in nodes:
                node_id = str(raw["id"])
                desired = (
                    str(raw.get("tool") or ""), str(raw.get("tool_version") or "1.0.0"),
                    json.dumps(raw.get("depends_on") or []),
                    json.dumps(raw.get("inputs") or {}, ensure_ascii=False, sort_keys=True),
                    json.dumps(parameter_overlays.get(node_id, raw.get("parameters") or {}), ensure_ascii=False, sort_keys=True),
                )
                desired_by_id[node_id] = desired
                prior = prior_by_id.get(node_id)
                if prior and desired != (
                    str(prior[1]), str(prior[2]), str(prior[3]),
                    json.dumps(json.loads(prior[4]), ensure_ascii=False, sort_keys=True),
                    json.dumps(json.loads(prior[5]), ensure_ascii=False, sort_keys=True),
                ):
                    dirty.add(node_id)
            progress = True
            while progress:
                progress = False
                for raw in nodes:
                    node_id = str(raw["id"])
                    if node_id not in dirty and any(str(dep) in dirty for dep in raw.get("depends_on") or []):
                        dirty.add(node_id)
                        progress = True
            if is_revision:
                db.execute("DELETE FROM execution_nodes WHERE dag_id=?", (dag_id,))
            for raw in nodes:
                node_id = str(raw["id"])
                prior = prior_by_id.get(node_id)
                keep = bool(prior and prior[6] == "succeeded" and prior[7] and reuse and node_id not in dirty)
                db.execute(
                    "INSERT OR REPLACE INTO execution_nodes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        dag_id, node_id, str(raw.get("tool") or ""), str(raw.get("tool_version") or "1.0.0"),
                        json.dumps(raw.get("depends_on") or []), json.dumps(raw.get("inputs") or {}, ensure_ascii=False),
                        json.dumps(parameter_overlays.get(node_id, raw.get("parameters") or {}), ensure_ascii=False), "succeeded" if keep else "pending",
                        prior[7] if keep else None, 0, 1 if keep else 0, "[]", now, now,
                    ),
                )
        self._start_dag_thread(dag_id)
        return self.dag_status(dag_id, refresh=False)

    def dag_status(self, dag_id: str, refresh: bool = True) -> dict[str, Any]:
        if refresh:
            self._refresh_running_dag_node(dag_id)
        with sqlite3.connect(self.db_path) as db:
            db.row_factory = sqlite3.Row
            dag_row = db.execute("SELECT * FROM execution_dags WHERE dag_id=?", (dag_id,)).fetchone()
            node_rows = db.execute(
                "SELECT * FROM execution_nodes WHERE dag_id=? ORDER BY created_at, rowid", (dag_id,)
            ).fetchall()
            leases = db.execute(
                "SELECT * FROM resource_leases WHERE dag_id=? ORDER BY acquired_at", (dag_id,)
            ).fetchall()
            gpu_leases = db.execute(
                "SELECT * FROM gpu_memory_leases WHERE dag_id=? ORDER BY acquired_at", (dag_id,)
            ).fetchall()
            revisions = db.execute(
                "SELECT revision,plan_id,plan_sha256,reason,created_at FROM execution_dag_revisions "
                "WHERE dag_id=? ORDER BY revision", (dag_id,)
            ).fetchall()
        if not dag_row:
            raise DomainJobError(f"Execution DAG not found: {dag_id}")
        nodes = []
        for row in node_rows:
            item = dict(row)
            item["depends_on"] = json.loads(item.pop("depends_on_json"))
            item["inputs"] = json.loads(item.pop("inputs_json"))
            item["parameters"] = json.loads(item.pop("parameters_json"))
            item["diagnostics"] = json.loads(item.pop("diagnostics_json"))
            item["reused"] = bool(item["reused"])
            job_id = str(item.get("job_id") or "")
            if job_id:
                try:
                    job = self.status(job_id, refresh=False)
                    item["progress"] = job.get("progress")
                    item["progress_detail"] = job.get("progress_detail") or {}
                    item["artifacts"] = job.get("artifacts") or []
                    item["error"] = job.get("error")
                except DomainJobError:
                    pass
            nodes.append(item)
        dag = dict(dag_row)
        dag["schema_version"] = "1.0"
        dag["execution_authority"] = "agentd"
        dag["trace_id"] = dag_id
        dag["cancel_requested"] = bool(dag["cancel_requested"])
        dag["error"] = json.loads(dag.pop("error_json")) if dag.get("error_json") else None
        dag.pop("context_json", None)
        dag.pop("output_contracts_json", None)
        dag.pop("failure_policy_json", None)
        dag["nodes"] = nodes
        dag["resource_leases"] = [dict(row) for row in leases] + [dict(row) for row in gpu_leases]
        dag["gpu_memory"] = self.gpu_memory_status()
        dag["revisions"] = [dict(row) for row in revisions]
        dag["revision"] = int(revisions[-1]["revision"]) if revisions else 1
        return dag

    def cancel_dag(self, dag_id: str) -> dict[str, Any]:
        with self._lock, sqlite3.connect(self.db_path) as db:
            found = db.execute("SELECT status FROM execution_dags WHERE dag_id=?", (dag_id,)).fetchone()
            if not found:
                raise DomainJobError(f"Execution DAG not found: {dag_id}")
            if found[0] not in TERMINAL | {"completed"}:
                db.execute(
                    "UPDATE execution_dags SET status='cancelling', cancel_requested=1, updated_at=? WHERE dag_id=?",
                    (time.time(), dag_id),
                )
            running = db.execute(
                "SELECT job_id FROM execution_nodes WHERE dag_id=? AND status IN ('submitting','queued','running') AND job_id IS NOT NULL",
                (dag_id,),
            ).fetchall()
        for row in running:
            try:
                self.cancel(str(row[0]))
            except DomainJobError:
                pass
        return self.dag_status(dag_id, refresh=True)

    def _recover_execution_dags(self) -> None:
        with sqlite3.connect(self.db_path) as db:
            rows = db.execute(
                "SELECT dag_id FROM execution_dags WHERE status IN ('queued','running','cancelling')"
            ).fetchall()
        for row in rows:
            self._start_dag_thread(str(row[0]))

    def _start_dag_thread(self, dag_id: str) -> None:
        with self._lock:
            current = self._dag_threads.get(dag_id)
            if current and current.is_alive():
                return
            thread = threading.Thread(target=self._run_dag, args=(dag_id,), daemon=True, name=f"agentd-domain-dag-{dag_id}")
            self._dag_threads[dag_id] = thread
            thread.start()

    def _run_dag(self, dag_id: str) -> None:
        try:
            self._update_dag(dag_id, status="running")
            while True:
                record = self._dag_record(dag_id)
                if record["cancel_requested"]:
                    self._cancel_pending_nodes(dag_id)
                    self._update_dag(dag_id, status="cancelled", finished=True)
                    return
                nodes = self._dag_nodes(dag_id)
                if all(node["status"] == "succeeded" for node in nodes):
                    self._update_dag(dag_id, status="completed", finished=True)
                    return
                failed = next((node for node in nodes if node["status"] in {"failed", "timed_out", "cancelled"}), None)
                if failed:
                    policy = json.loads(record["failure_policy_json"])
                    maximum = max(1, int(policy.get("max_attempts_per_node") or 1))
                    if failed["status"] != "cancelled" and int(failed["attempts"]) < maximum:
                        self._update_node(
                            dag_id, failed["node_id"], status="pending", job_id=None,
                            diagnostics=[f"agentd retry scheduled after {failed['status']}"],
                        )
                        continue
                    self._update_dag(
                        dag_id, status="failed", error={"code": "tool_job_failed", "node_id": failed["node_id"], "message": "; ".join(failed["diagnostics"])}, finished=True
                    )
                    return
                active = next(
                    (node for node in nodes if node["status"] in {"submitting", "queued", "running"} and node.get("job_id")),
                    None,
                )
                if active:
                    job = self.status(str(active["job_id"]), refresh=True)
                    status = str(job.get("status") or active["status"])
                    diagnostics = active["diagnostics"]
                    if status in TERMINAL and isinstance(job.get("error"), dict):
                        diagnostics = [f"{job['error'].get('code') or 'tool_failed'}: {job['error'].get('message') or ''}".strip()]
                    self._update_node(dag_id, active["node_id"], status=status, diagnostics=diagnostics)
                    if status in TERMINAL:
                        self._release_node_leases(dag_id, active["node_id"])
                    time.sleep(0.2)
                    continue
                runnable = next(
                    (
                        node for node in nodes if node["status"] == "pending"
                        and all(self._node_status(dag_id, dependency) == "succeeded" for dependency in node["depends_on"])
                    ),
                    None,
                )
                if not runnable:
                    time.sleep(0.2)
                    continue
                self._execute_dag_node(dag_id, runnable)
        except Exception as exc:
            cancelled = False
            try:
                cancelled = bool(self._dag_record(dag_id)["cancel_requested"])
            except DomainJobError:
                pass
            if cancelled:
                self._cancel_pending_nodes(dag_id)
                self._update_dag(dag_id, status="cancelled", finished=True)
            else:
                self._update_dag(
                    dag_id, status="failed", error={"code": type(exc).__name__, "message": str(exc)}, finished=True
                )
        finally:
            with self._lock:
                self._dag_threads.pop(dag_id, None)

    def _execute_dag_node(self, dag_id: str, node: dict[str, Any]) -> None:
        node_id = node["node_id"]
        dag = self._dag_record(dag_id)
        inputs = self._bind_dag_inputs(dag_id, node["inputs"], json.loads(dag["context_json"]), json.loads(dag["output_contracts_json"]))
        provider = self._resolve_provider(node["tool"], node["tool_version"], None)
        declared_tool = next(
            (item for item in provider.get("tools") or [] if item.get("name") == node["tool"]), {}
        )
        lease_key = str(
            declared_tool.get("resource_key") or provider.get("resource_key") or f"provider:{provider['provider_id']}"
        )
        memory_gb = float(declared_tool.get("gpu_memory_gb") or provider.get("gpu_memory_gb") or 0.0)
        self._acquire_resource_lease(lease_key, dag_id, node_id, ttl=21600.0, memory_gb=memory_gb)
        try:
            attempts = int(node["attempts"]) + 1
            self._update_node(dag_id, node_id, status="submitting", attempts=attempts)
            job = self.submit({
                "schema_version": "1.0",
                "tool": node["tool"],
                "tool_version": node["tool_version"],
                # Node attempts restart at one whenever a terminal DAG is
                # submitted again. Include the persisted DAG attempt so a
                # rerun cannot alias a failed ToolJob from the prior pass.
                "client_request_id": f"{dag_id}:agentd-dag:{node_id}:{dag['attempt']}:{attempts}",
                "idempotency_key": (
                    f"{dag_id}:agentd-dag:{dag['plan_sha256'][:12]}:"
                    f"{node_id}:{dag['attempt']}:{attempts}"
                ),
                "dag_id": dag_id,
                "dag_node_id": node_id,
                "inputs": inputs,
                "parameters": node["parameters"],
                "timeout_seconds": 21600,
            })
            job_id = str(job["job_id"])
            self._update_node(dag_id, node_id, status=str(job.get("status") or "queued"), job_id=job_id)
            while True:
                if self._dag_record(dag_id)["cancel_requested"]:
                    job = self.cancel(job_id)
                else:
                    job = self.status(job_id, refresh=True)
                status = str(job.get("status") or "failed")
                self._update_node(dag_id, node_id, status=status)
                if status in TERMINAL:
                    diagnostics = []
                    if isinstance(job.get("error"), dict):
                        diagnostics.append(f"{job['error'].get('code') or 'tool_failed'}: {job['error'].get('message') or ''}".strip())
                    self._update_node(dag_id, node_id, status=status, diagnostics=diagnostics)
                    return
                time.sleep(0.5)
        finally:
            self._release_resource_lease(lease_key, dag_id, node_id)

    def _bind_dag_inputs(self, dag_id: str, value: Any, context: dict[str, Any], contracts: dict[str, Any]) -> Any:
        if isinstance(value, list):
            return [self._bind_dag_inputs(dag_id, item, context, contracts) for item in value]
        if not isinstance(value, dict):
            return value
        if set(value) == {"context"}:
            name = str(value["context"])
            if name not in context:
                raise DomainJobError(f"missing DAG context value: {name}")
            return context[name]
        if set(value) == {"artifact"} and isinstance(value["artifact"], dict):
            selector = value["artifact"]
            node_id = str(selector.get("node_id") or "")
            output = str(selector.get("output") or "")
            upstream = self._node_record(dag_id, node_id)
            suffixes = tuple((contracts.get(upstream["tool"]) or {}).get(output) or [])
            return self._select_node_artifact_uri(upstream, suffixes)
        if set(value) == {"upstream_artifacts"} and isinstance(value["upstream_artifacts"], dict):
            selector = value["upstream_artifacts"]
            limit = min(256, max(1, int(selector.get("max_items") or 64)))
            uris: list[str] = []
            for node_id in selector.get("node_ids") or []:
                upstream = self._node_record(dag_id, str(node_id))
                for item in self._node_artifacts(upstream):
                    name = str(item.get("name") or "").rsplit("/", 1)[-1]
                    uri = str(item.get("uri") or "")
                    if item.get("superseded_by_job_id"):
                        continue
                    if item.get("kind") == "log" or name in {"command.log", "tool_result.json"}:
                        continue
                    if int(item.get("size_bytes") or 0) <= 0:
                        continue
                    if uri and uri not in uris:
                        uris.append(uri)
            if not uris:
                raise DomainJobError("DAG package selector has no non-empty upstream product artifacts")
            return uris[-limit:]
        return {key: self._bind_dag_inputs(dag_id, item, context, contracts) for key, item in value.items()}

    def _select_node_artifact_uri(self, node: dict[str, Any], suffixes: tuple[str, ...]) -> str:
        for artifact in reversed(self._node_artifacts(node)):
            name = str(artifact.get("name") or "")
            if (not suffixes or any(name.endswith(suffix) for suffix in suffixes)) and artifact.get("uri"):
                return str(artifact["uri"])
        raise DomainJobError(f"node {node['node_id']} did not publish required output suffixes: {suffixes}")

    def _node_artifacts(self, node: dict[str, Any]) -> list[dict[str, Any]]:
        if not node.get("job_id"):
            return []
        return list(self.status(str(node["job_id"]), refresh=False).get("artifacts") or [])

    def _dag_record(self, dag_id: str) -> dict[str, Any]:
        with sqlite3.connect(self.db_path) as db:
            db.row_factory = sqlite3.Row
            row = db.execute("SELECT * FROM execution_dags WHERE dag_id=?", (dag_id,)).fetchone()
        if not row:
            raise DomainJobError(f"Execution DAG not found: {dag_id}")
        return dict(row)

    def _dag_nodes(self, dag_id: str) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("SELECT * FROM execution_nodes WHERE dag_id=? ORDER BY created_at, rowid", (dag_id,)).fetchall()
        result = []
        for row in rows:
            item = dict(row)
            item["depends_on"] = json.loads(item.pop("depends_on_json"))
            item["inputs"] = json.loads(item.pop("inputs_json"))
            item["parameters"] = json.loads(item.pop("parameters_json"))
            item["diagnostics"] = json.loads(item.pop("diagnostics_json"))
            result.append(item)
        return result

    def _node_record(self, dag_id: str, node_id: str) -> dict[str, Any]:
        node = next((item for item in self._dag_nodes(dag_id) if item["node_id"] == node_id), None)
        if not node:
            raise DomainJobError(f"Execution DAG node not found: {node_id}")
        if node["status"] != "succeeded":
            raise DomainJobError(f"Execution DAG node is not succeeded: {node_id}")
        return node

    def _node_status(self, dag_id: str, node_id: str) -> str:
        node = next((item for item in self._dag_nodes(dag_id) if item["node_id"] == node_id), None)
        if not node:
            raise DomainJobError(f"Execution DAG node not found: {node_id}")
        return str(node["status"])

    def _update_dag(self, dag_id: str, *, status: str, error: dict[str, Any] | None = None, finished: bool = False) -> None:
        now = time.time()
        with self._lock, sqlite3.connect(self.db_path) as db:
            db.execute(
                "UPDATE execution_dags SET status=?, error_json=?, updated_at=?, finished_at=? WHERE dag_id=?",
                (status, json.dumps(error, ensure_ascii=False) if error else None, now, now if finished else None, dag_id),
            )

    def _update_node(self, dag_id: str, node_id: str, **updates: Any) -> None:
        allowed = {"status", "job_id", "attempts", "reused", "diagnostics"}
        values = {key: value for key, value in updates.items() if key in allowed}
        if "diagnostics" in values:
            values["diagnostics_json"] = json.dumps(values.pop("diagnostics"), ensure_ascii=False)
        values["updated_at"] = time.time()
        assignments = ",".join(f"{key}=?" for key in values)
        with self._lock, sqlite3.connect(self.db_path) as db:
            db.execute(
                f"UPDATE execution_nodes SET {assignments} WHERE dag_id=? AND node_id=?",
                (*values.values(), dag_id, node_id),
            )

    def _refresh_running_dag_node(self, dag_id: str) -> None:
        for node in self._dag_nodes(dag_id):
            if node["status"] not in {"submitting", "queued", "running"} or not node.get("job_id"):
                continue
            try:
                job = self.status(str(node["job_id"]), refresh=True)
                self._update_node(dag_id, node["node_id"], status=str(job.get("status") or node["status"]))
            except DomainJobError:
                pass

    def _cancel_pending_nodes(self, dag_id: str) -> None:
        with self._lock, sqlite3.connect(self.db_path) as db:
            db.execute(
                "UPDATE execution_nodes SET status='cancelled', updated_at=? WHERE dag_id=? AND status IN ('pending','submitting','queued','running')",
                (time.time(), dag_id),
            )

    def _acquire_resource_lease(
        self, resource_key: str, dag_id: str, node_id: str, *, ttl: float, memory_gb: float = 0.0,
    ) -> None:
        deadline = time.time() + ttl
        while True:
            now = time.time()
            with self._lock, sqlite3.connect(self.db_path) as db:
                if resource_key.startswith("gpu:"):
                    requested = float(memory_gb)
                    if requested <= 0:
                        raise DomainJobError(f"GPU tool has no declared memory budget: {resource_key}")
                    usable = self.gpu_total_gb - self.gpu_reserve_gb
                    if requested > usable:
                        raise DomainJobError(
                            f"GPU memory request {requested:g}GB exceeds usable budget {usable:g}GB"
                        )
                    db.execute("DELETE FROM gpu_memory_leases WHERE expires_at<=?", (now,))
                    used = float(db.execute(
                        "SELECT COALESCE(SUM(memory_gb),0) FROM gpu_memory_leases WHERE resource_key=?",
                        (resource_key,),
                    ).fetchone()[0])
                    if used + requested <= usable:
                        db.execute(
                            "INSERT INTO gpu_memory_leases VALUES (?,?,?,?,?,?,?,?)",
                            (f"lease_{secrets.token_hex(10)}", resource_key, requested, dag_id, node_id, None, now, deadline),
                        )
                        return
                else:
                    db.execute("DELETE FROM resource_leases WHERE expires_at<=?", (now,))
                    try:
                        db.execute(
                            "INSERT INTO resource_leases VALUES (?,?,?,?,?,?)",
                            (resource_key, dag_id, node_id, None, now, deadline),
                        )
                        return
                    except sqlite3.IntegrityError:
                        pass
            if self._dag_record(dag_id)["cancel_requested"]:
                raise DomainJobError("DAG cancelled while waiting for a resource lease")
            if time.time() >= deadline:
                raise DomainJobError(f"resource lease timeout: {resource_key}")
            time.sleep(0.25)

    def _release_resource_lease(self, resource_key: str, dag_id: str, node_id: str) -> None:
        with self._lock, sqlite3.connect(self.db_path) as db:
            db.execute(
                "DELETE FROM resource_leases WHERE resource_key=? AND dag_id=? AND node_id=?",
                (resource_key, dag_id, node_id),
            )
            db.execute(
                "DELETE FROM gpu_memory_leases WHERE resource_key=? AND dag_id=? AND node_id=?",
                (resource_key, dag_id, node_id),
            )

    def _release_node_leases(self, dag_id: str, node_id: str) -> None:
        with self._lock, sqlite3.connect(self.db_path) as db:
            db.execute("DELETE FROM resource_leases WHERE dag_id=? AND node_id=?", (dag_id, node_id))
            db.execute("DELETE FROM gpu_memory_leases WHERE dag_id=? AND node_id=?", (dag_id, node_id))

    def gpu_memory_status(self) -> dict[str, Any]:
        now = time.time()
        with self._lock, sqlite3.connect(self.db_path) as db:
            db.execute("DELETE FROM gpu_memory_leases WHERE expires_at<=?", (now,))
            used = float(db.execute("SELECT COALESCE(SUM(memory_gb),0) FROM gpu_memory_leases").fetchone()[0])
        usable = self.gpu_total_gb - self.gpu_reserve_gb
        return {
            "resource_key": "gpu:0", "total_gb": self.gpu_total_gb,
            "reserved_gb": self.gpu_reserve_gb, "usable_gb": usable,
            "leased_gb": used, "available_gb": max(0.0, usable - used),
        }

    def _load_registry(self) -> dict[str, dict[str, Any]]:
        if not self.registry_path.is_file():
            return {}
        payload = json.loads(self.registry_path.read_text(encoding="utf-8"))
        providers: dict[str, dict[str, Any]] = {}
        for raw in payload.get("providers", []):
            provider_id = str(raw.get("provider_id") or "").strip()
            base_url = str(raw.get("base_url") or "").rstrip("/")
            if not provider_id or not base_url or provider_id in providers:
                raise DomainJobError(f"invalid provider registry entry: {provider_id!r}")
            item = dict(raw)
            item["provider_id"] = provider_id
            item["base_url"] = base_url
            item["token"] = os.environ.get(str(raw.get("token_env") or ""), str(raw.get("token") or ""))
            providers[provider_id] = item
        return providers

    def providers(self, probe: bool = True) -> dict[str, Any]:
        result = []
        for provider in self._providers.values():
            item = {
                "provider_id": provider["provider_id"],
                "base_url": provider["base_url"],
                "tools": provider.get("tools", []),
                "available": None,
                "diagnostics": [],
            }
            if probe:
                try:
                    health = self._json(provider, "GET", "/healthz", None, timeout=3.0, authorized=False)
                    identity_matches = (
                        health.get("provider_id") == provider["provider_id"]
                        or bool(provider.get("accept_missing_provider_id")) and not health.get("provider_id")
                    )
                    item["available"] = bool(health.get("ok")) and identity_matches
                    if not item["available"]:
                        item["diagnostics"].append("provider health or identity check failed")
                except Exception as exc:
                    item["available"] = False
                    item["diagnostics"].append(str(exc))
            result.append(item)
        return {"providers": result}

    def capabilities(self, probe: bool = True) -> dict[str, Any]:
        """Return a Gateway-compatible flattened tool catalog owned by agentd."""
        tools: list[dict[str, Any]] = []
        provider_states = {item["provider_id"]: item for item in self.providers(probe=probe)["providers"]}
        for provider in self._providers.values():
            state = provider_states[provider["provider_id"]]
            live_by_key: dict[tuple[str, str], dict[str, Any]] = {}
            if probe and state["available"]:
                try:
                    live = self._json(provider, "GET", "/v1/capabilities", None, timeout=15.0)
                    live_by_key = {
                        (str(item.get("name") or ""), str(item.get("version") or "1.0.0")): item
                        for item in live.get("tools") or []
                    }
                except Exception as exc:
                    state = {**state, "available": False, "diagnostics": [str(exc)]}
            for declared in provider.get("tools", []):
                key = (str(declared.get("name") or ""), str(declared.get("version") or "1.0.0"))
                live_item = live_by_key.get(key, {})
                available = bool(state["available"])
                diagnostics = list(state.get("diagnostics") or [])
                if live_item:
                    available = available and bool(live_item.get("available"))
                    diagnostics.extend(str(value) for value in live_item.get("diagnostics") or [])
                tools.append({
                    **declared,
                    "name": key[0],
                    "version": key[1],
                    "profile": "dgx_cuda",
                    "provider_id": provider["provider_id"],
                    "available": available,
                    "diagnostics": list(dict.fromkeys(diagnostics)),
                })
        digest = hashlib.sha256(
            json.dumps(tools, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return {"schema_version": "1.0", "profile": "dgx_cuda", "tools": tools, "toolset_sha256": digest}

    def submit(self, request: dict[str, Any]) -> dict[str, Any]:
        tool = str(request.get("tool") or "")
        version = str(request.get("tool_version") or "1.0.0")
        key = str(request.get("idempotency_key") or "").strip()
        if not tool or not key:
            raise DomainJobError("tool and idempotency_key are required")
        provider = self._resolve_provider(tool, version, request.get("provider_id"))
        normalized_inputs = self._normalize_inputs(tool, request.get("inputs") or {})
        resolved_inputs, artifact_dependencies = self._resolve_artifact_inputs(normalized_inputs)
        provider_payload = {
            "schema_version": "1.0",
            "client_request_id": str(
                request.get("client_request_id")
                or f"agentd-{hashlib.sha256(key.encode('utf-8')).hexdigest()[:20]}"
            ),
            "idempotency_key": key,
            "tool": tool,
            "tool_version": version,
            "inputs": resolved_inputs,
            "parameters": request.get("parameters") or {},
        }
        runtime_identity = {
            "image": str(provider.get("runtime_image") or ""),
            "image_digest": str(provider.get("runtime_image_digest") or ""),
        }
        request_hash = hashlib.sha256(
            json.dumps(
                {"provider_payload": provider_payload, "runtime_identity": runtime_identity},
                ensure_ascii=False, sort_keys=True, separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        with self._lock, sqlite3.connect(self.db_path) as db:
            row = db.execute(
                "SELECT request_sha256, job_id FROM tool_jobs WHERE idempotency_key=?", (key,)
            ).fetchone()
            if row:
                if row[0] != request_hash:
                    raise DomainJobError("idempotency_key was already used with a different request")
                return self.status(row[1], refresh=True)
        remote = self._json(provider, "POST", "/v1/jobs", provider_payload, timeout=30.0)
        remote_job_id = str(remote.get("job_id") or "")
        if not remote_job_id:
            raise DomainJobError("provider did not return a job_id")
        job_id = f"tooljob_{secrets.token_hex(10)}"
        now = time.time()
        timeout_seconds = max(1.0, float(request.get("timeout_seconds") or 21600.0))
        dag_id = str(request.get("dag_id") or "")
        if not dag_id:
            client_request_id = str(request.get("client_request_id") or "")
            candidate = client_request_id.split(":", 1)[0]
            if candidate.startswith("run_") and all(
                character.isalnum() or character in {"-", "_"} for character in candidate
            ):
                dag_id = candidate
        with self._lock, sqlite3.connect(self.db_path) as db:
            db.execute(
                "INSERT INTO tool_jobs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    job_id, key, request_hash, provider["provider_id"], remote_job_id,
                    tool, version, str(remote.get("status") or "queued"),
                    dag_id, str(request.get("dag_node_id") or ""),
                    now + timeout_seconds, json.dumps({
                        **provider_payload,
                        "_agentd_artifact_dependencies": artifact_dependencies,
                        "_agentd_runtime_identity": runtime_identity,
                    }, ensure_ascii=False),
                    json.dumps(remote, ensure_ascii=False), now, now,
                ),
            )
        return self.status(job_id, refresh=False)

    def status(self, job_id: str, refresh: bool = True) -> dict[str, Any]:
        record = self._record(job_id)
        if not record:
            raise DomainJobError(f"ToolJob not found: {job_id}")
        provider = self._providers.get(record["provider_id"])
        if refresh and record["status"] not in TERMINAL and provider:
            if time.time() >= record["deadline_at"]:
                try:
                    self._json(provider, "POST", f"/v1/jobs/{record['remote_job_id']}/cancel", {}, timeout=10.0)
                finally:
                    remote = dict(record["response"])
                    remote["status"] = "timed_out"
                    remote["error"] = {"code": "provider_timeout", "message": "agentd deadline exceeded", "retryable": True}
                    self._save_response(job_id, remote)
            else:
                try:
                    remote = self._json(
                        provider, "GET", f"/v1/jobs/{record['remote_job_id']}", None, timeout=30.0
                    )
                except DomainJobError as exc:
                    # A provider that disappears after accepting work must not
                    # leave an immortal running ToolJob. Persist a retryable
                    # terminal failure so DAG repair and audit history agree.
                    remote = dict(record["response"])
                    remote["status"] = "failed"
                    remote["error"] = {
                        "code": "provider_unavailable",
                        "message": str(exc),
                        "retryable": True,
                    }
                self._save_response(job_id, remote)
            record = self._record(job_id)
        return self._public(record)

    def cancel(self, job_id: str) -> dict[str, Any]:
        record = self._record(job_id)
        if not record:
            raise DomainJobError(f"ToolJob not found: {job_id}")
        if record["status"] not in TERMINAL:
            provider = self._providers[record["provider_id"]]
            remote = self._json(provider, "POST", f"/v1/jobs/{record['remote_job_id']}/cancel", {}, timeout=10.0)
            self._save_response(job_id, remote)
        return self.status(job_id, refresh=True)

    def artifact(self, artifact_id: str) -> dict[str, Any]:
        with sqlite3.connect(self.db_path) as db:
            row = db.execute(
                "SELECT a.metadata_json, r.policy, r.retain_until, r.legal_hold, c.state, c.deleted_at "
                "FROM artifacts a LEFT JOIN artifact_retention r ON r.artifact_id=a.artifact_id "
                "LEFT JOIN artifact_cleanup c ON c.artifact_id=a.artifact_id "
                "WHERE a.artifact_id=?",
                (artifact_id,),
            ).fetchone()
        if not row:
            raise DomainJobError(f"ArtifactRef not found: {artifact_id}")
        metadata = json.loads(row[0])
        metadata["retention"] = {
            "policy": row[1] or "legacy_unclassified",
            "retain_until": row[2],
            "legal_hold": bool(row[3]),
        }
        metadata["cleanup"] = {"state": row[4] or "active", "deleted_at": row[5]}
        return metadata

    def retention_report(self) -> dict[str, Any]:
        now = time.time()
        with sqlite3.connect(self.db_path) as db:
            rows = db.execute(
                "SELECT policy, legal_hold, retain_until, COUNT(*) FROM artifact_retention "
                "GROUP BY policy, legal_hold, retain_until"
            ).fetchall()
        policies: dict[str, int] = {}
        active = expired = held = 0
        for policy, legal_hold, retain_until, count in rows:
            policies[str(policy)] = policies.get(str(policy), 0) + int(count)
            if legal_hold:
                held += int(count)
            elif float(retain_until) <= now:
                expired += int(count)
            else:
                active += int(count)
        return {
            "schema_version": "1.0",
            "generated_at": now,
            "mode": "two_phase_manual_sweep",
            "automatic_deletion": False,
            "active": active,
            "expired": expired,
            "legal_hold": held,
            "policies": policies,
            "gpu_memory": self.gpu_memory_status(),
        }

    def hold_artifact(self, artifact_id: str, reason: str = "manual legal hold") -> dict[str, Any]:
        now = time.time()
        with self._lock, sqlite3.connect(self.db_path) as db:
            changed = db.execute(
                "UPDATE artifact_retention SET legal_hold=1, updated_at=? WHERE artifact_id=?",
                (now, artifact_id),
            ).rowcount
            if not changed:
                raise DomainJobError(f"ArtifactRef not found: {artifact_id}")
            db.execute("DELETE FROM artifact_cleanup WHERE artifact_id=?", (artifact_id,))
        result = self.artifact(artifact_id)
        result["hold_reason"] = reason
        return result

    def hold_run_artifacts(self, run_id: str, reason: str = "approved release") -> dict[str, Any]:
        now = time.time()
        with self._lock, sqlite3.connect(self.db_path) as db:
            rows = db.execute(
                "SELECT a.artifact_id FROM artifacts a JOIN tool_jobs j ON j.job_id=a.job_id WHERE j.dag_id=?",
                (run_id,),
            ).fetchall()
            ids = [str(row[0]) for row in rows]
            if ids:
                marks = ",".join("?" for _ in ids)
                db.execute(
                    f"UPDATE artifact_retention SET legal_hold=1, updated_at=? WHERE artifact_id IN ({marks})",
                    (now, *ids),
                )
                db.execute(f"DELETE FROM artifact_cleanup WHERE artifact_id IN ({marks})", ids)
        return {"run_id": run_id, "held": len(ids), "reason": reason}

    def mark_expired_artifacts(
        self, *, now: float | None = None, grace_seconds: float = 7 * 86400,
    ) -> dict[str, Any]:
        observed = time.time() if now is None else float(now)
        grace = max(86400.0, float(grace_seconds))
        marked: list[str] = []
        blocked: list[dict[str, str]] = []
        with self._lock, sqlite3.connect(self.db_path) as db:
            candidates = db.execute(
                "SELECT artifact_id, legal_hold FROM artifact_retention WHERE retain_until<=?",
                (observed,),
            ).fetchall()
            for artifact_id, legal_hold in candidates:
                artifact_id = str(artifact_id)
                reason = self._artifact_cleanup_blocker(db, artifact_id, bool(legal_hold))
                if reason:
                    blocked.append({"artifact_id": artifact_id, "reason": reason})
                    continue
                db.execute(
                    "INSERT INTO artifact_cleanup VALUES (?,?,?,?,?,?,?,?) "
                    "ON CONFLICT(artifact_id) DO UPDATE SET state='marked', marked_at=excluded.marked_at, "
                    "grace_until=excluded.grace_until, reason=excluded.reason, error=NULL",
                    (artifact_id, "marked", observed, observed + grace, None, None, "retention expired", None),
                )
                marked.append(artifact_id)
        return {"marked": marked, "blocked": blocked, "grace_seconds": grace, "dry_run": True}

    def sweep_artifacts(self, *, now: float | None = None, dry_run: bool = True) -> dict[str, Any]:
        observed = time.time() if now is None else float(now)
        deleted: list[str] = []
        eligible: list[str] = []
        blocked: list[dict[str, str]] = []
        with self._lock, sqlite3.connect(self.db_path) as db:
            rows = db.execute(
                "SELECT c.artifact_id, c.grace_until, r.legal_hold, a.provider_id, a.sha256 "
                "FROM artifact_cleanup c JOIN artifact_retention r USING(artifact_id) "
                "JOIN artifacts a USING(artifact_id) WHERE c.state IN ('marked','eligible','failed')"
            ).fetchall()
            for artifact_id, grace_until, legal_hold, provider_id, expected_sha in rows:
                artifact_id = str(artifact_id)
                if observed < float(grace_until):
                    blocked.append({"artifact_id": artifact_id, "reason": "grace period active"})
                    continue
                reason = self._artifact_cleanup_blocker(db, artifact_id, bool(legal_hold))
                if reason:
                    blocked.append({"artifact_id": artifact_id, "reason": reason})
                    db.execute(
                        "UPDATE artifact_cleanup SET state='blocked', verified_at=?, error=? WHERE artifact_id=?",
                        (observed, reason, artifact_id),
                    )
                    continue
                provider = self._providers.get(str(provider_id))
                if not provider:
                    blocked.append({"artifact_id": artifact_id, "reason": "provider unavailable"})
                    continue
                data, _media_type, _truncated = self._bytes(
                    provider, f"/v1/artifacts/{artifact_id}/content", max_bytes=None,
                )
                if hashlib.sha256(data).hexdigest() != str(expected_sha):
                    reason = "provider artifact checksum changed"
                    blocked.append({"artifact_id": artifact_id, "reason": reason})
                    db.execute(
                        "UPDATE artifact_cleanup SET state='blocked', verified_at=?, error=? WHERE artifact_id=?",
                        (observed, reason, artifact_id),
                    )
                    continue
                eligible.append(artifact_id)
                db.execute(
                    "UPDATE artifact_cleanup SET state='eligible', verified_at=?, error=NULL WHERE artifact_id=?",
                    (observed, artifact_id),
                )
                if dry_run:
                    continue
                try:
                    self._json(
                        provider, "DELETE",
                        f"/v1/artifacts/{artifact_id}?expected_sha256={expected_sha}", None, timeout=30.0,
                    )
                    self._remove_cached_sha(str(expected_sha))
                    db.execute(
                        "UPDATE artifact_cleanup SET state='deleted', deleted_at=?, error=NULL WHERE artifact_id=?",
                        (observed, artifact_id),
                    )
                    deleted.append(artifact_id)
                except DomainJobError as exc:
                    db.execute(
                        "UPDATE artifact_cleanup SET state='failed', verified_at=?, error=? WHERE artifact_id=?",
                        (observed, str(exc), artifact_id),
                    )
                    blocked.append({"artifact_id": artifact_id, "reason": str(exc)})
        return {"dry_run": bool(dry_run), "eligible": eligible, "deleted": deleted, "blocked": blocked}

    def cleanup_report(self) -> dict[str, Any]:
        with sqlite3.connect(self.db_path) as db:
            rows = db.execute("SELECT state, COUNT(*) FROM artifact_cleanup GROUP BY state").fetchall()
        return {"schema_version": "1.0", "states": {str(state): int(count) for state, count in rows}}

    def _artifact_cleanup_blocker(self, db: sqlite3.Connection, artifact_id: str, legal_hold: bool) -> str | None:
        if legal_hold:
            return "legal hold"
        for request_json, in db.execute("SELECT request_json FROM tool_jobs"):
            dependencies = json.loads(request_json).get("_agentd_artifact_dependencies") or []
            if any(str(item.get("artifact_id") or "") == artifact_id for item in dependencies if isinstance(item, dict)):
                return "referenced by ToolJob"
        return None

    def _remove_cached_sha(self, sha256: str) -> None:
        target = (self.artifact_cache_root / sha256).resolve()
        if target.parent != self.artifact_cache_root.resolve() or not target.exists():
            return
        for child in target.iterdir():
            if child.is_file() or child.is_symlink():
                child.unlink()
        try:
            target.rmdir()
        except OSError:
            pass

    def artifact_content(self, artifact_id: str, max_bytes: int | None = None) -> tuple[bytes, str, bool]:
        metadata = self.artifact(artifact_id)
        if metadata.get("cleanup", {}).get("state") == "deleted":
            raise DomainJobError(f"ArtifactRef content was safely deleted: {artifact_id}")
        provider = self._providers.get(str(metadata.get("provider_id") or ""))
        if not provider:
            raise DomainJobError(f"ArtifactRef provider is not registered: {artifact_id}")
        return self._bytes(provider, f"/v1/artifacts/{artifact_id}/content", max_bytes=max_bytes)

    def list_jobs(
        self, *, dag_id: str | None = None, client_request_id_prefix: str | None = None, limit: int = 100,
    ) -> dict[str, Any]:
        clauses: list[str] = []
        values: list[Any] = []
        if dag_id:
            clauses.append("dag_id=?")
            values.append(dag_id)
        if client_request_id_prefix:
            clauses.append("json_extract(request_json, '$.client_request_id') LIKE ?")
            values.append(f"{client_request_id_prefix}%")
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        bounded = min(200, max(1, int(limit)))
        with sqlite3.connect(self.db_path) as db:
            rows = db.execute(
                f"SELECT job_id FROM tool_jobs{where} ORDER BY created_at DESC LIMIT ?",
                (*values, bounded),
            ).fetchall()
        return {"jobs": [self.status(str(row[0]), refresh=False) for row in rows]}

    def _resolve_provider(self, tool: str, version: str, requested: Any) -> dict[str, Any]:
        for provider in self._providers.values():
            if requested and provider["provider_id"] != requested:
                continue
            for candidate in provider.get("tools", []):
                if candidate.get("name") == tool and str(candidate.get("version") or "1.0.0") == version:
                    return provider
        raise DomainJobError(f"no provider registered for {tool}={version}")

    def _normalize_inputs(self, tool: str, value: Any) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise DomainJobError("inputs must be a JSON object")
        normalized = dict(value)
        for alias, canonical in INPUT_ALIASES.get(tool, {}).items():
            if alias not in normalized:
                continue
            if canonical in normalized and normalized[canonical] != normalized[alias]:
                raise DomainJobError(
                    f"conflicting input fields for {tool}: {alias} and {canonical}"
                )
            normalized.setdefault(canonical, normalized[alias])
            normalized.pop(alias, None)
        return normalized

    def _resolve_artifact_inputs(self, value: Any) -> tuple[Any, list[dict[str, str]]]:
        dependencies: list[dict[str, str]] = []

        def resolve(item: Any) -> Any:
            if isinstance(item, dict):
                return {key: resolve(nested) for key, nested in item.items()}
            if isinstance(item, list):
                return [resolve(nested) for nested in item]
            if not isinstance(item, str):
                return item
            artifact_id = _artifact_id_from_uri(item)
            if artifact_id is None:
                return item
            metadata = self.artifact(artifact_id)
            expected_sha256 = str(metadata.get("sha256") or "")
            data, _media_type, _truncated = self.artifact_content(artifact_id)
            actual_sha256 = hashlib.sha256(data).hexdigest()
            if actual_sha256 != expected_sha256:
                raise DomainJobError(
                    f"ArtifactRef checksum mismatch for {artifact_id}: expected {expected_sha256}, got {actual_sha256}"
                )
            filename = _safe_artifact_filename(str(metadata.get("name") or artifact_id))
            target_dir = self.artifact_cache_root / expected_sha256
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / filename
            if not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest() != expected_sha256:
                temporary = target.with_suffix(target.suffix + ".tmp")
                temporary.write_bytes(data)
                temporary.replace(target)
            dependencies.append({
                "artifact_id": artifact_id,
                "uri": item,
                "sha256": expected_sha256,
                "materialized_path": str(target),
            })
            return str(target)

        return resolve(value), dependencies

    def _record(self, job_id: str) -> dict[str, Any] | None:
        with sqlite3.connect(self.db_path) as db:
            db.row_factory = sqlite3.Row
            row = db.execute("SELECT * FROM tool_jobs WHERE job_id=?", (job_id,)).fetchone()
        if not row:
            return None
        item = dict(row)
        item["request"] = json.loads(item.pop("request_json"))
        item["response"] = json.loads(item.pop("response_json"))
        return item

    def _save_response(self, job_id: str, remote: dict[str, Any]) -> None:
        now = time.time()
        status = str(remote.get("status") or "unknown")
        with self._lock, sqlite3.connect(self.db_path) as db:
            db.execute(
                "UPDATE tool_jobs SET status=?, response_json=?, updated_at=? WHERE job_id=?",
                (status, json.dumps(remote, ensure_ascii=False), now, job_id),
            )
            record = db.execute("SELECT provider_id FROM tool_jobs WHERE job_id=?", (job_id,)).fetchone()
            for artifact in remote.get("artifacts") or []:
                artifact_id = str(artifact.get("artifact_id") or "")
                sha256 = str(artifact.get("sha256") or "")
                if not artifact_id or len(sha256) != 64:
                    continue
                ref = dict(artifact)
                ref.update({"tool_job_id": job_id, "provider_id": record[0]})
                db.execute(
                    "INSERT OR REPLACE INTO artifacts VALUES (?,?,?,?,?)",
                    (artifact_id, job_id, record[0], sha256, json.dumps(ref, ensure_ascii=False)),
                )
                policy, days = _retention_policy(ref)
                db.execute(
                    "INSERT OR IGNORE INTO artifact_retention VALUES (?,?,?,?,?,?)",
                    (artifact_id, policy, now + days * 86400, 0, now, now),
                )

    def _public(self, record: dict[str, Any]) -> dict[str, Any]:
        remote = record["response"]
        request = record["request"]
        return {
            "schema_version": "1.0",
            "job_id": record["job_id"],
            "idempotency_key": record["idempotency_key"],
            "dag_id": record["dag_id"],
            "dag_node_id": record["dag_node_id"],
            "provider_id": record["provider_id"],
            "remote_job_id": record["remote_job_id"],
            "tool": record["tool"],
            "tool_version": record["tool_version"],
            "profile": "dgx_cuda",
            "status": record["status"],
            "created_at": record["created_at"],
            "updated_at": record["updated_at"],
            "started_at": remote.get("started_at"),
            "finished_at": remote.get("finished_at"),
            "progress": remote.get("progress"),
            "inputs": request.get("inputs") or {},
            "parameters": request.get("parameters") or {},
            "artifacts": [
                {**item, "tool_job_id": record["job_id"], "provider_id": record["provider_id"]}
                for item in remote.get("artifacts") or []
            ],
            "provenance": {
                **(remote.get("provenance") or {}),
                "client_request_id": request.get("client_request_id") or "",
                "provider_id": record["provider_id"],
                "remote_job_id": record["remote_job_id"],
                "artifact_dependencies": request.get("_agentd_artifact_dependencies") or [],
                "runtime_identity": request.get("_agentd_runtime_identity") or {},
            },
            "error": remote.get("error"),
        }

    def _bytes(
        self, provider: dict[str, Any], path: str, *, max_bytes: int | None,
    ) -> tuple[bytes, str, bool]:
        headers = {}
        if provider.get("token"):
            headers["Authorization"] = f"Bearer {provider['token']}"
        request = urllib.request.Request(provider["base_url"] + path, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=30.0) as response:
                media_type = response.headers.get_content_type()
                if max_bytes is None:
                    return response.read(), media_type, False
                bounded = max(1, int(max_bytes))
                data = response.read(bounded + 1)
                return data[:bounded], media_type, len(data) > bounded
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            raise DomainJobError(f"artifact content unavailable: {exc}") from exc

    def _json(
        self, provider: dict[str, Any], method: str, path: str, payload: dict[str, Any] | None,
        *, timeout: float, authorized: bool = True,
    ) -> dict[str, Any]:
        headers = {"Accept": "application/json"}
        if authorized and provider.get("token"):
            headers["Authorization"] = f"Bearer {provider['token']}"
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(provider["base_url"] + path, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:1000]
            raise DomainJobError(f"provider HTTP {exc.code}: {body}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise DomainJobError(f"provider unavailable: {exc}") from exc
        if not isinstance(result, dict):
            raise DomainJobError("provider response must be a JSON object")
        return result


def _retention_policy(artifact: dict[str, Any]) -> tuple[str, int]:
    name = str(artifact.get("name") or "").lower()
    producer = artifact.get("producer") if isinstance(artifact.get("producer"), dict) else {}
    tool = str(producer.get("tool") or "")
    if tool == "product.package" or name.endswith(".zip"):
        return "release", 180
    if name.endswith((".log", ".tmp")):
        return "diagnostic", 7
    return "run_evidence", 30


def _artifact_id_from_uri(value: str) -> str | None:
    match = re.search(r"/v1/artifacts/([^/?#]+)/content(?:[?#].*)?$", value)
    if match:
        return match.group(1)
    if value.startswith("artifact://"):
        tail = value.removeprefix("artifact://").strip("/")
        return tail.split("/", 1)[0] or None
    return None


def _safe_artifact_filename(value: str) -> str:
    name = Path(value).name or "artifact.bin"
    safe = "".join(character if character.isalnum() or character in "._-" else "_" for character in name)
    return safe[:180] or "artifact.bin"
