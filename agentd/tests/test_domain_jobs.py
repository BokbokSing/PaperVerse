from __future__ import annotations

import json
import hashlib
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from domain_jobs import DomainJobController, DomainJobError


class ProviderHandler(BaseHTTPRequestHandler):
    submit_count = 0
    last_payload = None
    jobs = {}
    deleted = []

    def do_GET(self):
        if self.path == "/healthz":
            return self._send({"ok": True, "role": "provider", "provider_id": "fixture"})
        if self.path == "/v1/jobs/remote1":
            return self._send({
                "job_id": "remote1", "status": "succeeded", "provenance": {"model": "local"},
                "artifacts": [{"artifact_id": "artifact1", "name": "out.json", "sha256": hashlib.sha256(b'{"ok":true}').hexdigest(), "uri": "http://fixture/v1/artifacts/artifact1/content"}],
            })
        if self.path.startswith("/v1/jobs/remote-transient-"):
            job_id = self.path.rsplit("/", 1)[-1]
            return self._send({
                "job_id": job_id,
                "status": self.jobs[job_id],
                "error": ({"code": "transient", "message": "retry me", "retryable": True} if self.jobs[job_id] == "failed" else None),
                "artifacts": ([] if self.jobs[job_id] == "failed" else [{
                    "artifact_id": "artifact1", "name": "out.json",
                    "sha256": hashlib.sha256(b'{"ok":true}').hexdigest(),
                    "uri": "http://fixture/v1/artifacts/artifact1/content",
                }]),
            })
        if self.path == "/v1/jobs/remote-slow":
            return self._send({"job_id": "remote-slow", "status": self.jobs.get("remote-slow", "running"), "artifacts": []})
        if self.path == "/v1/capabilities":
            return self._send({"tools": [{"name": "fixture.run", "version": "1.0.0", "available": True}]})
        if self.path == "/v1/artifacts/artifact1/content":
            data = b'{"ok":true}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.send_error(404)

    def do_POST(self):
        if self.path == "/v1/jobs":
            type(self).submit_count += 1
            length = int(self.headers.get("Content-Length", "0"))
            type(self).last_payload = json.loads(self.rfile.read(length))
            if type(self).last_payload.get("parameters", {}).get("transient"):
                job_id = f"remote-transient-{type(self).submit_count}"
                type(self).jobs[job_id] = "failed" if type(self).submit_count == 1 else "succeeded"
                return self._send({"job_id": job_id, "status": "queued", "artifacts": []}, 202)
            if type(self).last_payload.get("parameters", {}).get("slow"):
                type(self).jobs["remote-slow"] = "running"
                return self._send({"job_id": "remote-slow", "status": "queued", "artifacts": []}, 202)
            return self._send({"job_id": "remote1", "status": "queued", "artifacts": []}, 202)
        if self.path == "/v1/jobs/remote1/cancel":
            return self._send({"job_id": "remote1", "status": "cancelled", "artifacts": []}, 202)
        if self.path == "/v1/jobs/remote-slow/cancel":
            type(self).jobs["remote-slow"] = "cancelled"
            return self._send({"job_id": "remote-slow", "status": "cancelled", "artifacts": []}, 202)
        self.send_error(404)

    def do_DELETE(self):
        if self.path.startswith("/v1/artifacts/artifact1?expected_sha256="):
            type(self).deleted.append("artifact1")
            return self._send({"artifact_id": "artifact1", "state": "deleted"})
        self.send_error(404)

    def _send(self, payload, status=200):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_args):
        pass


class DomainJobTests(unittest.TestCase):
    def setUp(self):
        ProviderHandler.submit_count = 0
        ProviderHandler.last_payload = None
        ProviderHandler.jobs = {}
        ProviderHandler.deleted = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), ProviderHandler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        registry = root / "providers.json"
        registry.write_text(json.dumps({"providers": [{
            "provider_id": "fixture", "base_url": f"http://127.0.0.1:{self.server.server_port}",
            "runtime_image": "fixture:1", "runtime_image_digest": "sha256:" + "a" * 64,
            "tools": [
                {"name": "fixture.run", "version": "1.0.0"},
                {"name": "abstract.plan", "version": "1.0.0"},
            ],
        }]}))
        self.control = DomainJobController(root, registry)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.temp.cleanup()

    def test_idempotent_submit_and_artifact_registration(self):
        request = {
            "tool": "fixture.run", "tool_version": "1.0.0", "idempotency_key": "same",
            "dag_id": "dag1", "dag_node_id": "node1", "inputs": {"path": "/input/a"},
        }
        first = self.control.submit(request)
        second = self.control.submit(request)
        self.assertEqual(first["job_id"], second["job_id"])
        self.assertEqual(ProviderHandler.submit_count, 1)
        completed = self.control.status(first["job_id"])
        self.assertEqual(completed["status"], "succeeded")
        self.assertEqual(completed["artifacts"][0]["sha256"], hashlib.sha256(b'{"ok":true}').hexdigest())
        self.assertEqual(completed["provenance"]["runtime_identity"]["image"], "fixture:1")
        self.assertEqual(self.control.artifact("artifact1")["tool_job_id"], first["job_id"])
        self.assertEqual(self.control.artifact("artifact1")["retention"]["policy"], "run_evidence")
        retention = self.control.retention_report()
        self.assertEqual(retention["mode"], "two_phase_manual_sweep")
        self.assertFalse(retention["automatic_deletion"])
        self.assertGreaterEqual(retention["active"], 1)
        jobs = self.control.list_jobs(dag_id="dag1")
        self.assertEqual([item["job_id"] for item in jobs["jobs"]], [first["job_id"]])
        data, media_type, truncated = self.control.artifact_content("artifact1", max_bytes=5)
        self.assertEqual(data, b'{"ok"')
        self.assertEqual(media_type, "application/json")
        self.assertTrue(truncated)

        downstream = self.control.submit({
            "tool": "fixture.run",
            "tool_version": "1.0.0",
            "idempotency_key": "downstream",
            "inputs": {"mesh": "http://fixture/v1/artifacts/artifact1/content"},
        })
        materialized = Path(ProviderHandler.last_payload["inputs"]["mesh"])
        self.assertEqual(materialized.read_bytes(), b'{"ok":true}')
        dependency = downstream["provenance"]["artifact_dependencies"][0]
        self.assertEqual(dependency["artifact_id"], "artifact1")
        self.assertEqual(dependency["sha256"], hashlib.sha256(b'{"ok":true}').hexdigest())

    def test_capabilities_flatten_provider_tools(self):
        payload = self.control.capabilities()
        self.assertEqual(payload["tools"][0]["name"], "fixture.run")
        self.assertTrue(payload["tools"][0]["available"])
        self.assertEqual(len(payload["toolset_sha256"]), 64)

    def test_provider_disappearance_persists_terminal_retryable_failure(self):
        submitted = self.control.submit({
            "tool": "fixture.run",
            "tool_version": "1.0.0",
            "idempotency_key": "provider-outage",
            "inputs": {},
            "parameters": {"slow": True},
        })
        self.control._providers["fixture"]["base_url"] = "http://127.0.0.1:1"

        failed = self.control.status(submitted["job_id"], refresh=True)

        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["error"]["code"], "provider_unavailable")
        self.assertTrue(failed["error"]["retryable"])

    def test_single_gpu_memory_quota_is_explicit_and_released(self):
        status = self.control.gpu_memory_status()
        self.assertEqual(status["total_gb"], 128.0)
        self.assertEqual(status["reserved_gb"], 48.0)
        self.control._acquire_resource_lease("gpu:0", "dag-gpu", "shape", ttl=10, memory_gb=52)
        self.assertEqual(self.control.gpu_memory_status()["leased_gb"], 52.0)
        with self.assertRaisesRegex(DomainJobError, "exceeds usable budget"):
            self.control._acquire_resource_lease("gpu:0", "dag-gpu", "oversize", ttl=1, memory_gb=81)
        self.control._release_resource_lease("gpu:0", "dag-gpu", "shape")
        self.assertEqual(self.control.gpu_memory_status()["leased_gb"], 0.0)

    def test_two_phase_cleanup_requires_grace_and_hash_precondition(self):
        job = self.control.submit({
            "tool": "fixture.run", "tool_version": "1.0.0",
            "idempotency_key": "cleanup-source", "inputs": {},
        })
        self.control.status(job["job_id"])
        observed = time.time()
        with self.control._lock, __import__("sqlite3").connect(self.control.db_path) as db:
            db.execute("UPDATE artifact_retention SET retain_until=? WHERE artifact_id='artifact1'", (observed - 1,))
        marked = self.control.mark_expired_artifacts(now=observed, grace_seconds=86400)
        self.assertEqual(marked["marked"], ["artifact1"])
        before = self.control.sweep_artifacts(now=observed + 100, dry_run=False)
        self.assertEqual(before["deleted"], [])
        preview = self.control.sweep_artifacts(now=observed + 86401, dry_run=True)
        self.assertEqual(preview["eligible"], ["artifact1"])
        self.assertEqual(ProviderHandler.deleted, [])
        swept = self.control.sweep_artifacts(now=observed + 86401, dry_run=False)
        self.assertEqual(swept["deleted"], ["artifact1"])
        self.assertEqual(ProviderHandler.deleted, ["artifact1"])
        self.assertEqual(self.control.artifact("artifact1")["cleanup"]["state"], "deleted")

    def test_cleanup_blocks_legal_hold_and_tooljob_reference(self):
        job = self.control.submit({
            "tool": "fixture.run", "tool_version": "1.0.0",
            "idempotency_key": "cleanup-held", "inputs": {},
        })
        self.control.status(job["job_id"])
        self.control.hold_artifact("artifact1", "approved")
        observed = time.time()
        with self.control._lock, __import__("sqlite3").connect(self.control.db_path) as db:
            db.execute("UPDATE artifact_retention SET retain_until=? WHERE artifact_id='artifact1'", (observed - 1,))
        marked = self.control.mark_expired_artifacts(now=observed)
        self.assertEqual(marked["blocked"][0]["reason"], "legal hold")

    def test_cleanup_blocks_artifact_referenced_by_a_tooljob(self):
        source = self.control.submit({
            "tool": "fixture.run", "tool_version": "1.0.0",
            "idempotency_key": "cleanup-reference-source", "inputs": {},
        })
        self.control.status(source["job_id"])
        self.control.submit({
            "tool": "fixture.run", "tool_version": "1.0.0",
            "idempotency_key": "cleanup-reference-consumer",
            "inputs": {"source": "http://fixture/v1/artifacts/artifact1/content"},
        })
        observed = time.time()
        with self.control._lock, __import__("sqlite3").connect(self.control.db_path) as db:
            db.execute("UPDATE artifact_retention SET retain_until=? WHERE artifact_id='artifact1'", (observed - 1,))
        marked = self.control.mark_expired_artifacts(now=observed)
        self.assertEqual(marked["blocked"][0]["reason"], "referenced by ToolJob")

    def test_run_scoped_client_request_is_discoverable_without_explicit_dag_id(self):
        job = self.control.submit({
            "tool": "fixture.run",
            "tool_version": "1.0.0",
            "idempotency_key": "run-scoped",
            "client_request_id": "run_product123:media_prepare_views:1",
            "inputs": {},
        })

        self.assertEqual(job["dag_id"], "run_product123")
        discovered = self.control.list_jobs(dag_id="run_product123")
        self.assertEqual([item["job_id"] for item in discovered["jobs"]], [job["job_id"]])

    def test_idempotency_key_rejects_changed_request(self):
        base = {"tool": "fixture.run", "idempotency_key": "conflict", "inputs": {"value": 1}}
        self.control.submit(base)
        with self.assertRaises(DomainJobError):
            self.control.submit({**base, "inputs": {"value": 2}})

    def test_abstract_plan_normalizes_mesh_alias_to_canonical_input(self):
        self.control.submit({
            "tool": "abstract.plan",
            "tool_version": "1.0.0",
            "idempotency_key": "abstract-alias",
            "inputs": {"mesh": "/input/model.glb", "part_segments": "/input/parts.json"},
        })

        self.assertEqual(ProviderHandler.last_payload["inputs"], {
            "source_mesh": "/input/model.glb",
            "part_segments": "/input/parts.json",
        })

    def test_abstract_plan_rejects_conflicting_alias_and_canonical_input(self):
        with self.assertRaisesRegex(DomainJobError, "conflicting input fields"):
            self.control.submit({
                "tool": "abstract.plan",
                "tool_version": "1.0.0",
                "idempotency_key": "abstract-conflict",
                "inputs": {"mesh": "/input/a.glb", "source_mesh": "/input/b.glb"},
            })

    def test_agentd_owns_persisted_tooljob_dag_and_binds_artifact_refs(self):
        plan = {
            "schema_version": "1.0",
            "plan_id": "run_dag1:plan:1",
            "run_id": "run_dag1",
            "nodes": [
                {
                    "id": "first", "tool": "fixture.run", "tool_version": "1.0.0",
                    "depends_on": [], "inputs": {"label": {"context": "prompt"}}, "parameters": {},
                },
                {
                    "id": "second", "tool": "fixture.run", "tool_version": "1.0.0",
                    "depends_on": ["first"],
                    "inputs": {"mesh": {"artifact": {"node_id": "first", "output": "result"}}},
                    "parameters": {},
                },
            ],
            "failure_policy": {"reuse_succeeded_nodes": True, "max_attempts_per_node": 1},
        }
        submitted = self.control.submit_dag({
            "dag_id": "run_dag1",
            "plan": plan,
            "context": {"prompt": "banana"},
            "output_contracts": {"fixture.run": {"result": ["out.json"]}},
        })
        self.assertEqual(submitted["execution_authority"], "agentd")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status = self.control.dag_status("run_dag1")
            if status["status"] in {"completed", "failed"}:
                break
            time.sleep(0.02)
        self.assertEqual(status["status"], "completed", status)
        self.assertEqual([node["status"] for node in status["nodes"]], ["succeeded", "succeeded"])
        self.assertEqual(status["resource_leases"], [])
        self.assertEqual(Path(ProviderHandler.last_payload["inputs"]["mesh"]).read_bytes(), b'{"ok":true}')

        replayed = self.control.submit_dag({
            "dag_id": "run_dag1",
            "plan": plan,
            "context": {"prompt": "banana"},
            "output_contracts": {"fixture.run": {"result": ["out.json"]}},
        })
        self.assertEqual(replayed["attempt"], 2)
        self.assertTrue(all(node["reused"] for node in replayed["nodes"]))

    def test_execution_dag_rejects_changed_immutable_context(self):
        plan = {
            "schema_version": "1.0", "plan_id": "run_dag2:plan:1", "run_id": "run_dag2",
            "nodes": [{
                "id": "only", "tool": "fixture.run", "tool_version": "1.0.0",
                "depends_on": [], "inputs": {"label": {"context": "prompt"}}, "parameters": {},
            }],
            "failure_policy": {"reuse_succeeded_nodes": True},
        }
        self.control.submit_dag({"dag_id": "run_dag2", "plan": plan, "context": {"prompt": "apple"}})
        with self.assertRaisesRegex(DomainJobError, "immutable plan or context"):
            self.control.submit_dag({"dag_id": "run_dag2", "plan": plan, "context": {"prompt": "banana"}})
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if self.control.dag_status("run_dag2")["status"] in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.02)

    def test_failed_node_gets_fresh_tooljob_on_dag_rerun(self):
        plan = {
            "schema_version": "1.0", "plan_id": "run_fresh_retry:plan:1", "run_id": "run_fresh_retry",
            "nodes": [{
                "id": "only", "tool": "fixture.run", "tool_version": "1.0.0",
                "depends_on": [], "inputs": {}, "parameters": {"transient": True},
            }],
            "failure_policy": {"reuse_succeeded_nodes": True, "max_attempts_per_node": 1},
        }
        self.control.submit_dag({"dag_id": "run_fresh_retry", "plan": plan})
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            first = self.control.dag_status("run_fresh_retry")
            if first["status"] == "failed":
                break
            time.sleep(0.02)
        first_job = first["nodes"][0]["job_id"]

        replayed = self.control.submit_dag({"dag_id": "run_fresh_retry", "plan": plan})
        self.assertEqual(replayed["attempt"], 2)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            second = self.control.dag_status("run_fresh_retry")
            if second["status"] in {"completed", "failed"}:
                break
            time.sleep(0.02)

        self.assertEqual(second["status"], "completed", second)
        self.assertNotEqual(second["nodes"][0]["job_id"], first_job)
        self.assertEqual(ProviderHandler.submit_count, 2)

    def test_agentic_revision_archives_plan_and_reuses_only_clean_nodes(self):
        plan = {
            "schema_version": "1.0", "plan_id": "run_revision:plan:1", "run_id": "run_revision",
            "nodes": [
                {"id": "first", "tool": "fixture.run", "tool_version": "1.0.0", "depends_on": [], "inputs": {}, "parameters": {}},
                {"id": "second", "tool": "fixture.run", "tool_version": "1.0.0", "depends_on": ["first"], "inputs": {}, "parameters": {}},
            ],
            "failure_policy": {"reuse_succeeded_nodes": True, "max_attempts_per_node": 1},
        }
        self.control.submit_dag({"dag_id": "run_revision", "plan": plan, "revision": 1})
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            initial = self.control.dag_status("run_revision")
            if initial["status"] == "completed":
                break
            time.sleep(0.02)
        revised = json.loads(json.dumps(plan))
        revised["plan_id"] = "run_revision:plan:2"
        revised["nodes"][1]["parameters"] = {"repair": True}
        submitted = self.control.submit_dag({
            "dag_id": "run_revision", "plan": revised, "revision": 2,
            "allow_plan_revision": True, "base_plan_sha256": initial["plan_sha256"],
            "rerun_nodes": ["second"], "revision_reason": "evidence-backed repair",
        })
        self.assertEqual(submitted["revision"], 2)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            terminal = self.control.dag_status("run_revision")
            if terminal["status"] == "completed":
                break
            time.sleep(0.02)
        self.assertTrue(terminal["nodes"][0]["reused"])
        self.assertFalse(terminal["nodes"][1]["reused"])
        self.assertEqual([item["revision"] for item in terminal["revisions"]], [1, 2])
        self.assertEqual(terminal["revisions"][-1]["reason"], "evidence-backed repair")

    def test_agentd_retries_tooljob_and_owns_cancellation(self):
        retry_plan = {
            "schema_version": "1.0", "plan_id": "run_retry1:plan:1", "run_id": "run_retry1",
            "nodes": [{
                "id": "retry", "tool": "fixture.run", "tool_version": "1.0.0",
                "depends_on": [], "inputs": {}, "parameters": {"transient": True},
            }],
            "failure_policy": {"reuse_succeeded_nodes": True, "max_attempts_per_node": 2},
        }
        self.control.submit_dag({"dag_id": "run_retry1", "plan": retry_plan})
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            retry_status = self.control.dag_status("run_retry1")
            if retry_status["status"] in {"completed", "failed"}:
                break
            time.sleep(0.02)
        self.assertEqual(retry_status["status"], "completed", retry_status)
        self.assertEqual(retry_status["nodes"][0]["attempts"], 2)

        slow_plan = {
            "schema_version": "1.0", "plan_id": "run_cancel1:plan:1", "run_id": "run_cancel1",
            "nodes": [{
                "id": "slow", "tool": "fixture.run", "tool_version": "1.0.0",
                "depends_on": [], "inputs": {}, "parameters": {"slow": True},
            }],
            "failure_policy": {"reuse_succeeded_nodes": True, "max_attempts_per_node": 1},
        }
        self.control.submit_dag({"dag_id": "run_cancel1", "plan": slow_plan})
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            slow_status = self.control.dag_status("run_cancel1")
            if slow_status["nodes"][0].get("job_id"):
                break
            time.sleep(0.02)
        self.control.cancel_dag("run_cancel1")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            slow_status = self.control.dag_status("run_cancel1")
            if slow_status["status"] == "cancelled":
                break
            time.sleep(0.02)
        self.assertEqual(slow_status["status"], "cancelled", slow_status)


if __name__ == "__main__":
    unittest.main()
