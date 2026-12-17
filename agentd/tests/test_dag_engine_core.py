#!/usr/bin/env python3
import os
import subprocess
import tempfile
import unittest
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import dag_engine


class TestDAGEngineCore(unittest.TestCase):
    def setUp(self):
        dag_engine._circuit_breakers.clear()

    def test_dag_node_has_one_model_field_and_sonnet_default(self):
        model_fields = [
            field for field in dag_engine.DAGNode.__dataclass_fields__ if field == "model"
        ]
        self.assertEqual(model_fields, ["model"])
        self.assertEqual(
            dag_engine.DAGNode(id="t1", description="test", agent="codex").model,
            "sonnet",
        )

    @patch("agentd_core.model_config_get")
    @patch("agentd_core.AgentdDB")
    def test_sandbox_command_uses_model_config_and_explicit_env(
        self, db_class, model_config_get
    ):
        model_config_get.return_value = {"sandbox": True}
        node = dag_engine.DAGNode(
            id="t1",
            description="test",
            agent="claude-code",
            model="qwen-local",
            metadata={"sandbox_env": {"VLLM_API_KEY": "test-key"}},
        )

        # Exercise the optional policy path without relying on a developer's home directory.
        with tempfile.TemporaryDirectory() as tmp:
            policy = Path(tmp) / "sandbox" / "policy.yaml"
            policy.parent.mkdir()
            policy.write_text("{}\n", encoding="utf-8")
            with patch.dict(os.environ, {"AGENTD_OPENSHELL_POLICY": str(policy)}):
                command = dag_engine._make_run_command(node)

        model_config_get.assert_called_once_with(db_class.return_value, "qwen-local")
        self.assertEqual(command[:5], [
            "openshell", "sandbox", "create", "--from", "agentd-sandbox:latest"
        ])
        self.assertIn("--no-keep", command)
        self.assertIn("--policy", command)
        self.assertIn("sandbox/policy.yaml", command[command.index("--policy") + 1])
        self.assertIn("claude-code", command)
        self.assertNotIn("--auto-providers", command)
        self.assertIn("VLLM_API_KEY=test-key", command)

    @patch("dag_engine._make_run_command")
    @patch("dag_engine.subprocess.run")
    @patch("agentd_core.model_config_apply")
    def test_run_node_applies_model_env_before_command_build(
        self, model_config_apply, subprocess_run, make_run_command
    ):
        model_config_apply.return_value = {"MODEL_TOKEN": "model-value"}
        subprocess_run.return_value = MagicMock(returncode=0, stdout="ok", stderr="")
        captured = {}

        def build_command(node):
            captured.update(node.metadata.get("sandbox_env", {}))
            return ["true"]

        make_run_command.side_effect = build_command
        with tempfile.TemporaryDirectory() as workdir:
            node = dag_engine.DAGNode(
                id="t1",
                description="test",
                agent="claude-code",
                model="qwen-local",
                workdir=workdir,
            )
            result = dag_engine._run_node(node, {"MODEL_TOKEN": "agent-value"})

        self.assertEqual(result, "ok")
        self.assertEqual(captured["MODEL_TOKEN"], "agent-value")
        model_config_apply.assert_called_once_with(
            "qwen-local", workdir=workdir, instance_id="t1"
        )
        self.assertEqual(subprocess_run.call_args.kwargs["env"]["MODEL_TOKEN"], "agent-value")

    def test_safe_condition_patterns(self):
        result = subprocess.CompletedProcess([], 0, stdout="READY APPROVED", stderr="")
        self.assertTrue(dag_engine._safe_eval_condition("'APPROVED' in stdout", result))
        self.assertTrue(dag_engine._safe_eval_condition("'DENIED' not in stdout", result))
        self.assertTrue(dag_engine._safe_eval_condition("returncode == 0", result))
        self.assertFalse(dag_engine._safe_eval_condition("returncode != 0", result))

    def test_dag_summary_exposes_bounded_role_output_and_model(self):
        node = dag_engine.DAGNode(
            id="source_analyst",
            description="analyze source",
            agent="hermes",
            model="qwen-local",
        )
        node.status = "completed"
        node.result = "x" * 17000
        state = dag_engine.DAGState(
            nodes={node.id: node},
            edges={node.id: []},
            indegree={node.id: 0},
        )

        summary = state.summary()

        self.assertEqual(summary["nodes"][node.id]["model"], "qwen-local")
        self.assertEqual(len(summary["nodes"][node.id]["output"]), 4000)
        self.assertTrue(summary["nodes"][node.id]["output_truncated"])
        self.assertIsNone(summary["nodes"][node.id]["error"])
        self.assertEqual(summary["nodes"][node.id]["routing"]["effective_agent"], "hermes")

    @patch("dag_engine._run_node")
    def test_code_heavy_sanitized_step_task_routes_directly_to_claude(self, run_node):
        node = dag_engine.DAGNode(
            id="code-analysis",
            description="SANITIZED_INPUT_ONLY: inspect generic code structure",
            agent="opencode",
            model="stepfun",
            max_retries=0,
            metadata={
                "privacy_scope": "sanitized",
                "external_payload": True,
                "capability_class": "sanitized_code_analysis",
            },
        )

        dag_engine._execute_with_retry(node)

        self.assertEqual(node.agent, "claude-code")
        self.assertEqual(run_node.call_count, 1)
        self.assertEqual(node.metadata["routing_events"][0]["kind"], "capability_route")

    @patch("dag_engine._run_node")
    def test_step_planner_falls_back_to_claude_after_schema_error(self, run_node):
        node = dag_engine.DAGNode(
            id="review",
            description="SANITIZED_INPUT_ONLY: review generic constraints",
            agent="opencode",
            model="stepfun",
            max_retries=0,
            metadata={
                "privacy_scope": "sanitized",
                "external_payload": True,
                "capability_class": "sanitized_adversarial_review",
                "fallback_agent": "claude-code",
                "fallback_on": ["schema_error"],
            },
        )

        def execute(current, _env=None):
            if current.agent == "opencode":
                current.status = "failed"
                current.metadata["_last_failure_kind"] = "schema_error"
                raise RuntimeError("schema rejected")
            current.status = "completed"
            current.result = '{"ok":true}'
            return current.result

        run_node.side_effect = execute
        dag_engine._execute_with_retry(node)

        self.assertEqual(node.status, "completed")
        self.assertEqual(node.agent, "claude-code")
        self.assertEqual(run_node.call_count, 2)
        event = node.metadata["routing_events"][0]
        self.assertEqual(event["kind"], "failure_fallback")
        self.assertEqual(event["reason"], "schema_error")

    @patch("dag_engine._run_node")
    def test_step_planner_does_not_fallback_on_configuration_error(self, run_node):
        node = dag_engine.DAGNode(
            id="review",
            description="SANITIZED_INPUT_ONLY: review generic constraints",
            agent="opencode",
            model="stepfun",
            max_retries=0,
            metadata={
                "privacy_scope": "sanitized",
                "external_payload": True,
                "fallback_agent": "claude-code",
                "fallback_on": ["schema_error", "execution_error", "timeout"],
            },
        )

        def fail(current, _env=None):
            current.status = "failed"
            current.metadata["_last_failure_kind"] = "configuration_error"
            raise RuntimeError("invalid privacy configuration")

        run_node.side_effect = fail
        dag_engine._execute_with_retry(node)

        self.assertEqual(node.agent, "opencode")
        self.assertEqual(run_node.call_count, 1)
        self.assertFalse(node.metadata.get("fallback_used", False))

    @patch("dag_engine._run_node")
    def test_pre_execution_failure_cannot_remain_pending(self, run_node):
        node = dag_engine.DAGNode(
            id="review",
            description="review constraints",
            agent="opencode",
            model="stepfun",
            max_retries=0,
            metadata={"privacy_scope": "sanitized", "external_payload": True},
        )
        run_node.side_effect = RuntimeError(
            "sandbox create failed --env STEP_API_KEY=must-not-leak"
        )

        with self.assertLogs("dag_engine", level="ERROR") as captured:
            dag_engine._execute_with_retry(node)

        self.assertEqual(node.status, "failed")
        self.assertIn("sandbox create failed", node.error)
        self.assertNotIn("must-not-leak", node.error)
        self.assertNotIn("must-not-leak", "\n".join(captured.output))
        self.assertIsNotNone(node.completed_at)

    def test_routing_audit_survives_durable_resume(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            store = dag_engine.DAGStore(f"{tmpdir}/dag.db")
            store.open()
            node = dag_engine.DAGNode(
                id="review", description="review", agent="claude-code", model="stepfun"
            )
            node.status = "completed"
            node.result = "ok"
            node.metadata.update({
                "primary_agent": "opencode",
                "effective_agent": "claude-code",
                "routing_events": [{
                    "kind": "failure_fallback", "from_agent": "opencode",
                    "to_agent": "claude-code", "model": "stepfun",
                    "reason": "schema_error", "at": "2026-07-21T00:00:00Z",
                }],
            })
            state = dag_engine.DAGState(
                nodes={node.id: node}, edges={node.id: []}, indegree={node.id: 0},
                group_id="routing-test",
            )
            store.save_run(state)

            restored = dag_engine.DAGNode(
                id="review", description="review", agent="opencode", model="stepfun"
            )
            loaded = store.load_run("routing-test", {restored.id: restored})
            store.close()

        self.assertIsNotNone(loaded)
        self.assertEqual(restored.status, "completed")
        self.assertEqual(restored.agent, "claude-code")
        self.assertEqual(restored.metadata["primary_agent"], "opencode")
        self.assertEqual(restored.metadata["routing_events"][0]["reason"], "schema_error")

    def test_task_list_preserves_privacy_metadata(self):
        nodes = dag_engine.dag_from_task_list([{
            "id": "advisor",
            "description": "Review sanitized geometry evidence.",
            "agent": "claude-code",
            "model": "stepfun",
            "metadata": {"privacy_scope": "sanitized", "external_payload": True},
        }])

        self.assertEqual(nodes[0].metadata["privacy_scope"], "sanitized")
        self.assertIs(nodes[0].metadata["external_payload"], True)

    @patch("agentd_core.model_config_get", return_value={"sandbox": False})
    @patch("agentd_core.AgentdDB")
    def test_external_model_requires_sanitized_contract(self, _db_class, _model_config_get):
        node = dag_engine.DAGNode(
            id="advisor", description="Review evidence.", agent="claude-code", model="stepfun"
        )

        with self.assertRaisesRegex(ValueError, "sanitized privacy contract"):
            dag_engine._make_run_command(node)

    @patch("agentd_core.model_config_get", return_value={"sandbox": False})
    @patch("agentd_core.AgentdDB")
    def test_external_handoff_is_redacted_before_step_claude_command(
        self, _db_class, _model_config_get
    ):
        node = dag_engine.DAGNode(
            id="advisor",
            description="SANITIZED_INPUT_ONLY: Review anonymous geometry evidence.",
            agent="claude-code",
            model="stepfun",
            metadata={
                "privacy_scope": "sanitized",
                "external_payload": True,
                "upstream_handoffs": [{
                    "summary": "three convex regions",
                    "source_path": "/private/banana.png",
                    "artifact_sha256": "a" * 64,
                    "preview_url": "https://private.invalid/item",
                }],
            },
        )

        command = dag_engine._make_run_command(node)
        prompt = command[command.index("-p") + 1]
        self.assertIn("three convex regions", prompt)
        self.assertNotIn("/private/banana.png", prompt)
        self.assertNotIn("private.invalid", prompt)
        self.assertNotIn("a" * 64, prompt)
        self.assertGreaterEqual(prompt.count("[redacted]"), 3)
        self.assertEqual(command[0], "sh")
        self.assertIn("exec claude", command[2])

    @patch("agentd_core.model_config_get", return_value={"sandbox": False})
    @patch("agentd_core.AgentdDB")
    def test_step_opencode_uses_native_stepfun_provider(self, _db_class, _model_config_get):
        node = dag_engine.DAGNode(
            id="audit",
            description="SANITIZED_INPUT_ONLY: Audit generic constraints.",
            agent="opencode",
            model="stepfun",
            metadata={"privacy_scope": "sanitized", "external_payload": True},
        )

        command = dag_engine._make_run_command(node)
        self.assertIn("stepfun/step-3.7-flash", command)
        self.assertNotIn("openrouter", " ".join(command))

    @patch("agentd_core.model_config_get", return_value={"sandbox": True})
    @patch("agentd_core.AgentdDB")
    def test_step_claude_uses_dedicated_provider_without_raw_anthropic_credentials(
        self, _db_class, _model_config_get
    ):
        node = dag_engine.DAGNode(
            id="advisor",
            description="SANITIZED_INPUT_ONLY: Review anonymous evidence.",
            agent="claude-code",
            model="stepfun",
            metadata={
                "privacy_scope": "sanitized",
                "external_payload": True,
                "sandbox_env": {
                    "ANTHROPIC_API_KEY": "must-not-reach-sandbox",
                    "ANTHROPIC_AUTH_TOKEN": "must-not-reach-sandbox",
                    "ANTHROPIC_BASE_URL": "https://api.stepfun.com",
                },
            },
        )

        command = dag_engine._make_run_command(node)

        provider_index = command.index("--provider")
        self.assertEqual(command[provider_index + 1], "stepfun-claude")
        rendered = " ".join(command)
        self.assertNotIn("ANTHROPIC_API_KEY=", rendered)
        self.assertNotIn("ANTHROPIC_AUTH_TOKEN=", rendered)
        self.assertIn("ANTHROPIC_BASE_URL=https://api.stepfun.com", command)
        self.assertIn("ANTHROPIC_CUSTOM_HEADERS", rendered)
        self.assertIn("exec claude", rendered)
        self.assertIn("$ANTHROPIC_AUTH_TOKEN", rendered)
        self.assertNotIn("must-not-reach-sandbox", rendered)

    @patch("dag_engine._make_run_command")
    @patch("dag_engine.subprocess.run")
    @patch("agentd_core.model_config_apply")
    def test_timeout_error_never_serializes_secret_command(
        self, model_config_apply, subprocess_run, make_run_command
    ):
        secret = "do-not-leak-this-secret"
        model_config_apply.return_value = {"STEP_API_KEY": secret}
        make_run_command.return_value = ["runner", "--env", f"STEP_API_KEY={secret}"]
        subprocess_run.side_effect = subprocess.TimeoutExpired(
            make_run_command.return_value, timeout=60
        )
        node = dag_engine.DAGNode(
            id="timeout", description="test", agent="claude-code", model="stepfun",
            metadata={"privacy_scope": "sanitized", "external_payload": True},
        )

        with self.assertRaisesRegex(RuntimeError, "Timeout after") as raised:
            dag_engine._run_node(node)

        self.assertNotIn(secret, str(raised.exception))
        self.assertNotIn(secret, node.error or "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
