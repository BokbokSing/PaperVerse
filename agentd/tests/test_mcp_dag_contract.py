#!/usr/bin/env python3
import importlib.util
import threading
import unittest
from pathlib import Path


def load_server_module():
    path = Path(__file__).resolve().parents[1] / "mcp-server.py"
    spec = importlib.util.spec_from_file_location("agentd_mcp_server_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestMCPDagContract(unittest.TestCase):
    def test_dag_create_preserves_privacy_and_routing_metadata(self):
        module = load_server_module()
        server = module.AgentdServer.__new__(module.AgentdServer)
        server._dags = {}
        server._dag_lock = threading.Lock()
        server._dag_threads = {}
        metadata = {
            "privacy_scope": "sanitized",
            "external_payload": True,
            "fallback_agent": "claude-code",
        }

        result = server._dag_create({
            "dag_id": "contract-test",
            "tasks": [{
                "id": "review",
                "description": "SANITIZED_INPUT_ONLY: review constraints",
                "agent": "opencode",
                "model": "stepfun",
                "metadata": metadata,
            }],
        })

        self.assertEqual(result["total_nodes"], 1)
        node = server._dags["contract-test"].nodes["review"]
        self.assertEqual(node.metadata, metadata)

    def test_tool_schema_advertises_metadata_and_output_schema(self):
        module = load_server_module()
        tool = next(item for item in module.ALL_TOOLS if item["name"] == "agentd_dag_create")
        task_properties = tool["inputSchema"]["properties"]["tasks"]["items"]["properties"]

        self.assertIn("metadata", task_properties)
        self.assertIn("output_schema", task_properties)


if __name__ == "__main__":
    unittest.main()
