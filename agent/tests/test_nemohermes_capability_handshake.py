from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterator

from lowpoly_agent.agent_adapter import AgentAdapterError
from lowpoly_agent.config import AgentSettings
from lowpoly_agent.service import AgentWorkbenchService


class FakeNemoHermesAdapter:
    def __init__(self, *, model: str = "qwen-local", missing_server: str = ""):
        self.model = model
        self.missing_server = missing_server
        self.commands: list[dict[str, Any]] = []
        self.product_run_id = ""

    @property
    def available(self) -> bool:
        return True

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "role": "nemohermes_dag",
            "status": "available",
            "model": self.model,
            "inference_backend": "local_vllm",
            "diagnostics": [],
        }

    def capabilities(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "role": "hermes_agent",
            "agent_id": "nemohermes:hermes-agentd",
            "registration_mode": "agentd_dynamic",
            "model": self.model,
            "inference_backend": "local_vllm",
            "dag": {
                "enabled": True,
                "worker_agents": ["hermes", "claude-code", "codex", "opencode"],
                "worker_model": self.model,
            },
            "tools": [],
            "diagnostics": [],
        }

    def toolsets(self) -> dict[str, Any]:
        return {"object": "list", "platform": "nemohermes", "data": []}

    def probe_mcp_runtime(self, mcp_server: str, required_tools: tuple[str, ...]) -> dict[str, Any]:
        if mcp_server == self.missing_server:
            raise AgentAdapterError(f"NemoHermes MCP test failed for {mcp_server}")
        return {"mcp_server": mcp_server, "required_tools": list(required_tools), "connected": True}

    def dispatch(self, command: dict[str, Any]) -> dict[str, Any]:
        self.commands.append(command)
        self.product_run_id = str(command["run_id"])
        return {"run_id": "nemoclaw-test1234", "status": "queued"}

    def submit_decision(self, external_run_id: str, command: dict[str, Any]) -> dict[str, Any]:
        del external_run_id
        return self.dispatch(command)

    def stream_events(self, external_run_id: str) -> Iterator[dict[str, Any]]:
        result = {
            "schema_version": "1.0",
            "project_id": "project-test",
            "run_id": self.product_run_id,
            "status": "failed",
            "summary": "No productive domain stage was available in the test fixture.",
            "gateway_job_ids": [],
            "quality_gate_passed": False,
            "claim_level": "diagnostic",
            "diagnostics": ["test terminal"],
        }
        yield {
            "event": "run.completed",
            "run_id": external_run_id,
            "status": "completed",
            "output": json.dumps(result),
        }

    def run_status(self, external_run_id: str) -> dict[str, Any]:
        del external_run_id
        return {"status": "running"}


def _settings(tmp_path: Path, gateway: str) -> AgentSettings:
    root = Path(__file__).resolve().parents[1]
    return AgentSettings(
        agent_root=root,
        state_root=tmp_path / "state",
        web_root=root / "web",
        contracts_root=root / "contracts" / "schemas",
        tool_gateway_url=gateway,
        nemohermes_path=tmp_path / "nemohermes.js",
        agentd_model="qwen-local",
        event_ingress_token="event-secret",
    )


def test_local_qwen_dag_and_both_mcp_servers_are_attested(tmp_path: Path, fake_gateway: str) -> None:
    service = AgentWorkbenchService(_settings(tmp_path, fake_gateway))
    fake = FakeNemoHermesAdapter()
    service.agent = fake
    capabilities = service.capabilities(verify_runtime=True)
    assert capabilities["capability_closure"]["all_tools_available"] is True
    assert capabilities["agent"]["registration_mode"] == "agentd_dynamic"
    attestation = service.attest_agent()
    assert attestation["status"] == "available"
    assert attestation["agent"]["worker_model"] == "qwen-local"
    assert set(attestation["agent"]["runtime_attestations"]) == {"agentd", "lowpoly_papercraft"}


def test_run_dispatch_uses_nemohermes_adapter_after_local_attestation(tmp_path: Path, fake_gateway: str) -> None:
    service = AgentWorkbenchService(_settings(tmp_path, fake_gateway))
    fake = FakeNemoHermesAdapter()
    service.agent = fake
    project = service.create_project(mode="text", prompt="real paper box", files=[])
    run = service.start_run(project["project_id"], execution_profile="dgx_cuda")
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and not fake.commands:
        time.sleep(0.02)
    assert fake.commands
    command = fake.commands[0]
    assert command["run_id"] == run["run_id"]
    assert command["execution_profile"] == "dgx_cuda"
    assert command["permitted_tool_specs"]


def test_non_qwen_worker_model_is_rejected(tmp_path: Path, fake_gateway: str) -> None:
    service = AgentWorkbenchService(_settings(tmp_path, fake_gateway))
    service.agent = FakeNemoHermesAdapter(model="cloud-model")
    capabilities = service.capabilities(verify_runtime=True)
    assert capabilities["capability_closure"]["all_tools_available"] is False
    assert "qwen-local" in " ".join(capabilities["agent"]["diagnostics"])


def test_missing_agentd_mcp_blocks_dispatch(tmp_path: Path, fake_gateway: str) -> None:
    service = AgentWorkbenchService(_settings(tmp_path, fake_gateway))
    fake = FakeNemoHermesAdapter(missing_server="agentd")
    service.agent = fake
    capabilities = service.capabilities(verify_runtime=True)
    assert capabilities["capability_closure"]["all_tools_available"] is False
    assert "agentd" in " ".join(capabilities["agent"]["diagnostics"])
