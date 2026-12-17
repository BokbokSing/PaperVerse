from __future__ import annotations

from lowpoly_agent.gateway_client import GatewayClient


def test_gateway_client_submit_and_reconcile(fake_gateway) -> None:
    client = GatewayClient(fake_gateway, poll_seconds=0.01)
    assert client.health()["ok"] is True
    submitted = client.submit({"tool": "system.preflight"})
    assert submitted["job_id"] == "job_fake1234"
    assert client.wait(submitted["job_id"], timeout=1)["status"] == "succeeded"

