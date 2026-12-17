from __future__ import annotations

import json

import pytest

from lowpoly_agent.contracts import ContractError
from lowpoly_agent.decision_store import DecisionStore


def test_decisions_are_append_only_and_hash_chained(settings) -> None:
    store = DecisionStore(settings.state_root)
    first = store.append(
        "run_immutable1",
        decision={"action": "rerun", "stage": "inspect_3d", "note": "use candidate B"},
        resulting_status="preparing",
        resulting_stage="inspect_3d",
    )
    second = store.append(
        "run_immutable1",
        decision={"action": "stop", "stage": "inspect_3d"},
        resulting_status="cancelled",
        resulting_stage="inspect_3d",
    )
    assert second["previous_decision_sha256"] == first["sha256"]
    assert [item["sequence"] for item in store.list("run_immutable1")] == [1, 2]

    path = next((settings.state_root / "decisions" / "run_immutable1").glob("000001_*.json"))
    payload = json.loads(path.read_text())
    payload["note"] = "tampered"
    path.write_text(json.dumps(payload))
    with pytest.raises(ContractError, match="integrity check failed"):
        store.list("run_immutable1")
