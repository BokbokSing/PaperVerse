from __future__ import annotations

from lowpoly_agent.contracts import load_schema_set, new_id, validate_event


def test_product_schema_set_is_complete(settings) -> None:
    schemas = load_schema_set(settings.contracts_root)
    assert set(schemas) == {
        "agent_capabilities.v1.json",
        "hermes_run_result.v1.json",
        "human_review_task.v1.json",
        "human_review_decision.v1.json",
        "agent_command.v1.json",
        "agent_decision_command.v1.json",
        "agent_event.v1.json",
        "decision_trace.v1.json",
        "project_run.v1.json",
        "user_decision.v1.json",
        "viewer_manifest.v1.json",
        "visual_evidence.v1.json",
    }
    assert all(item.get("$schema") for item in schemas.values())


def test_ids_and_structured_event() -> None:
    assert new_id("run").startswith("run_")
    event = validate_event({"event_type": "decision", "stage": "inspect_3d", "payload": {"decision": "continue"}})
    assert event["agent_role"] == "system"
    assert event["attempt"] == 1
