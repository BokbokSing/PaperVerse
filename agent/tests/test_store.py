from __future__ import annotations

from lowpoly_agent.event_store import EventStore
from lowpoly_agent.project_store import ProjectStore


def test_project_run_persistence_and_event_order(settings) -> None:
    store = ProjectStore(settings.state_root)
    project = store.create_project(mode="text", prompt="box", sources=[])
    run = store.create_run(project["project_id"])
    events = EventStore(settings.state_root)
    first = events.append(run["run_id"], {"event_type": "plan", "stage": "provide_object", "payload": {}})
    second = events.append(run["run_id"], {"event_type": "diagnostic", "stage": "provide_object", "payload": {}})
    assert [first["sequence"], second["sequence"]] == [1, 2]
    assert ProjectStore(settings.state_root).get_run(run["run_id"])["status"] == "preparing"
    assert [item["event_id"] for item in EventStore(settings.state_root).list(run["run_id"])] == [first["event_id"], second["event_id"]]


def test_run_update_timestamp_changes_only_for_semantic_updates(settings) -> None:
    store = ProjectStore(settings.state_root)
    project = store.create_project(mode="text", prompt="stable order", sources=[])
    run = store.create_run(project["project_id"])

    unchanged = store.update_run(run["run_id"], {"status": run["status"]})
    assert unchanged["updated_at"] == run["updated_at"]

    changed = store.update_run(run["run_id"], {"status": "running"})
    assert changed["status"] == "running"
    assert changed["updated_at"] != run["updated_at"]
