from __future__ import annotations

import pytest

from lowpoly_agent.contracts import ContractError
from lowpoly_agent.event_store import EventStore
from lowpoly_agent.orchestrator import WorkbenchOrchestrator
from lowpoly_agent.project_store import ProjectStore


def test_human_review_controls_rerun_and_diagnostic_continuation(settings) -> None:
    projects = ProjectStore(settings.state_root)
    project = projects.create_project(mode="text", prompt="gem", sources=[])
    run = projects.create_run(project["project_id"])
    events = EventStore(settings.state_root)
    orchestrator = WorkbenchOrchestrator(projects, events)

    reviewed = orchestrator.open_human_review(
        run["run_id"],
        stage="provide_object",
        gate_ids=["subject-mask"],
        artifact_ids=["mask-report"],
        diagnostics=["subject boundary is incomplete"],
    )
    review = reviewed["review_tasks"][-1]
    assert reviewed["status"] == "awaiting_human_review"
    with pytest.raises(ContractError, match="human note"):
        orchestrator.apply_user_decision(
            run["run_id"],
            {"action": "rerun", "stage": "provide_object", "review_id": review["review_id"]},
        )

    rerun = orchestrator.apply_user_decision(
        run["run_id"],
        {
            "action": "rerun",
            "stage": "provide_object",
            "review_id": review["review_id"],
            "note": "Use the complete subject silhouette and exclude the support.",
        },
    )
    assert rerun["attempts"]["provide_object"] == 2
    assert rerun["review_tasks"][-1]["resolution"] == "rerun_requested"

    reviewed = orchestrator.open_human_review(
        run["run_id"], stage="provide_object", gate_ids=["subject-mask-attempt-2"]
    )
    review = reviewed["review_tasks"][-1]
    continued = orchestrator.apply_user_decision(
        run["run_id"],
        {
            "action": "continue_diagnostic",
            "stage": "provide_object",
            "review_id": review["review_id"],
            "note": "Continue only to inspect downstream diagnostic output.",
        },
    )
    assert continued["current_stage"] == "confirm_subject"
    assert continued["final_claim_level"] == "diagnostic"
    assert continued["review_tasks"][-1]["resolution"] == "continued_diagnostic"


def test_final_gate_cannot_be_overridden_by_user(settings) -> None:
    projects = ProjectStore(settings.state_root)
    project = projects.create_project(mode="text", prompt="gem", sources=[])
    run = projects.create_run(project["project_id"])
    events = EventStore(settings.state_root)
    orchestrator = WorkbenchOrchestrator(projects, events)
    projects.update_run(run["run_id"], {"current_stage": "print_assemble", "status": "awaiting_approval"})
    with pytest.raises(ContractError):
        orchestrator.apply_user_decision(run["run_id"], {"action": "approve", "stage": "print_assemble"})
    projects.update_run(
        run["run_id"],
        {
            "quality_gates": [
                {"gate_id": "final", "stage": "print_assemble", "status": "passed", "required": True}
            ]
        },
    )
    final = orchestrator.apply_user_decision(
        run["run_id"], {"action": "approve", "stage": "print_assemble"}
    )
    assert final["status"] == "completed"
