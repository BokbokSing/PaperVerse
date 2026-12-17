from __future__ import annotations

from typing import Any

from .contracts import ContractError, STAGES, new_id, utc_now
from .event_store import EventStore
from .decision_store import DecisionStore
from .project_store import ProjectStore


class WorkbenchOrchestrator:
    def __init__(self, projects: ProjectStore, events: EventStore, decisions: DecisionStore | None = None):
        self.projects = projects
        self.events = events
        self.decisions = decisions

    def open_human_review(
        self,
        run_id: str,
        *,
        stage: str,
        gate_ids: list[str] | None = None,
        artifact_ids: list[str] | None = None,
        diagnostics: list[str] | None = None,
        title: str = "Quality evidence requires human review",
        summary: str = "The automatic stage execution stopped at a quality gate.",
    ) -> dict[str, Any]:
        run = self.projects.get_run(run_id)
        if not run:
            raise ContractError("run not found")
        if stage not in STAGES:
            raise ContractError("invalid review stage")
        attempt = int((run.get("attempts") or {}).get(stage, 1))
        tasks = list(run.get("review_tasks") or [])
        active = next(
            (
                item
                for item in reversed(tasks)
                if item.get("status") == "open"
                and item.get("stage") == stage
                and int(item.get("attempt", 1)) == attempt
            ),
            None,
        )
        created = active is None
        if active is None:
            active = {
                "schema_version": "1.0",
                "review_id": new_id("review"),
                "run_id": run_id,
                "stage": stage,
                "attempt": attempt,
                "status": "open",
                "title": title,
                "summary": summary,
                "failed_gate_ids": [],
                "evidence_artifact_ids": [],
                "diagnostics": [],
                "allowed_actions": ["continue_diagnostic", "edit", "select", "rerun", "return", "stop"],
                "created_at": utc_now(),
            }
            tasks.append(active)
        else:
            active["title"] = title or active.get("title")
            active["summary"] = summary or active.get("summary")
        active["failed_gate_ids"] = _merge_strings(active.get("failed_gate_ids"), gate_ids)
        active["evidence_artifact_ids"] = _merge_strings(active.get("evidence_artifact_ids"), artifact_ids)
        active["diagnostics"] = _merge_strings(active.get("diagnostics"), diagnostics)
        updated = self.projects.update_run(
            run_id,
            {
                "status": "awaiting_human_review",
                "current_stage": stage,
                "review_tasks": tasks,
                "final_claim_level": "diagnostic",
            },
        )
        if created:
            self.events.append(
                run_id,
                {
                    "event_type": "approval_request",
                    "agent_role": "quality_reviewer",
                    "stage": stage,
                    "attempt": attempt,
                    "payload": {
                        "title": title,
                        "summary": summary,
                        "review_id": active["review_id"],
                        "failed_gate_ids": active["failed_gate_ids"],
                        "allowed_actions": active["allowed_actions"],
                        "visual_evidence": {
                            "viewer_type": "review",
                            "artifact_ids": active["evidence_artifact_ids"],
                        },
                    },
                },
            )
        return updated

    def apply_user_decision(self, run_id: str, decision: dict[str, Any]) -> dict[str, Any]:
        run = self.projects.get_run(run_id)
        if not run:
            raise ContractError("run not found")
        action = str(decision.get("action", ""))
        allowed = {"approve", "continue_diagnostic", "edit", "select", "rerun", "return", "stop"}
        if action not in allowed:
            raise ContractError(f"unsupported decision action: {action}")
        stage = str(decision.get("stage") or run.get("current_stage") or STAGES[0])
        if stage not in STAGES:
            raise ContractError("invalid decision stage")

        active_review = self._active_review(run, stage)
        review_id = str(decision.get("review_id") or "")
        if review_id and (not active_review or active_review.get("review_id") != review_id):
            raise ContractError("human review task is no longer active")

        updates: dict[str, Any] = {}
        if action == "stop":
            updates["status"] = "cancelled"
            updates["review_tasks"] = self._resolve_review(run, active_review, "stopped", decision)
        elif action in {"rerun", "edit"}:
            if not self._has_human_remediation(decision):
                raise ContractError("quality rerun requires a human note, edited constraints, or selected candidate")
            attempts = dict(run.get("attempts") or {})
            attempts[stage] = int(attempts.get(stage, 1)) + 1
            updates.update(
                status="preparing",
                current_stage=stage,
                attempts=attempts,
                review_tasks=self._resolve_review(run, active_review, "rerun_requested", decision),
                last_human_remediation={
                    "stage": stage,
                    "attempt": attempts[stage],
                    "constraints": decision.get("constraints") or {},
                    "selected_candidate": decision.get("selected_candidate"),
                    "note": str(decision.get("note") or ""),
                    "created_at": utc_now(),
                },
            )
        elif action == "continue_diagnostic":
            if not active_review:
                raise ContractError("diagnostic continuation requires an active human review task")
            continuations = list(run.get("diagnostic_continuations") or [])
            continuations.append(
                {
                    "review_id": active_review["review_id"],
                    "stage": stage,
                    "attempt": int(active_review.get("attempt", 1)),
                    "note": str(decision.get("note") or ""),
                    "created_at": utc_now(),
                }
            )
            updates.update(
                review_tasks=self._resolve_review(run, active_review, "continued_diagnostic", decision),
                diagnostic_continuations=continuations,
                final_claim_level="diagnostic",
            )
            current_index = STAGES.index(stage)
            if current_index == len(STAGES) - 1:
                updates.update(status="completed", current_stage=stage)
            else:
                updates.update(status="running", current_stage=STAGES[current_index + 1])
        elif action == "return":
            target = str(decision.get("target_stage", ""))
            if target not in STAGES or STAGES.index(target) >= STAGES.index(stage):
                raise ContractError("return target must be an earlier stage")
            updates.update(
                status="preparing",
                current_stage=target,
                invalidated_after=target,
                review_tasks=self._resolve_review(run, active_review, "returned", decision),
            )
        elif action == "select":
            if decision.get("selected_candidate") in (None, ""):
                raise ContractError("select requires selected_candidate")
            selections = dict(run.get("selected_candidates") or {})
            selections[stage] = decision.get("selected_candidate")
            updates.update(
                status="running",
                current_stage=stage,
                selected_candidates=selections,
                review_tasks=self._resolve_review(run, active_review, "candidate_selected", decision),
            )
        else:
            if active_review or self._stage_has_failed_required_gate(run, stage):
                raise ContractError("failed required gates cannot be approved; choose a human review action")
            current_index = STAGES.index(stage)
            if current_index == len(STAGES) - 1:
                if not self._final_gate_passed(run, stage):
                    raise ContractError("final approval requires persisted passing quality gates")
                updates.update(status="completed", final_claim_level="fabrication_ready")
            else:
                updates.update(status="running", current_stage=STAGES[current_index + 1])

        updated = self.projects.update_run(run_id, updates)
        immutable_decision = None
        if self.decisions is not None:
            immutable_decision = self.decisions.append(
                run_id,
                decision={**decision, "stage": stage, "review_id": active_review.get("review_id") if active_review else None},
                resulting_status=str(updated["status"]),
                resulting_stage=str(updated["current_stage"]),
            )
            refs = list(updated.get("human_decision_refs") or [])
            refs.append({
                "decision_id": immutable_decision["decision_id"],
                "sequence": immutable_decision["sequence"],
                "sha256": immutable_decision["sha256"],
            })
            updated = self.projects.update_run(run_id, {"human_decision_refs": refs})
        self.events.append(
            run_id,
            {
                "event_type": "user_decision",
                "agent_role": "user",
                "stage": stage,
                "attempt": int(updated.get("attempts", {}).get(stage, 1)),
                "payload": {
                    "action": action,
                    "selected_candidate": decision.get("selected_candidate"),
                    "constraints": decision.get("constraints") or {},
                    "note": str(decision.get("note", "")),
                    "review_id": active_review.get("review_id") if active_review else None,
                    "resulting_status": updated["status"],
                    "resulting_stage": updated["current_stage"],
                    "decision_id": immutable_decision.get("decision_id") if immutable_decision else None,
                    "decision_sha256": immutable_decision.get("sha256") if immutable_decision else None,
                },
            },
        )
        return updated

    @staticmethod
    def _active_review(run: dict[str, Any], stage: str) -> dict[str, Any] | None:
        return next(
            (
                item
                for item in reversed(run.get("review_tasks") or [])
                if item.get("status") == "open" and item.get("stage") == stage
            ),
            None,
        )

    @staticmethod
    def _has_human_remediation(decision: dict[str, Any]) -> bool:
        return bool(
            str(decision.get("note") or "").strip()
            or decision.get("constraints")
            or decision.get("selected_candidate") not in (None, "")
        )

    @staticmethod
    def _resolve_review(
        run: dict[str, Any],
        active_review: dict[str, Any] | None,
        resolution: str,
        decision: dict[str, Any],
    ) -> list[dict[str, Any]]:
        tasks = list(run.get("review_tasks") or [])
        if not active_review:
            return tasks
        for task in tasks:
            if task.get("review_id") != active_review.get("review_id"):
                continue
            task.update(
                status="cancelled" if resolution == "stopped" else "resolved",
                resolution=resolution,
                resolved_by="user",
                resolution_note=str(decision.get("note") or ""),
                resolved_at=utc_now(),
            )
        return tasks

    @staticmethod
    def _stage_has_failed_required_gate(run: dict[str, Any], stage: str) -> bool:
        return any(
            gate.get("stage") == stage
            and bool(gate.get("required", True))
            and str(gate.get("status") or "").lower() != "passed"
            for gate in run.get("quality_gates") or []
        )

    @staticmethod
    def _final_gate_passed(run: dict[str, Any], stage: str) -> bool:
        latest: dict[str, dict[str, Any]] = {}
        for gate in run.get("quality_gates") or []:
            if gate.get("stage") == stage and bool(gate.get("required", True)):
                latest[str(gate.get("gate_id") or gate.get("event_id") or len(latest))] = gate
        return bool(latest) and all(str(gate.get("status", "")).lower() == "passed" for gate in latest.values())


def _merge_strings(existing: Any, incoming: list[str] | None) -> list[str]:
    values = [str(value) for value in (existing or []) if str(value)]
    values.extend(str(value) for value in (incoming or []) if str(value))
    return list(dict.fromkeys(values))
