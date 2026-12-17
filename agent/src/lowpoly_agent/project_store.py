from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from .contracts import ContractError, new_id, require_id, utc_now


class ProjectStore:
    def __init__(self, state_root: Path):
        self.root = state_root.resolve()
        self.projects_root = self.root / "projects"
        self.runs_root = self.root / "runs"
        self.projects_root.mkdir(parents=True, exist_ok=True)
        self.runs_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def create_project(
        self,
        *,
        mode: str,
        prompt: str,
        sources: list[dict[str, Any]],
        manufacturing_route: str = "template",
        include_cross_view_cartoon: bool = False,
    ) -> dict[str, Any]:
        if mode not in {"text", "images", "video", "advanced"}:
            raise ContractError("mode must be text, images, video, or advanced")
        if manufacturing_route not in {"template", "vsa_layer_a", "partfield_mc", "house_v22"}:
            raise ContractError(
                "manufacturing_route must be template, vsa_layer_a, partfield_mc, or house_v22"
            )
        if include_cross_view_cartoon and manufacturing_route == "house_v22":
            raise ContractError("cross-view cartoon is not supported for house_v22")
        project_id = new_id("project")
        now = utc_now()
        project = {
            "schema_version": "1.0",
            "project_id": project_id,
            "mode": mode,
            "prompt": prompt.strip(),
            "manufacturing_route": manufacturing_route,
            "include_cross_view_cartoon": bool(include_cross_view_cartoon),
            "sources": sources,
            "active_run_id": None,
            "created_at": now,
            "updated_at": now,
        }
        with self._lock:
            self._write(self._project_path(project_id), project)
        return project

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        require_id(project_id, "project_id")
        return self._read(self._project_path(project_id))

    def list_projects(self) -> list[dict[str, Any]]:
        projects: list[dict[str, Any]] = []
        for path in sorted(self.projects_root.glob("project_*/project.json")):
            payload = self._read(path)
            if isinstance(payload, dict):
                projects.append(payload)
        return projects

    def update_project(self, project_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            project = self.get_project(project_id)
            if not project:
                raise ContractError("project not found")
            immutable = {"project_id", "created_at", "schema_version"}
            for key, value in updates.items():
                if key not in immutable:
                    project[key] = value
            project["updated_at"] = utc_now()
            self._write(self._project_path(project_id), project)
            return project

    def create_run(self, project_id: str, *, execution_profile: str = "mac_local") -> dict[str, Any]:
        project = self.get_project(project_id)
        if not project:
            raise ContractError("project not found")
        if execution_profile not in {"mac_local", "dgx_cuda"}:
            raise ContractError("execution_profile must be mac_local or dgx_cuda")
        run_id = new_id("run")
        now = utc_now()
        run = {
            "schema_version": "1.0",
            "run_id": run_id,
            "project_id": project_id,
            "status": "preparing",
            "current_stage": "provide_object",
            "execution_profile": execution_profile,
            "attempts": {"provide_object": 1},
            "gateway_jobs": [],
            "artifacts": [],
            "quality_gates": [],
            "review_tasks": [],
            "execution_policy": {
                "automatic_stage_attempt_limit": 1,
                "automatic_repair_enabled": execution_profile == "dgx_cuda",
                "max_agentic_repair_rounds": 2 if execution_profile == "dgx_cuda" else 0,
                "failed_gate_action": "continue_diagnostic",
            },
            "agentic_loop": {
                "round": 0,
                "max_rounds": 2 if execution_profile == "dgx_cuda" else 0,
                "status": "idle",
                "history": [],
            },
            "final_claim_level": "diagnostic",
            "created_at": now,
            "updated_at": now,
        }
        with self._lock:
            self._write(self._run_path(run_id), run)
            project["active_run_id"] = run_id
            project["updated_at"] = now
            self._write(self._project_path(project_id), project)
        return run

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        require_id(run_id, "run_id")
        return self._read(self._run_path(run_id))

    def list_runs(self) -> list[dict[str, Any]]:
        runs: list[dict[str, Any]] = []
        for path in sorted(self.runs_root.glob("run_*.json")):
            payload = self._read(path)
            if isinstance(payload, dict):
                runs.append(payload)
        return runs

    def update_run(self, run_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            run = self.get_run(run_id)
            if not run:
                raise ContractError("run not found")
            immutable = {"run_id", "project_id", "created_at", "schema_version"}
            changed = False
            for key, value in updates.items():
                if key not in immutable and run.get(key) != value:
                    run[key] = value
                    changed = True
            if not changed:
                return run
            run["updated_at"] = utc_now()
            self._write(self._run_path(run_id), run)
            return run

    def project_upload_root(self, project_id: str) -> Path:
        require_id(project_id, "project_id")
        target = (self.projects_root / project_id / "uploads").resolve()
        if self.projects_root not in target.parents:
            raise ContractError("invalid upload root")
        target.mkdir(parents=True, exist_ok=True)
        return target

    def _project_path(self, project_id: str) -> Path:
        return self.projects_root / project_id / "project.json"

    def _run_path(self, run_id: str) -> Path:
        return self.runs_root / f"{run_id}.json"

    @staticmethod
    def _read(path: Path) -> dict[str, Any] | None:
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _write(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)
