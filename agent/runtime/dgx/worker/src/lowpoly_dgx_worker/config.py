from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class WorkerSettings:
    project_root: Path
    bindings_path: Path
    state_root: Path
    artifact_root: Path
    allowed_input_roots: tuple[Path, ...]
    token: str = ""
    public_base_url: str = "http://127.0.0.1:8791"
    max_workers: int = 1
    max_request_bytes: int = 2 * 1024 * 1024
    max_log_bytes: int = 2 * 1024 * 1024
    role: str = "orchestrator"
    provider_id: str = ""
    provider_registry_path: Path | None = None
    provider_poll_seconds: float = 0.5
    provider_timeout_seconds: float = 60 * 60
    max_provider_artifact_bytes: int = 2 * 1024 * 1024 * 1024
    runtime_profile: str = "dgx_cuda"
    agentd_execution_provider: bool = False

    @classmethod
    def from_env(cls) -> "WorkerSettings":
        project_root = Path(os.environ.get("LOWPOLY_PROJECT_ROOT", "/workspace/low-poly")).resolve()
        artifact_root = Path(os.environ.get("LOWPOLY_ARTIFACT_ROOT", "/var/lib/lowpoly-artifacts")).resolve()
        input_value = os.environ.get("LOWPOLY_INPUT_ROOT", "/var/lib/lowpoly-inputs")
        roots = tuple(Path(item).resolve() for item in input_value.split(os.pathsep) if item)
        role = os.environ.get("LOWPOLY_WORKER_ROLE", "orchestrator").strip().lower()
        if role not in {"orchestrator", "provider"}:
            raise ValueError("LOWPOLY_WORKER_ROLE must be orchestrator or provider")
        provider_id = os.environ.get("LOWPOLY_PROVIDER_ID", "").strip()
        if role == "provider" and not provider_id:
            raise ValueError("LOWPOLY_PROVIDER_ID is required for provider role")
        runtime_profile = os.environ.get("LOWPOLY_WORKER_PROFILE", "dgx_cuda").strip().lower()
        if runtime_profile not in {"mac_local", "dgx_cuda"}:
            raise ValueError("LOWPOLY_WORKER_PROFILE must be mac_local or dgx_cuda")
        runtime_root = project_root / ("agent/runtime/mac" if runtime_profile == "mac_local" else "agent/runtime/dgx")
        binding_suffix = "mps.v1.json" if runtime_profile == "mac_local" else "cuda.v1.json"
        default_bindings = runtime_root / ("tool_bindings.mps.v1.json" if runtime_profile == "mac_local" else "tool_bindings.cuda.v1.json")
        if role == "provider":
            default_bindings = runtime_root / f"provider_bindings/{provider_id}.{binding_suffix}"
        default_registry = runtime_root / ("provider_registry.mps.v1.json" if runtime_profile == "mac_local" else "provider_registry.cuda.v1.json")
        return cls(
            project_root=project_root,
            bindings_path=Path(os.environ.get("LOWPOLY_DGX_TOOL_BINDINGS", default_bindings)).resolve(),
            state_root=Path(os.environ.get("LOWPOLY_WORKER_STATE_ROOT", "/var/lib/lowpoly-worker")).resolve(),
            artifact_root=artifact_root,
            allowed_input_roots=(*roots, artifact_root),
            token=os.environ.get("LOWPOLY_WORKER_TOKEN", ""),
            public_base_url=os.environ.get("LOWPOLY_WORKER_PUBLIC_BASE_URL", "http://127.0.0.1:8791").rstrip("/"),
            max_workers=max(1, int(os.environ.get("LOWPOLY_WORKER_MAX_GPU_JOBS", "1"))),
            max_request_bytes=max(1024, int(os.environ.get("LOWPOLY_WORKER_MAX_REQUEST_BYTES", str(2 * 1024 * 1024)))),
            max_log_bytes=max(4096, int(os.environ.get("LOWPOLY_WORKER_MAX_LOG_BYTES", str(2 * 1024 * 1024)))),
            role=role,
            provider_id=provider_id,
            provider_registry_path=Path(
                os.environ.get(
                    "LOWPOLY_PROVIDER_REGISTRY",
                    default_registry,
                )
            ).resolve(),
            provider_poll_seconds=max(0.05, float(os.environ.get("LOWPOLY_PROVIDER_POLL_SECONDS", "0.5"))),
            provider_timeout_seconds=max(1.0, float(os.environ.get("LOWPOLY_PROVIDER_TIMEOUT_SECONDS", "3600"))),
            max_provider_artifact_bytes=max(
                1024,
                int(os.environ.get("LOWPOLY_MAX_PROVIDER_ARTIFACT_BYTES", str(2 * 1024 * 1024 * 1024))),
            ),
            runtime_profile=runtime_profile,
            agentd_execution_provider=os.environ.get(
                "LOWPOLY_AGENTD_EXECUTION_PROVIDER", ""
            ).lower() in {"1", "true", "yes"},
        )

    def ensure_directories(self) -> None:
        self.state_root.mkdir(parents=True, exist_ok=True)
        self.artifact_root.mkdir(parents=True, exist_ok=True)
