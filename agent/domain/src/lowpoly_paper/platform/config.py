from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


AGENT_ROOT = Path(__file__).resolve().parents[4]
PROJECT_ROOT = AGENT_ROOT.parent


def _roots(value: str | None, project_root: Path) -> tuple[Path, ...]:
    raw = value or str(project_root)
    roots = []
    for item in raw.split(os.pathsep):
        if item.strip():
            roots.append(Path(item).expanduser().resolve())
    return tuple(dict.fromkeys(roots))


@dataclass(frozen=True)
class PlatformSettings:
    profile: str
    project_root: Path
    catalog_path: Path
    state_root: Path
    artifact_root: Path
    allowed_input_roots: tuple[Path, ...]
    max_workers: int = 1
    max_request_bytes: int = 2_000_000
    max_log_bytes: int = 2_000_000
    gateway_token: str = ""
    dgx_base_url: str = ""
    dgx_token: str = ""
    dgx_poll_seconds: float = 2.0
    dgx_timeout_seconds: float = 60.0
    orchestrator_base_url: str = ""
    orchestrator_token: str = ""

    @property
    def remote_base_url(self) -> str:
        return self.orchestrator_base_url or self.dgx_base_url

    @property
    def remote_token(self) -> str:
        return self.orchestrator_token or self.dgx_token

    @classmethod
    def from_env(cls) -> "PlatformSettings":
        root = Path(os.environ.get("LOWPOLY_PROJECT_ROOT", PROJECT_ROOT)).expanduser().resolve()
        profile = os.environ.get("LOWPOLY_EXECUTION_PROFILE", "mac_local").strip()
        if profile not in {"mac_local", "dgx_cuda"}:
            raise ValueError("LOWPOLY_EXECUTION_PROFILE must be mac_local or dgx_cuda")
        tool_gateway_url = os.environ.get("LOWPOLY_TOOL_GATEWAY_URL", "").rstrip("/")
        orchestrator_api_url = os.environ.get("LOWPOLY_ORCHESTRATOR_API_BASE", "").rstrip("/")
        return cls(
            profile=profile,
            project_root=root,
            catalog_path=Path(os.environ.get("LOWPOLY_TOOL_CATALOG", AGENT_ROOT / "platform/contracts/tool_catalog.v1.json")).expanduser().resolve(),
            state_root=Path(os.environ.get("LOWPOLY_PLATFORM_STATE_ROOT", root / ".runtime/platform")).expanduser().resolve(),
            artifact_root=Path(os.environ.get("LOWPOLY_PLATFORM_ARTIFACT_ROOT", root / "artifacts/platform")).expanduser().resolve(),
            allowed_input_roots=_roots(os.environ.get("LOWPOLY_ALLOWED_INPUT_ROOTS"), root),
            max_workers=max(1, int(os.environ.get("LOWPOLY_PLATFORM_MAX_WORKERS", "1"))),
            max_request_bytes=max(1024, int(os.environ.get("LOWPOLY_GATEWAY_MAX_REQUEST_BYTES", "2000000"))),
            max_log_bytes=max(4096, int(os.environ.get("LOWPOLY_PLATFORM_MAX_LOG_BYTES", "2000000"))),
            gateway_token=os.environ.get("LOWPOLY_GATEWAY_TOKEN", ""),
            dgx_base_url=os.environ.get("LOWPOLY_DGX_API_BASE", "").rstrip("/"),
            dgx_token=os.environ.get("LOWPOLY_DGX_API_TOKEN", ""),
            dgx_poll_seconds=max(0.1, float(os.environ.get("LOWPOLY_DGX_POLL_SECONDS", "2"))),
            dgx_timeout_seconds=max(1.0, float(os.environ.get("LOWPOLY_DGX_TIMEOUT_SECONDS", "60"))),
            orchestrator_base_url=tool_gateway_url or orchestrator_api_url,
            orchestrator_token=(
                os.environ.get("LOWPOLY_GATEWAY_TOKEN", "")
                if tool_gateway_url
                else os.environ.get("LOWPOLY_ORCHESTRATOR_API_TOKEN", "")
            ),
        )
