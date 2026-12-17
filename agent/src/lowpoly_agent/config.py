from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


AGENT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class AgentSettings:
    agent_root: Path
    state_root: Path
    web_root: Path
    contracts_root: Path
    tool_gateway_url: str
    source_root: Path | None = None
    tool_gateway_token: str = ""
    nemohermes_path: Path = Path("~/.nemoclaw/source/bin/nemohermes.js")
    nemohermes_node_binary: str = "node"
    nemohermes_sandbox: str = "hermes-agentd"
    nemohermes_timeout_seconds: float = 21600.0
    agentd_model: str = "qwen-local"
    agentd_mcp_server: str = "agentd"
    lowpoly_mcp_server: str = "lowpoly_papercraft"
    event_ingress_token: str = ""
    public_base_url: str = "http://127.0.0.1:8810"
    max_upload_bytes: int = 100 * 1024 * 1024
    text_preview_max_bytes: int = 16 * 1024
    gateway_poll_seconds: float = 0.5
    gateway_timeout_seconds: float = 30.0

    @classmethod
    def from_env(cls) -> "AgentSettings":
        root = Path(os.environ.get("LOWPOLY_AGENT_ROOT", AGENT_ROOT)).expanduser().resolve()
        return cls(
            agent_root=root,
            state_root=Path(os.environ.get("LOWPOLY_AGENT_STATE_ROOT", root / ".runtime")).expanduser().resolve(),
            web_root=Path(os.environ.get("LOWPOLY_AGENT_WEB_ROOT", root / "web")).expanduser().resolve(),
            contracts_root=Path(os.environ.get("LOWPOLY_AGENT_CONTRACTS_ROOT", root / "contracts" / "schemas")).expanduser().resolve(),
            tool_gateway_url=os.environ.get(
                "LOWPOLY_AGENTD_URL", os.environ.get("LOWPOLY_TOOL_GATEWAY_URL", "http://127.0.0.1:9119")
            ).rstrip("/"),
            source_root=(
                Path(os.environ["LOWPOLY_AGENT_SOURCE_ROOT"]).expanduser().resolve()
                if os.environ.get("LOWPOLY_AGENT_SOURCE_ROOT")
                else None
            ),
            tool_gateway_token=os.environ.get("AGENTD_DOMAIN_TOKEN", os.environ.get("LOWPOLY_GATEWAY_TOKEN", "")),
            nemohermes_path=Path(
                os.environ.get("LOWPOLY_NEMOHERMES_BIN", "~/.nemoclaw/source/bin/nemohermes.js")
            ).expanduser().resolve(),
            nemohermes_node_binary=os.environ.get("LOWPOLY_NEMOHERMES_NODE", "node").strip() or "node",
            nemohermes_sandbox=os.environ.get("LOWPOLY_NEMOHERMES_SANDBOX", "hermes-agentd").strip(),
            nemohermes_timeout_seconds=max(
                30.0,
                float(os.environ.get("LOWPOLY_NEMOHERMES_TIMEOUT_SECONDS", "21600")),
            ),
            agentd_model=os.environ.get("LOWPOLY_AGENTD_MODEL", "qwen-local").strip(),
            agentd_mcp_server=os.environ.get("LOWPOLY_AGENTD_MCP_SERVER", "agentd").strip(),
            lowpoly_mcp_server=os.environ.get("LOWPOLY_DOMAIN_MCP_SERVER", "lowpoly_papercraft").strip(),
            event_ingress_token=os.environ.get("LOWPOLY_AGENT_EVENT_TOKEN", ""),
            public_base_url=os.environ.get("LOWPOLY_AGENT_PUBLIC_URL", "http://127.0.0.1:8810").rstrip("/"),
            max_upload_bytes=max(1024, int(os.environ.get("LOWPOLY_AGENT_MAX_UPLOAD_BYTES", str(100 * 1024 * 1024)))),
            text_preview_max_bytes=max(
                1024,
                int(os.environ.get("LOWPOLY_AGENT_TEXT_PREVIEW_MAX_BYTES", str(16 * 1024))),
            ),
            gateway_poll_seconds=max(0.1, float(os.environ.get("LOWPOLY_AGENT_GATEWAY_POLL_SECONDS", "0.5"))),
            gateway_timeout_seconds=max(1.0, float(os.environ.get("LOWPOLY_AGENT_GATEWAY_TIMEOUT_SECONDS", "30"))),
        )

    def ensure_directories(self) -> None:
        self.state_root.mkdir(parents=True, exist_ok=True)
        (self.state_root / "projects").mkdir(parents=True, exist_ok=True)
        (self.state_root / "runs").mkdir(parents=True, exist_ok=True)
        (self.state_root / "events").mkdir(parents=True, exist_ok=True)
        if self.source_root is not None:
            self.source_root.mkdir(parents=True, exist_ok=True)
