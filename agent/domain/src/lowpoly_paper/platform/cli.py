from __future__ import annotations

import argparse
import json

from .config import PlatformSettings
from .gateway import create_gateway
from .mcp_server import PapercraftMcpServer, self_test
from .service import ToolService


def gateway_main() -> int:
    parser = argparse.ArgumentParser(description="Run the portable Mac/DGX papercraft Tool Gateway.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8790)
    args = parser.parse_args()
    settings = PlatformSettings.from_env()
    server = create_gateway(settings, host=args.host, port=args.port)
    print(f"lowpoly tool gateway listening on http://{args.host}:{args.port}/ profile={settings.profile}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()
        server.tool_service.close()  # type: ignore[attr-defined]
    return 0


def mcp_main() -> int:
    parser = argparse.ArgumentParser(description="Expose papercraft domain tools over MCP stdio.")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    settings = PlatformSettings.from_env()
    if args.self_test:
        report = self_test(settings)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report["ok"] else 1
    service = ToolService(settings)
    try:
        PapercraftMcpServer(service).serve()
    finally:
        service.close()
    return 0
