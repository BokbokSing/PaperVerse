#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.platform.config import PlatformSettings  # noqa: E402
from src.lowpoly_paper.platform.mcp_server import PapercraftMcpServer, self_test  # noqa: E402
from src.lowpoly_paper.platform.service import ToolService  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Expose papercraft domain tools to Hermes over MCP stdio.")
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


if __name__ == "__main__":
    raise SystemExit(main())
