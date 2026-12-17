#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.platform.config import PlatformSettings  # noqa: E402
from src.lowpoly_paper.platform.gateway import create_gateway  # noqa: E402


def main() -> int:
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


if __name__ == "__main__":
    raise SystemExit(main())
