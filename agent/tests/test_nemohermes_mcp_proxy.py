from __future__ import annotations

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "nemohermes_mcp_stdio_proxy.py"
SPEC = importlib.util.spec_from_file_location("nemohermes_mcp_stdio_proxy", SCRIPT)
assert SPEC and SPEC.loader
proxy = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(proxy)


def test_submit_job_legacy_arguments_are_wrapped_as_inputs() -> None:
    result = proxy._normalize_call_arguments(
        "lowpoly_papercraft",
        "papercraft_submit_job",
        {
            "job_id": "ignored",
            "provider_id": "ignored",
            "tool": "shape.hunyuan3d_2mv",
            "tool_version": "1.0.0",
            "profile": "dgx_cuda",
            "idempotency_key": "shape-1",
            "arguments": {"object_id": "object-1", "manifest": "http://artifact"},
        },
    )

    assert result == {
        "request": {
            "tool": "shape.hunyuan3d_2mv",
            "tool_version": "1.0.0",
            "profile": "dgx_cuda",
            "idempotency_key": "shape-1",
            "inputs": {"object_id": "object-1", "manifest": "http://artifact"},
            "parameters": {},
        }
    }


def test_submit_job_canonical_request_is_preserved() -> None:
    request = {
        "tool": "system.preflight",
        "tool_version": "1.0.0",
        "inputs": {},
        "parameters": {},
    }
    assert proxy._normalize_call_arguments(
        "lowpoly_papercraft", "papercraft_submit_job", {"request": request}
    ) == {"request": request}
