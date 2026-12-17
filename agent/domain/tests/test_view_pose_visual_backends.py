from __future__ import annotations

import json

import pytest

from src.lowpoly_paper.api_client import ApiError
from src.lowpoly_paper.config import Settings
from src.lowpoly_paper.visual_chat_client import view_pose_visual_client
from src.lowpoly_paper.view_pose_graph import _parse_json, _repair_agent_json


def _clear_backend_env(monkeypatch) -> None:
    for name in (
        "LOWPOLY_VIEW_POSE_BACKEND",
        "LOWPOLY_VIEW_POSE_LOCAL_API_BASE",
        "LOWPOLY_VIEW_POSE_LOCAL_API_KEY",
        "LOWPOLY_VIEW_POSE_LOCAL_MODEL",
        "STEP_API_KEY",
        "STEPFUN_API_KEY",
        "STEP_API_BASE",
        "STEP_MODEL",
        "STEP_REASONING_EFFORT",
    ):
        monkeypatch.delenv(name, raising=False)


def test_view_pose_defaults_to_local_multimodal_qwen(monkeypatch) -> None:
    _clear_backend_env(monkeypatch)
    monkeypatch.setenv("EXTERNAL_IMAGE_API_TOKEN", "image-only")

    client = view_pose_visual_client(Settings.from_env())

    assert client.backend == "local_qwen"
    assert client.api_base == "http://vllm:8000/v1"
    assert client.model == "nvidia/Qwen3.6-35B-A3B-NVFP4"
    assert client.api_key == ""
    assert client.response_format == "json_object"


def test_step37_requires_its_own_key(monkeypatch) -> None:
    _clear_backend_env(monkeypatch)
    monkeypatch.setenv("LOWPOLY_VIEW_POSE_BACKEND", "step37")
    monkeypatch.setenv("EXTERNAL_IMAGE_API_TOKEN", "must-not-be-reused")

    with pytest.raises(ApiError, match="STEP_API_KEY"):
        view_pose_visual_client(Settings.from_env())


def test_step37_payload_uses_official_model_and_reasoning_effort(monkeypatch) -> None:
    _clear_backend_env(monkeypatch)
    monkeypatch.setenv("LOWPOLY_VIEW_POSE_BACKEND", "step37")
    monkeypatch.setenv("STEP_API_KEY", "step-secret")
    monkeypatch.setenv("STEP_REASONING_EFFORT", "high")
    captured = {}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return b'{"choices":[{"message":{"content":"{}"}}]}'

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["headers"] = dict(request.header_items())
        captured["payload"] = json.loads(request.data)
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = view_pose_visual_client(Settings.from_env(), timeout=17)
    result = client.chat([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,eA=="}}]}])

    assert result == "{}"
    assert captured["url"] == "https://api.stepfun.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer step-secret"
    assert captured["payload"]["model"] == "step-3.7-flash"
    assert captured["payload"]["reasoning_effort"] == "high"
    assert captured["payload"]["response_format"] == {"type": "json_object"}
    assert captured["payload"]["max_tokens"] == 16384
    assert captured["payload"]["messages"][0]["content"][0]["type"] == "image_url"
    assert captured["timeout"] == 17


def test_view_pose_json_repair_is_syntax_only_and_names_required_captures() -> None:
    captured = {}

    class Client:
        def chat(self, messages, temperature=0.0):
            captured["messages"] = messages
            captured["temperature"] = temperature
            return '{"canonical_front_capture_id":"capture_a","views":[]}'

    result = _repair_agent_json(
        Client(),
        '{"canonical_front_capture_id":"capture_a" "views":[]}',
        [{"capture_id": "capture_a"}, {"capture_id": "capture_b"}],
    )

    assert json.loads(result)["canonical_front_capture_id"] == "capture_a"
    assert "Do not add observations" in captured["messages"][0]["content"]
    assert "capture_b" in captured["messages"][1]["content"]
    assert captured["temperature"] == 0.0


def test_view_pose_parser_repairs_malformed_model_json_without_changing_fields() -> None:
    parsed = _parse_json(
        'result: {"canonical_front_capture_id":"capture_a" '
        '"views":[{"capture_id":"capture_a","azimuth_degrees":180,}],}'
    )

    assert parsed == {
        "canonical_front_capture_id": "capture_a",
        "views": [{"capture_id": "capture_a", "azimuth_degrees": 180}],
    }
