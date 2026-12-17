from __future__ import annotations

import pytest

from src.lowpoly_paper.api_client import ApiError, ExternalProviderClient
from src.lowpoly_paper.config import Settings


def test_image_token_does_not_enable_external_provider_chat(monkeypatch) -> None:
    monkeypatch.setenv("EXTERNAL_IMAGE_API_TOKEN", "image-only-secret")
    for name in ("EXTERNAL_API_TOKEN", "EXTERNAL_API_KEY", "EXTERNAL_TOKEN"):
        monkeypatch.delenv(name, raising=False)

    client = ExternalProviderClient(Settings.from_env())

    assert client._headers(client.settings.external_image_api_token, purpose="image")["Authorization"] == (
        "Bearer image-only-secret"
    )
    with pytest.raises(ApiError, match="chat is disabled for local-Qwen agents"):
        client.chat([{"role": "user", "content": "must stay local"}])


def test_general_external_provider_token_does_not_enable_image_generation(monkeypatch) -> None:
    monkeypatch.setenv("EXTERNAL_API_TOKEN", "chat-secret")
    monkeypatch.delenv("EXTERNAL_IMAGE_API_TOKEN", raising=False)

    client = ExternalProviderClient(Settings.from_env())

    with pytest.raises(ApiError, match="EXTERNAL_IMAGE_API_TOKEN"):
        client.generate_image("a low-poly apple")
