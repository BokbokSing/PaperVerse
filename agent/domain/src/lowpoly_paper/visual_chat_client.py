from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from .api_client import ApiError
from .config import Settings


@dataclass
class OpenAICompatibleVisualClient:
    api_base: str
    model: str
    api_key: str = ""
    backend: str = "local_qwen"
    reasoning_effort: str = ""
    response_format: str = ""
    max_tokens: int = 8192
    timeout: int = 300

    def chat(self, messages: list[dict], temperature: float = 0.0) -> str:
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
            "max_tokens": self.max_tokens,
        }
        if self.reasoning_effort:
            payload["reasoning_effort"] = self.reasoning_effort
        if self.response_format:
            payload["response_format"] = {"type": self.response_format}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.api_base}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            raise ApiError(f"{self.backend} visual API HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise ApiError(f"{self.backend} visual API request failed: {exc}") from exc
        try:
            content = result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ApiError(f"Unexpected {self.backend} visual response: {result}") from exc
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", "")) for part in content if isinstance(part, dict) and part.get("type") == "text"
            )
        if not isinstance(content, str):
            raise ApiError(f"Unexpected {self.backend} visual message content: {type(content).__name__}")
        return content


def view_pose_visual_client(settings: Settings, *, timeout: int = 300) -> OpenAICompatibleVisualClient:
    backend = settings.view_pose_backend
    if backend == "local_qwen":
        return OpenAICompatibleVisualClient(
            api_base=settings.view_pose_local_api_base,
            api_key=settings.view_pose_local_api_key,
            model=settings.view_pose_local_model,
            backend=backend,
            response_format="json_object",
            timeout=timeout,
        )
    if backend in {"step", "step37", "step_3_7"}:
        if not settings.step_api_key:
            raise ApiError("Step 3.7 visual backend requires STEP_API_KEY (or STEPFUN_API_KEY).")
        if settings.step_reasoning_effort not in {"low", "medium", "high"}:
            raise ApiError("STEP_REASONING_EFFORT must be low, medium, or high.")
        return OpenAICompatibleVisualClient(
            api_base=settings.step_api_base,
            api_key=settings.step_api_key,
            model=settings.step_model,
            backend="step37",
            reasoning_effort=settings.step_reasoning_effort,
            response_format="json_object",
            max_tokens=16384,
            timeout=timeout,
        )
    raise ApiError(
        f"Unsupported LOWPOLY_VIEW_POSE_BACKEND={backend!r}; expected local_qwen or step37."
    )
