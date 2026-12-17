from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass

from .config import Settings


class ApiError(RuntimeError):
    pass


@dataclass
class ExternalProviderClient:
    settings: Settings
    timeout: int = 120

    def _url(self, endpoint: str) -> str:
        if not self.settings.external_api_base:
            raise ApiError("External provider API URL is not configured. Set EXTERNAL_API_BASE.")
        return f"{self.settings.external_api_base}{endpoint}"

    def _headers(self, token: str, *, purpose: str) -> dict[str, str]:
        if not token:
            if purpose == "image":
                raise ApiError("External provider image token is not configured. Set EXTERNAL_IMAGE_API_TOKEN.")
            raise ApiError("External provider chat token is not configured. External provider chat is disabled for local-Qwen agents.")
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        }

    def _post_json(self, endpoint: str, payload: dict, *, token: str, purpose: str) -> dict:
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self._url(endpoint),
            data=data,
            headers=self._headers(token, purpose=purpose),
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            raise ApiError(f"API HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise ApiError(f"API request failed: {exc}") from exc

    def chat(self, messages: list[dict], temperature: float = 0.2) -> str:
        payload = {
            "model": self.settings.external_chat_model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        result = self._post_json(
            "/chat/completions",
            payload,
            token=self.settings.external_api_token,
            purpose="chat",
        )
        try:
            return result["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ApiError(f"Unexpected chat response: {result}") from exc

    def generate_image(self, prompt: str, size: str = "1024x1024", image_format: str = "jpeg") -> bytes:
        payload = {
            "model": self.settings.external_image_model,
            "prompt": prompt,
            "size": size,
            "n": 1,
            "format": image_format,
        }
        result = self._post_json(
            "/images/generations",
            payload,
            token=self.settings.external_image_api_token,
            purpose="image",
        )
        return self._decode_image_response(result)

    def edit_image(
        self,
        prompt: str,
        image: bytes,
        mask: bytes,
        *,
        size: str = "1024x1024",
        image_format: str = "png",
    ) -> bytes:
        fields = {
            "model": self.settings.external_image_model,
            "prompt": prompt,
            "size": size,
            "n": "1",
            "format": image_format,
        }
        files = {
            "image": ("subject.png", "image/png", image),
            "mask": ("completion-mask.png", "image/png", mask),
        }
        boundary = f"codex-{uuid.uuid4().hex}"
        body = _multipart_body(boundary, fields, files)
        headers = self._headers(self.settings.external_image_api_token, purpose="image")
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        request = urllib.request.Request(
            self._url("/images/edits"),
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            payload = exc.read().decode("utf-8", "replace")
            raise ApiError(f"Image edit API HTTP {exc.code}: {payload}") from exc
        except urllib.error.URLError as exc:
            raise ApiError(f"Image edit API request failed: {exc}") from exc
        return self._decode_image_response(result)

    def edit_images(
        self,
        prompt: str,
        images: list[bytes],
        *,
        size: str = "1024x1024",
        image_format: str = "png",
    ) -> bytes:
        """Edit using ordered reference images supported by GPT-image compatible APIs."""
        if not images:
            raise ApiError("At least one image is required for image editing.")
        fields = {
            "model": self.settings.external_image_model,
            "prompt": prompt,
            "size": size,
            "n": "1",
            "format": image_format,
        }
        files = [
            ("image[]", (f"ordered-input-{index}.png", "image/png", payload))
            for index, payload in enumerate(images, start=1)
        ]
        boundary = f"codex-{uuid.uuid4().hex}"
        body = _multipart_body_parts(boundary, fields, files)
        headers = self._headers(self.settings.external_image_api_token, purpose="image")
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        request = urllib.request.Request(
            self._url("/images/edits"),
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            payload = exc.read().decode("utf-8", "replace")
            raise ApiError(f"Multi-image edit API HTTP {exc.code}: {payload}") from exc
        except urllib.error.URLError as exc:
            raise ApiError(f"Multi-image edit API request failed: {exc}") from exc
        return self._decode_image_response(result)

    def _decode_image_response(self, result: dict) -> bytes:
        try:
            first = result["data"][0]
        except (KeyError, IndexError, TypeError) as exc:
            raise ApiError(f"Unexpected image response: {result}") from exc
        if "b64_json" in first:
            return base64.b64decode(first["b64_json"])
        if "url" in first:
            try:
                with urllib.request.urlopen(first["url"], timeout=self.timeout) as response:
                    return response.read()
            except urllib.error.URLError as exc:
                raise ApiError(f"Image download failed: {exc}") from exc
        raise ApiError(f"Image response has no b64_json or url: {result}")


def _multipart_body(
    boundary: str,
    fields: dict[str, str],
    files: dict[str, tuple[str, str, bytes]],
) -> bytes:
    chunks: list[bytes] = []
    marker = boundary.encode("ascii")
    for name, value in fields.items():
        chunks.extend([
            b"--" + marker + b"\r\n",
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"),
            str(value).encode("utf-8"),
            b"\r\n",
        ])
    for name, (filename, content_type, payload) in files.items():
        chunks.extend([
            b"--" + marker + b"\r\n",
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode("utf-8"),
            f"Content-Type: {content_type}\r\n\r\n".encode("ascii"),
            payload,
            b"\r\n",
        ])
    chunks.append(b"--" + marker + b"--\r\n")
    return b"".join(chunks)


def _multipart_body_parts(
    boundary: str,
    fields: dict[str, str],
    files: list[tuple[str, tuple[str, str, bytes]]],
) -> bytes:
    """Build multipart data while preserving repeated field order."""
    chunks: list[bytes] = []
    marker = boundary.encode("ascii")
    for name, value in fields.items():
        chunks.extend([
            b"--" + marker + b"\r\n",
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"),
            str(value).encode("utf-8"),
            b"\r\n",
        ])
    for name, (filename, content_type, payload) in files:
        chunks.extend([
            b"--" + marker + b"\r\n",
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode("utf-8"),
            f"Content-Type: {content_type}\r\n\r\n".encode("ascii"),
            payload,
            b"\r\n",
        ])
    chunks.append(b"--" + marker + b"--\r\n")
    return b"".join(chunks)
