from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


DEFAULT_BLENDER = "/opt/homebrew/bin/blender"
EXTERNAL_TOKEN_ENV_NAMES = ("EXTERNAL_API_TOKEN", "EXTERNAL_API_KEY", "EXTERNAL_TOKEN")
EXTERNAL_IMAGE_TOKEN_ENV_NAMES = ("EXTERNAL_IMAGE_API_TOKEN",)
OPENAI_TOKEN_ENV_NAMES = ("OPENAI_API_KEY", "OPENAI_API_TOKEN")
STEP_TOKEN_ENV_NAMES = ("STEP_API_KEY", "STEPFUN_API_KEY")


def _first_env(names: tuple[str, ...]) -> tuple[str, str]:
    for name in names:
        value = os.environ.get(name, "")
        if value:
            return value, name
    return "", ""


def _token_from_env(api_base: str) -> tuple[str, str]:
    token, source = _first_env(EXTERNAL_TOKEN_ENV_NAMES)
    if token:
        return token, source

    host = urlparse(api_base).netloc.lower()
    if host.endswith("openai.com"):
        return _first_env(OPENAI_TOKEN_ENV_NAMES)
    return "", ""


@dataclass(frozen=True)
class Settings:
    external_api_base: str
    external_api_token: str
    external_api_token_source: str
    external_chat_model: str
    external_image_model: str
    view_pose_backend: str
    view_pose_local_api_base: str
    view_pose_local_api_key: str
    view_pose_local_model: str
    step_api_base: str
    step_api_key: str
    step_api_key_source: str
    step_model: str
    step_reasoning_effort: str
    blender_bin: str
    artifact_root: Path
    sf3d_home: str
    hunyuan3d_home: str
    sam2_home: str

    @classmethod
    def from_env(cls) -> "Settings":
        external_api_base = os.environ.get("EXTERNAL_API_BASE", "").rstrip("/")
        external_api_token, external_api_token_source = _token_from_env(external_api_base)
        step_api_key, step_api_key_source = _first_env(STEP_TOKEN_ENV_NAMES)
        blender_bin = os.environ.get("BLENDER_BIN")
        if not blender_bin:
            if Path(DEFAULT_BLENDER).exists():
                blender_bin = DEFAULT_BLENDER
            elif Path("/Applications/Blender.app/Contents/MacOS/Blender").exists():
                blender_bin = "/Applications/Blender.app/Contents/MacOS/Blender"
            else:
                blender_bin = "blender"
        return cls(
            external_api_base=external_api_base,
            external_api_token=external_api_token,
            external_api_token_source=external_api_token_source,
            external_chat_model=os.environ.get("EXTERNAL_CHAT_MODEL", "gpt-5.5:nitro"),
            external_image_model=os.environ.get("EXTERNAL_IMAGE_MODEL", ""),
            view_pose_backend=os.environ.get("LOWPOLY_VIEW_POSE_BACKEND", "local_qwen").strip().lower(),
            view_pose_local_api_base=os.environ.get(
                "LOWPOLY_VIEW_POSE_LOCAL_API_BASE", "http://vllm:8000/v1"
            ).rstrip("/"),
            view_pose_local_api_key=os.environ.get("LOWPOLY_VIEW_POSE_LOCAL_API_KEY", ""),
            view_pose_local_model=os.environ.get(
                "LOWPOLY_VIEW_POSE_LOCAL_MODEL", "nvidia/Qwen3.6-35B-A3B-NVFP4"
            ),
            step_api_base=os.environ.get("STEP_API_BASE", "https://api.stepfun.com/v1").rstrip("/"),
            step_api_key=step_api_key,
            step_api_key_source=step_api_key_source,
            step_model=os.environ.get("STEP_MODEL", "step-3.7-flash"),
            step_reasoning_effort=os.environ.get("STEP_REASONING_EFFORT", "medium").strip().lower(),
            blender_bin=blender_bin,
            artifact_root=Path(os.environ.get("ARTIFACT_ROOT", "artifacts/jobs")),
            sf3d_home=os.environ.get("SF3D_HOME", ""),
            hunyuan3d_home=os.environ.get("HUNYUAN3D_HOME", ""),
            sam2_home=os.environ.get("SAM2_HOME", "") or ("vendor/sam2" if Path("vendor/sam2").exists() else ""),
        )

    def blender_path(self) -> str | None:
        path = Path(self.blender_bin)
        if path.exists():
            return str(path)
        found = shutil.which(self.blender_bin)
        return found

    @property
    def external_image_api_token(self) -> str:
        """Return the image-only credential without enabling external chat agents."""
        token, _ = _first_env(EXTERNAL_IMAGE_TOKEN_ENV_NAMES)
        return token

    @property
    def external_image_api_token_source(self) -> str:
        token, source = _first_env(EXTERNAL_IMAGE_TOKEN_ENV_NAMES)
        return source if token else ""

    def tool_report(self) -> dict:
        blender_path = self.blender_path()
        sf3d_project_available = Path("vendor/stable-fast-3d").exists() and Path(".venv-sf3d/bin/python").exists()
        rembg_cli = Path(".venv-sf3d/bin/rembg")
        benchmark_manifest = Path("data/benchmark_inputs.json")
        return {
            "external_provider_api": {
                "base": self.external_api_base,
                "chat_token_configured": bool(self.external_api_token),
                "chat_token_source": self.external_api_token_source if self.external_api_token else "",
                "image_token_configured": bool(self.external_image_api_token),
                "image_token_source": self.external_image_api_token_source,
                "chat_model": self.external_chat_model,
                "image_model": self.external_image_model,
            },
            "view_pose_visual_agent": {
                "backend": self.view_pose_backend,
                "local_api_base": self.view_pose_local_api_base,
                "local_model": self.view_pose_local_model,
                "step_api_base": self.step_api_base,
                "step_token_configured": bool(self.step_api_key),
                "step_token_source": self.step_api_key_source if self.step_api_key else "",
                "step_model": self.step_model,
                "step_reasoning_effort": self.step_reasoning_effort,
            },
            "blender": {
                "configured": self.blender_bin,
                "path": blender_path,
                "available": bool(blender_path),
            },
            "image_to_3d": {
                "sf3d_home": self.sf3d_home,
                "sf3d_available": bool((self.sf3d_home and Path(self.sf3d_home).exists()) or sf3d_project_available),
                "sf3d_project_install": sf3d_project_available,
                "hunyuan3d_home": self.hunyuan3d_home,
                "hunyuan3d_available": bool(self.hunyuan3d_home and Path(self.hunyuan3d_home).exists()),
            },
            "segmentation": {
                "sam2_home": self.sam2_home,
                "sam2_available": bool(self.sam2_home and Path(self.sam2_home).exists()),
                "subject_mask_adapter_cmd": os.environ.get("SUBJECT_MASK_ADAPTER_CMD", "") or _default_subject_mask_adapter_cmd(),
                "part_mask_adapter_cmd": os.environ.get("PART_MASK_ADAPTER_CMD", "") or _default_part_mask_adapter_cmd(),
                "rembg_cli": str(rembg_cli),
                "rembg_available": rembg_cli.exists(),
            },
            "benchmarks": {
                "manifest": str(benchmark_manifest),
                "manifest_available": benchmark_manifest.exists(),
            },
            "artifact_root": str(self.artifact_root),
        }


def _default_subject_mask_adapter_cmd() -> str:
    script = Path("scripts/run_subject_mask_sam2.py")
    python_bin = Path(".venv-sf3d/bin/python")
    checkpoint = Path("vendor/sam2/checkpoints/sam2.1_hiera_tiny.pt")
    if script.exists() and python_bin.exists() and checkpoint.exists():
        return f"{python_bin} {script}"
    return ""


def _default_part_mask_adapter_cmd() -> str:
    script = Path("scripts/run_part_mask_sam2.py")
    python_bin = Path(".venv-sf3d/bin/python")
    checkpoint = Path("vendor/sam2/checkpoints/sam2.1_hiera_tiny.pt")
    if script.exists() and python_bin.exists() and checkpoint.exists():
        return f"{python_bin} {script}"
    return ""
