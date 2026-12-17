#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from modelscope import model_file_download, snapshot_download


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VENDOR = ROOT / "vendor"
DEFAULT_REPORT = ROOT / "artifacts" / "modelscope" / "cuda_assets.json"
ENDPOINT = "https://modelscope.cn"

ASSETS = (
    {
        "name": "sam2_1_hiera_tiny",
        "model_id": "facebook/sam2.1-hiera-tiny",
        "local_dir": "sam2/checkpoints",
        "allow_patterns": ["sam2.1_hiera_tiny.pt"],
        "ignore_patterns": [],
        "required": ["sam2.1_hiera_tiny.pt"],
    },
    {
        "name": "hunyuan3d_2mv",
        "model_id": "Tencent-Hunyuan/Hunyuan3D-2mv",
        "local_dir": "hunyuan3d_models/Hunyuan3D-2mv",
        "allow_patterns": [
            "hunyuan3d-dit-v2-mv-turbo/config.yaml",
            "hunyuan3d-dit-v2-mv-turbo/model.fp16.safetensors",
        ],
        "ignore_patterns": [],
        "required": [
            "hunyuan3d-dit-v2-mv-turbo/config.yaml",
            "hunyuan3d-dit-v2-mv-turbo/model.fp16.safetensors",
        ],
    },
    {
        "name": "hunyuan3d_paint",
        "model_id": "AI-ModelScope/Hunyuan3D-2",
        "local_dir": "hunyuan3d_models/Hunyuan3D-2",
        "allow_patterns": ["hunyuan3d-paint-v2-0/**", "hunyuan3d-delight-v2-0/**"],
        "ignore_patterns": ["**/*.bin"],
        "required": [
            "hunyuan3d-paint-v2-0/model_index.json",
            "hunyuan3d-paint-v2-0/unet/diffusion_pytorch_model.safetensors",
            "hunyuan3d-paint-v2-0/vae/diffusion_pytorch_model.safetensors",
            "hunyuan3d-delight-v2-0/model_index.json",
            "hunyuan3d-delight-v2-0/unet/diffusion_pytorch_model.safetensors",
        ],
    },
    {
        "name": "p3sam",
        "model_id": "Tencent-Hunyuan/Hunyuan3D-Part",
        "local_dir": "hunyuan3d_models/Hunyuan3D-Part",
        "allow_patterns": ["p3sam/p3sam.safetensors"],
        "ignore_patterns": [],
        "required": ["p3sam/p3sam.safetensors"],
    },
    {
        "name": "sonata",
        "model_id": "facebook/sonata",
        "local_dir": "hunyuan3d_models/sonata",
        "allow_patterns": ["sonata.pth"],
        "ignore_patterns": [],
        "required": ["sonata.pth"],
    },
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download CUDA model assets directly from ModelScope.")
    parser.add_argument("--vendor-root", type=Path, default=DEFAULT_VENDOR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args()

    _disable_proxies()
    started = time.time()
    entries: list[dict[str, Any]] = []
    for spec in ASSETS:
        local_dir = (args.vendor_root / str(spec["local_dir"])).resolve()
        local_dir.mkdir(parents=True, exist_ok=True)
        patterns = list(spec["allow_patterns"])
        if all("*" not in pattern for pattern in patterns):
            for file_path in patterns:
                model_file_download(
                    model_id=str(spec["model_id"]),
                    file_path=file_path,
                    revision="master",
                    local_dir=str(local_dir),
                    endpoint=ENDPOINT,
                )
        else:
            snapshot_download(
                model_id=str(spec["model_id"]),
                revision="master",
                local_dir=str(local_dir),
                allow_patterns=patterns,
                ignore_patterns=list(spec["ignore_patterns"]),
                max_workers=max(1, args.max_workers),
                endpoint=ENDPOINT,
            )
        files = []
        missing = []
        for relative in spec["required"]:
            path = local_dir / str(relative)
            if not path.is_file():
                missing.append(str(relative))
                continue
            files.append({
                "path": str(path.relative_to(args.vendor_root)),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            })
        entries.append({
            "name": spec["name"],
            "model_id": spec["model_id"],
            "revision": "master",
            "endpoint": ENDPOINT,
            "local_dir": str(local_dir),
            "allow_patterns": spec["allow_patterns"],
            "ignore_patterns": spec["ignore_patterns"],
            "files": files,
            "missing": missing,
        })

    missing_all = [f"{entry['name']}:{item}" for entry in entries for item in entry["missing"]]
    report = {
        "schema_version": "1.0",
        "stage": "modelscope_cuda_assets",
        "status": "passed" if not missing_all else "failed",
        "proxy_disabled": True,
        "endpoint": ENDPOINT,
        "elapsed_seconds": round(time.time() - started, 3),
        "assets": entries,
        "missing": missing_all,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "report": str(args.report.resolve()), "missing": missing_all}, ensure_ascii=False))
    return 0 if not missing_all else 1


def _disable_proxies() -> None:
    for name in (
        "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy",
    ):
        os.environ.pop(name, None)
    os.environ["NO_PROXY"] = "*"
    os.environ["no_proxy"] = "*"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
