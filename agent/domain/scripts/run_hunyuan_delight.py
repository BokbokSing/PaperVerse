#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the official local Hunyuan3D Delight model.")
    parser.add_argument("--input-image", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", type=Path, default=Path("vendor/hunyuan3d_models/Hunyuan3D-2/hunyuan3d-delight-v2-0"))
    args = parser.parse_args()

    import torch
    from PIL import Image
    from hy3dgen.texgen.utils.dehighlight_utils import Light_Shadow_Remover

    if not torch.cuda.is_available():
        raise SystemExit("Hunyuan Delight requires CUDA")
    if not args.input_image.is_file() or not args.model.is_dir():
        raise SystemExit("Hunyuan Delight input image or local model is missing")

    class Config:
        device = "cuda"
        light_remover_ckpt_path = str(args.model.resolve())

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "delighted.png"
    model = Light_Shadow_Remover(Config())
    model(Image.open(args.input_image)).save(output)
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    report = {
        "schema_version": "1.0", "status": "succeeded", "model": str(args.model.resolve()),
        "device": torch.cuda.get_device_name(0), "output": str(output.resolve()), "sha256": digest,
    }
    (args.output_dir / "delight_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
