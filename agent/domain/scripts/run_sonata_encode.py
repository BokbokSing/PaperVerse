#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Encode a point cloud with the official local Sonata checkpoint.")
    parser.add_argument("--input-npz", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--weight", type=Path, default=Path("/root/sonata/sonata.pth"))
    args = parser.parse_args()

    import numpy as np
    import torch
    import sonata

    if not torch.cuda.is_available():
        raise SystemExit("Sonata requires CUDA")
    data = np.load(args.input_npz)
    point = {name: data[name] for name in ("coord", "color", "normal")}
    if point["coord"].ndim != 2 or point["coord"].shape[1] != 3:
        raise SystemExit("coord must have shape (N, 3)")
    transform = sonata.transform.default()
    point = transform(point)
    for key, value in list(point.items()):
        if isinstance(value, torch.Tensor):
            point[key] = value.cuda(non_blocking=True)
    model = sonata.load(
        str(args.weight.resolve()),
        custom_config={"enc_patch_size": [1024 for _ in range(5)], "enable_flash": False},
    ).cuda().eval()
    with torch.inference_mode():
        encoded = model(point)
        for _ in range(2):
            parent = encoded.pop("pooling_parent")
            inverse = encoded.pop("pooling_inverse")
            parent.feat = torch.cat([parent.feat, encoded.feat[inverse]], dim=-1)
            encoded = parent
        while "pooling_parent" in encoded.keys():
            parent = encoded.pop("pooling_parent")
            inverse = encoded.pop("pooling_inverse")
            parent.feat = encoded.feat[inverse]
            encoded = parent
        features = encoded.feat[encoded.inverse].float().cpu().numpy()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "sonata_features.npz"
    np.savez_compressed(output, coord=data["coord"], features=features)
    report = {
        "schema_version": "1.0", "status": "succeeded", "point_count": int(features.shape[0]),
        "feature_dim": int(features.shape[1]), "device": torch.cuda.get_device_name(0),
        "weight": str(args.weight.resolve()), "output": str(output.resolve()),
    }
    (args.output_dir / "sonata_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
