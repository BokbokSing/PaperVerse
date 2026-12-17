#!/usr/bin/env python3
"""Validate Xiaobai's deterministic runtime atlas and write a compact QA report."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
ATLAS_PATH = ROOT / "public/assets/animations/mascot/xiaobai/spritesheet.png"
MANIFEST_PATH = ROOT / "assets-source/mascot/xiaobai/model/animation-manifest.json"
REPORT_PATH = ROOT / "docs/qa/mascot-v3/validation.json"
MODEL_PATH = ROOT / "assets-source/mascot/xiaobai/model/xiaobai-rig.glb"


def read_glb_json(path: Path) -> tuple[dict[str, object], bytes]:
    payload = path.read_bytes()
    if payload[:4] != b"glTF" or struct.unpack_from("<I", payload, 4)[0] != 2:
        raise SystemExit("Xiaobai model is not a GLB 2.0 file")
    if struct.unpack_from("<I", payload, 8)[0] != len(payload):
        raise SystemExit("Xiaobai GLB header length does not match the file")
    json_length, chunk_type = struct.unpack_from("<II", payload, 12)
    if chunk_type != 0x4E4F534A:
        raise SystemExit("Xiaobai GLB is missing its leading JSON chunk")
    document = json.loads(payload[20 : 20 + json_length].decode("utf-8").rstrip("\x00 "))
    return document, payload


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    model, model_payload = read_glb_json(MODEL_PATH)
    geometry = manifest["geometry"]
    columns = int(geometry["columns"])
    rows = int(geometry["rows"])
    cell_width = int(geometry["cellWidth"])
    cell_height = int(geometry["cellHeight"])
    expected_size = (columns * cell_width, rows * cell_height)

    atlas = Image.open(ATLAS_PATH).convert("RGBA")
    if atlas.size != expected_size:
        raise SystemExit(f"atlas size {atlas.size} != {expected_size}")

    pixels = atlas.load()
    transparent_rgb_residue = 0
    for y in range(atlas.height):
        for x in range(atlas.width):
            red, green, blue, alpha = pixels[x, y]
            if alpha == 0 and (red != 0 or green != 0 or blue != 0):
                transparent_rgb_residue += 1
    if transparent_rgb_residue:
        raise SystemExit(
            f"atlas has {transparent_rgb_residue} fully transparent pixels with RGB residue"
        )

    cells: list[dict[str, object]] = []
    for motion in manifest["motions"]:
        row = int(motion["row"])
        for column in range(int(motion["frames"])):
            bounds = (
                column * cell_width,
                row * cell_height,
                (column + 1) * cell_width,
                (row + 1) * cell_height,
            )
            cell = atlas.crop(bounds)
            alpha = cell.getchannel("A")
            bbox = alpha.getbbox()
            if bbox is None:
                raise SystemExit(f"empty cell: {motion['id']}[{column}]")
            if bbox[0] == 0 or bbox[1] == 0 or bbox[2] == cell_width or bbox[3] == cell_height:
                raise SystemExit(f"cropped/touching cell edge: {motion['id']}[{column}] bbox={bbox}")
            occupied = sum(1 for value in alpha.get_flattened_data() if value > 0)
            cells.append(
                {
                    "motion": motion["id"],
                    "frame": column,
                    "alphaBbox": list(bbox),
                    "occupiedPixels": occupied,
                }
            )

    motion_ids = [motion["id"] for motion in manifest["motions"]]
    expected_motions = [
        "sway",
        "wave",
        "nod",
        "cheer",
        "bow",
        "thinking",
        "waiting",
        "fold",
        "sleep",
        "curious",
        "flutter",
        "stretch",
    ]
    if motion_ids != expected_motions:
        raise SystemExit(f"unexpected motion order: {motion_ids}")

    node_names = {node.get("name") for node in model.get("nodes", [])}
    required_nodes = {
        "Xiaobai",
        "cube-net-rig",
        "front-face",
        "top-hinge",
        "bottom-hinge",
        "back-hinge",
        "left-hinge",
        "right-hinge",
    }
    missing_nodes = sorted(required_nodes - node_names)
    if missing_nodes:
        raise SystemExit(f"Xiaobai GLB is missing rig nodes: {missing_nodes}")
    animation_ids = [animation.get("name") for animation in model.get("animations", [])]
    if animation_ids != expected_motions:
        raise SystemExit(f"unexpected GLB animation order: {animation_ids}")
    animation_channel_counts = {
        str(animation.get("name")): len(animation.get("channels", []))
        for animation in model.get("animations", [])
    }
    invalid_channel_counts = {
        name: count for name, count in animation_channel_counts.items() if count != 8
    }
    if invalid_channel_counts:
        raise SystemExit(f"unexpected GLB animation channel counts: {invalid_channel_counts}")

    report = {
        "ok": True,
        "atlas": str(ATLAS_PATH.relative_to(ROOT)),
        "size": list(atlas.size),
        "mode": atlas.mode,
        "motions": motion_ids,
        "cells": len(cells),
        "transparentRgbResidue": transparent_rgb_residue,
        "model": {
            "path": str(MODEL_PATH.relative_to(ROOT)),
            "bytes": len(model_payload),
            "sha256": hashlib.sha256(model_payload).hexdigest(),
            "nodes": len(model.get("nodes", [])),
            "meshes": len(model.get("meshes", [])),
            "animations": animation_ids,
            "animationChannelCounts": animation_channel_counts,
            "requiredRigNodes": sorted(required_nodes),
        },
        "cellMetrics": cells,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Validated Xiaobai atlas: {atlas.width}x{atlas.height}, "
        f"{len(motion_ids)} motions, {len(cells)} non-empty uncropped cells, "
        f"{len(animation_ids)} GLB animation clips."
    )


if __name__ == "__main__":
    main()
