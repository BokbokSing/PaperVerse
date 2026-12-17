#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from src.lowpoly_paper.assembly_video import (
    update_effect_report_with_assembly_video,
    write_effect_assembly_video_manifest,
)
from src.lowpoly_paper.fold_validation import (
    build_gore_edge_mate_map,
    build_gore_fold_map,
    validate_gore_reverse_assembly,
)
from src.lowpoly_paper.gore_apple import (
    build_gore_apple_body_model,
    make_deformed_gore_apple_mesh,
    panel_outline_points,
)
from src.lowpoly_paper.mesh import write_obj


def main() -> int:
    parser = argparse.ArgumentParser(description="Render verified gore-apple assembly evidence with Blender and ffmpeg")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--object-id", default="gore-apple-assembly")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--frame-count", type=int, default=96)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    args = parser.parse_args()

    effect_dir = args.output_dir.resolve()
    effect_dir.mkdir(parents=True, exist_ok=True)
    body = build_gore_apple_body_model()
    fold_map = build_gore_fold_map(body)
    edge_mates = build_gore_edge_mate_map(body, fold_map)
    reverse = validate_gore_reverse_assembly(body, fold_map, edge_mates)
    if not reverse.get("qa", {}).get("can_claim_hand_buildable"):
        raise RuntimeError(f"gore apple reverse-assembly gate failed: {reverse.get('qa', {}).get('issues')}")

    _write_json(effect_dir / "gore_body_model.json", body)
    _write_json(effect_dir / "fold_map.json", fold_map)
    _write_json(effect_dir / "edge_mate_map.json", edge_mates)
    _write_json(effect_dir / "reverse_assembly_report.json", reverse)
    write_obj(make_deformed_gore_apple_mesh(body), effect_dir / "model.obj")
    (effect_dir / "layout.svg").write_text(_layout_svg(body), encoding="utf-8")
    _write_json(
        effect_dir / "effect_report.json",
        {
            "schema_version": "v1",
            "algorithm_id": "gore_ellipsoid_apple",
            "object_id": args.object_id,
            "artifacts": {
                "gore_body_model": "gore_body_model.json",
                "fold_map": "fold_map.json",
                "edge_mate_map": "edge_mate_map.json",
                "reverse_assembly_report": "reverse_assembly_report.json",
                "layout_svg": "layout.svg",
                "model_obj": "model.obj",
            },
            "qa": {
                "watertight": make_deformed_gore_apple_mesh(body).validation_report()["watertight"],
                "can_claim_hand_buildable": True,
            },
        },
    )
    manifest = write_effect_assembly_video_manifest(
        effect_dir,
        object_id=args.object_id,
        fps=args.fps,
        frame_count=max(96, args.frame_count),
        resolution=(args.width, args.height),
    )
    if not manifest.get("qa", {}).get("can_render_video_evidence"):
        raise RuntimeError(f"assembly manifest gate failed: {manifest.get('qa', {}).get('issues')}")

    script = Path(__file__).with_name("blender_effect_assembly_video.py")
    frames_root = effect_dir / manifest["outputs"]["frames_dir"]
    if frames_root.exists():
        shutil.rmtree(frames_root)
    subprocess.run(
        [
            "blender",
            "--background",
            "--python",
            str(script),
            "--",
            "--effect-dir",
            str(effect_dir),
            "--manifest",
            str(effect_dir / "assembly_video_manifest.json"),
        ],
        check=True,
    )
    animation_dir = effect_dir / manifest["outputs"]["animation_frames_dir"]
    frames = sorted(animation_dir.glob("frame_*.png"))
    if len(frames) != int(manifest["render_settings"]["frame_count"]):
        raise RuntimeError(
            "Blender did not produce the required frame sequence: "
            f"expected {manifest['render_settings']['frame_count']}, got {len(frames)}"
        )
    render_report_path = effect_dir / manifest["outputs"]["render_report"]
    if not render_report_path.is_file():
        raise RuntimeError("Blender did not produce assembly_video_report.json")
    video = effect_dir / manifest["outputs"]["video"]
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(args.fps),
            "-i",
            str(effect_dir / manifest["outputs"]["animation_frames_dir"] / "frame_%04d.png"),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(video),
        ],
        check=True,
    )
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration,size:stream=codec_name,width,height,nb_frames",
            "-of",
            "json",
            str(video),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    render_report = json.loads(render_report_path.read_text(encoding="utf-8"))
    render_report["status"] = "video_encoded"
    render_report["video_evidence"] = {
        "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
        "size_bytes": video.stat().st_size,
        "ffprobe": json.loads(probe.stdout),
    }
    _write_json(render_report_path, render_report)
    report = update_effect_report_with_assembly_video(effect_dir, manifest, rendered=True)
    print(json.dumps({"status": "passed", "video": str(video), "assembly_video": report["assembly_video"]}))
    return 0


def _layout_svg(body: dict[str, Any]) -> str:
    profiles = body["gore_panel_spec"]["profiles"]
    paths = []
    x = 15.0
    for profile in profiles:
        width = max(row["half_width_left_mm"] + row["half_width_right_mm"] for row in profile["rows"])
        points = panel_outline_points(profile, x + width / 2.0, 15.0)
        encoded = " ".join(f"{px:.2f},{260.0 - py:.2f}" for px, py in points)
        paths.append(f'<polygon points="{encoded}" fill="#d93445" fill-opacity="0.18" stroke="#111827" stroke-width="0.6"/>')
        x += width + 4.0
    width = max(420.0, x + 15.0)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}mm" height="260mm" '
        f'viewBox="0 0 {width:.2f} 260">' + "".join(paths) + "</svg>\n"
    )


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
