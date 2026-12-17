#!/usr/bin/env python3
"""Render one mesh and run the audited five-view cartoon image workflow."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.api_client import ExternalProviderClient  # noqa: E402
from src.lowpoly_paper.config import Settings  # noqa: E402

RESOURCE_ROOT = ROOT / "resources" / "cross_view_cartoon_five"
FOUR_LAYOUT = (("front", 0, 0), ("right", 1, 0), ("back", 0, 1), ("front_right", 1, 1))
FIVE_VIEWS = ("front", "left", "back", "right", "front_right")


def _progress(value: float, stage: str, message: str, completed: int, total: int) -> None:
    path = os.environ.get("LOWPOLY_PROGRESS_PATH", "")
    if not path:
        return
    Path(path).write_text(json.dumps({
        "progress": value,
        "progress_detail": {"stage": stage, "message": message, "completed": completed, "total": total},
    }), encoding="utf-8")


def _png_bytes(image: Image.Image) -> bytes:
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def _load_square(path: Path, size: int = 512) -> Image.Image:
    with Image.open(path) as opened:
        return opened.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)


def _normalize_board(payload: bytes) -> Image.Image:
    with Image.open(io.BytesIO(payload)) as opened:
        return opened.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)


def _four_board(render_dir: Path) -> Image.Image:
    board = Image.new("RGB", (1024, 1024), "white")
    for name, column, row in FOUR_LAYOUT:
        board.paste(_load_square(render_dir / f"{name}.png"), (column * 512, row * 512))
    return board


def _split_board(board: Image.Image, output: Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    output.mkdir(parents=True, exist_ok=True)
    for name, column, row in FOUR_LAYOUT:
        path = output / f"{name}.png"
        board.crop((column * 512, row * 512, (column + 1) * 512, (row + 1) * 512)).save(path)
        paths[name] = path
    return paths


def _contact_sheet(paths: dict[str, Path], output: Path) -> None:
    board = Image.new("RGB", (1536, 1084), (245, 245, 245))
    draw = ImageDraw.Draw(board)
    positions = {"front": (0, 0), "left": (1, 0), "back": (2, 0), "right": (0, 1), "front_right": (1, 1)}
    for name, (column, row) in positions.items():
        x, y = column * 512, row * 542
        board.paste(_load_square(paths[name]), (x, y))
        draw.text((x + 8, y + 517), name, fill=(20, 20, 20))
    board.save(output)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-glb", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    output = args.output_dir.resolve()
    rendered = output / "inputs" / "rendered_3d_views"
    rendered.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(ROOT / "scripts" / "render_cross_view_five.py"),
        "--input-mesh", str(args.input_glb.resolve()), "--output-dir", str(rendered), "--resolution", "512",
    ]
    subprocess.run(command, cwd=ROOT.parent, check=True)
    _progress(0.15, "render", "Five calibrated mesh views rendered", 1, 5)

    source_board = _four_board(rendered)
    source_board_path = output / "inputs" / "source_four_view_board.png"
    source_board.save(source_board_path)
    prompts = {name: (RESOURCE_ROOT / "prompts" / f"prompt_{name}.md").read_text(encoding="utf-8") for name in ("v1", "v3", "v4_left")}
    client = ExternalProviderClient(Settings.from_env(), timeout=900)
    work = output / "work"
    work.mkdir(parents=True, exist_ok=True)

    v1 = _normalize_board(client.edit_images(prompts["v1"], [_png_bytes(source_board)]))
    v1_path = work / "v1_four_view_board.png"
    v1.save(v1_path)
    _progress(0.40, "v1_baseline", "Baseline four-view cartoon board generated", 2, 5)
    v3 = _normalize_board(client.edit_images(prompts["v3"], [_png_bytes(source_board), _png_bytes(v1)]))
    v3_path = work / "v3_four_view_board.png"
    v3.save(v3_path)
    _progress(0.65, "v3_simplification", "Cross-view simplification board generated", 3, 5)
    left_source = _load_square(rendered / "left.png")
    left_payload = client.edit_images(prompts["v4_left"], [_png_bytes(left_source), _png_bytes(v3)])
    with Image.open(io.BytesIO(left_payload)) as opened:
        left = opened.convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)

    final_views = output / "views"
    paths = _split_board(v3, final_views)
    paths["left"] = final_views / "left.png"
    left.save(paths["left"])
    _progress(0.82, "v4_left", "Targeted left view generated and five views assembled", 4, 5)
    _contact_sheet(paths, output / "five_view_contact_sheet.png")

    # Reuse the first-party handoff's exact machine gates against this live run.
    reference = output / "reference"
    (reference / "intermediate").mkdir(parents=True, exist_ok=True)
    (reference / "output" / "views").mkdir(parents=True, exist_ok=True)
    shutil.copy2(v1_path, reference / "intermediate" / "v1_four_view_board.png")
    shutil.copy2(v3_path, reference / "output" / "v3_four_view_board.png")
    for name, path in paths.items():
        shutil.copy2(path, reference / "output" / "views" / f"{name}.png")
    spec = importlib.util.spec_from_file_location("crossview_verify", RESOURCE_ROOT / "code" / "verify_bundle.py")
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load cross-view verifier")
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    report = verifier._acceptance_report(output)
    reports = output / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "acceptance_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    shutil.copy2(RESOURCE_ROOT / "README.md", reports / "workflow_scope.md")
    provenance = {
        "schema_version": "1.0", "input_mesh": str(args.input_glb.resolve()), "input_sha256": _sha256(args.input_glb),
        "renderer": "blender_orthographic_five_view", "image_provider": "OpenAI-compatible external image endpoint",
        "image_model": Settings.from_env().external_image_model, "ordered_inputs_preserved": True,
        "human_review_required": True, "scope_ends_at": "five polygon/cartoon abstraction PNG views",
    }
    (reports / "provenance.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _progress(0.95, "acceptance", "Machine gates evaluated; human review remains required", 5, 5)
    artifacts = {f"view_{name}": f"views/{name}.png" for name in FIVE_VIEWS}
    artifacts.update({"contact_sheet": "five_view_contact_sheet.png", "acceptance_report": "reports/acceptance_report.json", "provenance": "reports/provenance.json"})
    status = "succeeded_needs_human_review" if not report["hard_failures"] else "failed_machine_gates"
    (output / "tool_result.json").write_text(json.dumps({"schema_version": "1.0", "tool": "image.cross_view_cartoon_five", "status": status, "artifacts": artifacts, "report": report}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "hard_failures": report["hard_failures"], "human_review_required": True}))
    return 0 if not report["hard_failures"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
