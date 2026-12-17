#!/usr/bin/env python3
"""Build and verify the isolated five-view cartoon-abstraction handoff."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


PANEL_SIZE = 512
FOUR_VIEWS = ("front", "right", "back", "front_right")
FIVE_VIEWS = ("front", "left", "back", "right", "front_right")
FOUR_POSITIONS = {
    "front": (0, 0),
    "right": (1, 0),
    "back": (0, 1),
    "front_right": (1, 1),
}
FIVE_POSITIONS = {
    "front": (0, 0),
    "left": (1, 0),
    "back": (2, 0),
    "right": (0, 1),
    "front_right": (1, 1),
}
REQUIRED_DGX_SETTINGS = (
    "model_id",
    "checkpoint_sha256",
    "sampler",
    "steps",
    "seed",
    "guidance_scale",
    "reference_image_strength",
    "edit_strength",
    "container_or_environment_id",
)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _copy(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def _copy_rgb(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    with Image.open(source) as opened:
        image = opened.convert("RGB").resize(
            (PANEL_SIZE, PANEL_SIZE), Image.Resampling.LANCZOS
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)


def _copy_four_view_board(source: Path, destination: Path) -> None:
    if not source.is_file():
        raise FileNotFoundError(source)
    with Image.open(source) as opened:
        image = opened.convert("RGB")
    if image.width != image.height or image.width % 2:
        raise ValueError(f"expected a square divisible 2x2 board: {source}")
    image = image.resize(
        (PANEL_SIZE * 2, PANEL_SIZE * 2), Image.Resampling.LANCZOS
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)


def _open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as opened:
        return opened.convert("RGB").resize(
            (PANEL_SIZE, PANEL_SIZE), Image.Resampling.LANCZOS
        )


def _split_board(path: Path) -> dict[str, Image.Image]:
    with Image.open(path) as opened:
        board = opened.convert("RGB")
    if board.size != (PANEL_SIZE * 2, PANEL_SIZE * 2):
        raise ValueError(
            f"four-view board must be 1024x1024, received {board.size}: {path}"
        )
    return {
        view: board.crop(
            (
                column * PANEL_SIZE,
                row * PANEL_SIZE,
                (column + 1) * PANEL_SIZE,
                (row + 1) * PANEL_SIZE,
            )
        )
        for view, (column, row) in FOUR_POSITIONS.items()
    }


def _foreground_mask(image: Image.Image) -> np.ndarray:
    array = np.asarray(image.convert("RGB"), dtype=np.float64)
    border = np.concatenate(
        (
            array[:12].reshape(-1, 3),
            array[-12:].reshape(-1, 3),
            array[:, :12].reshape(-1, 3),
            array[:, -12:].reshape(-1, 3),
        ),
        axis=0,
    )
    background = np.median(border, axis=0)
    border_distance = np.linalg.norm(border - background, axis=1)
    threshold = max(18.0, float(np.percentile(border_distance, 95)) + 8.0)
    return np.linalg.norm(array - background, axis=2) > threshold


def _bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _mask_stats(mask: np.ndarray) -> dict[str, Any]:
    bounds = _bbox(mask)
    if bounds is None:
        return {"coverage": 0.0, "bbox": None, "center": None, "size": None}
    left, top, right, bottom = bounds
    height, width = mask.shape
    return {
        "coverage": float(np.mean(mask)),
        "bbox": [left, top, right, bottom],
        "center": [(left + right) / (2 * width), (top + bottom) / (2 * height)],
        "size": [(right - left) / width, (bottom - top) / height],
    }


def _iou(left: np.ndarray, right: np.ndarray) -> float:
    union = np.count_nonzero(left | right)
    return 1.0 if union == 0 else float(np.count_nonzero(left & right) / union)


def _edge_density(image: Image.Image, mask: np.ndarray) -> float:
    edges = np.asarray(
        image.convert("L").filter(ImageFilter.FIND_EDGES), dtype=np.float64
    )
    interior = np.asarray(
        Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MinFilter(5))
    ) > 0
    support = interior & mask
    if not np.any(support):
        return 0.0
    return float(np.mean(edges[support] > 28.0))


def _normalized_mask(mask: np.ndarray, size: int = 128) -> np.ndarray:
    bounds = _bbox(mask)
    if bounds is None:
        return np.zeros((size, size), dtype=bool)
    crop = Image.fromarray(mask.astype(np.uint8) * 255).crop(bounds)
    return np.asarray(crop.resize((size, size), Image.Resampling.NEAREST)) > 0


def _diagnose_pair(source: Image.Image, candidate: Image.Image) -> dict[str, Any]:
    source_mask = _foreground_mask(source)
    candidate_mask = _foreground_mask(candidate)
    source_stats = _mask_stats(source_mask)
    candidate_stats = _mask_stats(candidate_mask)
    if source_stats["bbox"] is None:
        raise ValueError("source view has no detectable foreground")
    failures: list[str] = []
    center_drift: float | None = None
    size_ratio: list[float] | None = None
    if candidate_stats["bbox"] is None:
        failures.append("empty_foreground")
    else:
        center_drift = float(
            np.linalg.norm(
                np.asarray(candidate_stats["center"], dtype=np.float64)
                - np.asarray(source_stats["center"], dtype=np.float64)
            )
        )
        size_ratio = [
            candidate_stats["size"][axis]
            / max(source_stats["size"][axis], 1.0e-12)
            for axis in range(2)
        ]
        if center_drift > 0.16:
            failures.append("center_drift")
        if any(value < 0.60 or value > 1.35 for value in size_ratio):
            failures.append("bbox_size_drift")
    silhouette_iou = _iou(source_mask, candidate_mask)
    if silhouette_iou < 0.38:
        failures.append("silhouette_iou")
    source_edge_density = _edge_density(source, source_mask)
    candidate_edge_density = _edge_density(candidate, candidate_mask)
    return {
        "source": source_stats,
        "candidate": candidate_stats,
        "center_drift": center_drift,
        "bbox_size_ratio": size_ratio,
        "raw_silhouette_iou": silhouette_iou,
        "source_edge_density": source_edge_density,
        "candidate_edge_density": candidate_edge_density,
        "edge_density_ratio": candidate_edge_density
        / max(source_edge_density, 1.0e-12),
        "hard_failures": failures,
    }


def _build_five_view_board(view_paths: dict[str, Path], destination: Path) -> None:
    label_height = 30
    row_height = PANEL_SIZE + label_height
    board = Image.new("RGB", (PANEL_SIZE * 3, row_height * 2), (245, 245, 245))
    draw = ImageDraw.Draw(board)
    for view in FIVE_VIEWS:
        column, row = FIVE_POSITIONS[view]
        x, y = column * PANEL_SIZE, row * row_height
        board.paste(_open_rgb(view_paths[view]), (x, y))
        draw.text((x + 8, y + PANEL_SIZE + 7), view, fill=(20, 20, 20))
    destination.parent.mkdir(parents=True, exist_ok=True)
    board.save(destination)


def _protocol() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "scope": {
            "starts_from": "five calibrated 3D-rendered PNG views",
            "ends_at": "five reviewed polygon/cartoon abstraction PNG views",
            "excluded_stages": [
                "3D reconstruction",
                "VSA",
                "Layer-A",
                "Layer-B",
                "unfolding",
                "tabs",
                "packing",
            ],
        },
        "views": list(FIVE_VIEWS),
        "four_view_layout": {
            "top_left": "front",
            "top_right": "right",
            "bottom_left": "back",
            "bottom_right": "front_right",
        },
        "stages": [
            {
                "id": "v1_baseline",
                "prompt": "prompts/prompt_v1.md",
                "ordered_inputs": [
                    {
                        "index": 1,
                        "path": "inputs/source_four_view_board.png",
                        "role": "3D-rendered identity/camera/silhouette board",
                    }
                ],
                "expected_output": "work/v1_four_view_board.png",
            },
            {
                "id": "v3_targeted_simplification",
                "prompt": "prompts/prompt_v3.md",
                "ordered_inputs": [
                    {
                        "index": 1,
                        "path": "inputs/source_four_view_board.png",
                        "role": "immutable 3D-rendered identity/camera/silhouette reference",
                    },
                    {
                        "index": 2,
                        "path": "work/v1_four_view_board.png",
                        "role": "edit target produced by V1",
                    },
                ],
                "expected_output": "work/v3_four_view_board.png",
            },
            {
                "id": "v4_targeted_left",
                "prompt": "prompts/prompt_v4_left.md",
                "ordered_inputs": [
                    {
                        "index": 1,
                        "path": "inputs/rendered_3d_views/left.png",
                        "role": "immutable 3D-rendered left-view reference",
                    },
                    {
                        "index": 2,
                        "path": "work/v3_four_view_board.png",
                        "role": "accepted abstraction style and crease-density reference",
                    },
                ],
                "expected_output": "work/left.png",
            },
        ],
        "final_assembly": {
            "front": "V3 top-left panel",
            "right": "V3 top-right panel",
            "back": "V3 bottom-left panel",
            "front_right": "V3 bottom-right panel",
            "left": "V4 targeted-left output",
        },
        "why_two_generation_shapes": (
            "The accepted V3 prompt was validated as a 2x2 board. Left is added "
            "with a separate targeted edit instead of introducing an untested "
            "five-panel layout that could increase duplicate or camera drift."
        ),
    }


def _run_config_template() -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "status": "template_requires_dgx_values_before_generation",
        "output_resolution": [1024, 1024],
        "left_output_resolution": [512, 512],
        "generation": {name: None for name in REQUIRED_DGX_SETTINGS},
        "required_before_promoted_run": list(REQUIRED_DGX_SETTINGS),
        "original_reference_run": {
            "tool": "Codex built-in image generation",
            "model_identifier_exposed": False,
            "seed_exposed": False,
            "pixel_deterministic_replay_claimed": False,
        },
    }


def _manual_review_text() -> str:
    return """# Five-View Human Review\n\nReference sample decision: **accepted as the prompt-stage handoff example**.\n\nThis decision applies only to the five generated images. It does not claim that\nthey are calibrated projections of one recovered mesh. Machine metrics are\ndiagnostics and cannot replace this review.\n\n## Required review for every DGX run\n\n- [ ] Same subject identity and characteristic silhouette in all five views.\n- [ ] Correct front, left, back, right, and front-right cameras.\n- [ ] Head/body proportions and semantic attachments remain cross-view compatible.\n- [ ] No missing, fused, duplicated, or spike-like limbs/parts.\n- [ ] No invented anatomy, moved tail/accessory, or generic replacement subject.\n- [ ] Large coherent planes replace near-coplanar and decorative subdivisions.\n- [ ] Important landmarks and silhouette-supporting turns remain readable.\n- [ ] No dense low-poly triangulation, dark texture blocks, labels, or panel drift.\n\nA machine pass without all applicable human checks is `needs_human_review`, not\na promoted result.\n"""


def _readme_text() -> str:
    return """# Cross-View Cartoon Five-View DGX Handoff\n\nThis package starts from **five images rendered from one 3D model** and ends at\nfive polygon/cartoon abstraction images. It does not use the original real\nphoto as an image-model input. It deliberately contains no 3D reconstruction,\nVSA, Layer-A, Layer-B, or unfolding stage.\n\n## Why the final output has five views\n\nUse `front / left / back / right / front_right`. Five views make opposite-side\npart and silhouette drift visible. Do not generate a new five-panel board in\none call: the accepted V3 behavior was validated on a 2x2 board. Run the\nvalidated four-view stages first, then generate `left` as a targeted edit.\n\n## Run order\n\n1. V1: `inputs/source_four_view_board.png` -> `work/v1_four_view_board.png`.\n2. V3: Image 1 = the same source board; configured image model = V1; write\n   `work/v3_four_view_board.png`. Input order is part of the contract.\n3. V4-left: Image 1 = `inputs/rendered_3d_views/left.png`; configured image model = V3; write\n   `work/left.png`.\n4. Split the V3 board into four named panels and combine them with `left`.\n5. Run `python code/verify_bundle.py verify --bundle .` and complete\n   `reports/MANUAL_REVIEW.md`.\n\nThe `reference/` directory shows the accepted sample intermediate and output.\nIt is evidence, not an image fallback for a different subject.\n\n## Reproducibility\n\nCopy `run_config.template.json` to `run_config.json` and fill every generation\nfield before a DGX run. The original image tool did not expose a model ID or\nseed, so the saved reference cannot honestly claim pixel-identical replay. A\nfixed DGX checkpoint, checksum, seed, sampler, steps, strengths, and environment\nmake subsequent DGX runs reproducible within that environment.\n\n## Acceptance\n\n`reports/acceptance_report.json` contains gross layout/silhouette/line-density\ngates. It must have no hard failure, but promotion still requires the human\nchecklist. The sample's V3 edge-density reduction is about 20% versus V1; the\n40-50% reduction written in the prompt was an objective, not an achieved fact.\n"""


def _artifact_manifest(root: Path) -> dict[str, Any]:
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "artifact_manifest.json":
            files.append(
                {
                    "path": path.relative_to(root).as_posix(),
                    "sha256": _sha256(path),
                    "size_bytes": path.stat().st_size,
                }
            )
    return {"schema_version": "1.0", "file_count": len(files), "files": files}


def _acceptance_report(bundle: Path) -> dict[str, Any]:
    source_paths = {
        view: bundle / "inputs" / "rendered_3d_views" / f"{view}.png"
        for view in FIVE_VIEWS
    }
    output_paths = {
        view: bundle / "reference" / "output" / "views" / f"{view}.png"
        for view in FIVE_VIEWS
    }
    panels = []
    hard_failures: list[str] = []
    source_masks: dict[str, np.ndarray] = {}
    output_masks: dict[str, np.ndarray] = {}
    for view in FIVE_VIEWS:
        source = _open_rgb(source_paths[view])
        output = _open_rgb(output_paths[view])
        source_masks[view] = _foreground_mask(source)
        output_masks[view] = _foreground_mask(output)
        result = _diagnose_pair(source, output)
        result.update(
            {
                "view": view,
                "source": source_paths[view].relative_to(bundle).as_posix(),
                "candidate": output_paths[view].relative_to(bundle).as_posix(),
            }
        )
        hard_failures.extend(f"{view}:{item}" for item in result["hard_failures"])
        panels.append(result)

    duplicate_pairs = []
    source_normalized = {
        view: _normalized_mask(source_masks[view]) for view in FIVE_VIEWS
    }
    output_normalized = {
        view: _normalized_mask(output_masks[view]) for view in FIVE_VIEWS
    }
    for left_index, left in enumerate(FIVE_VIEWS):
        for right in FIVE_VIEWS[left_index + 1 :]:
            source_similarity = _iou(source_normalized[left], source_normalized[right])
            output_similarity = _iou(output_normalized[left], output_normalized[right])
            if output_similarity >= 0.97 and output_similarity - source_similarity >= 0.08:
                duplicate_pairs.append(
                    {
                        "views": [left, right],
                        "source_normalized_silhouette_iou": source_similarity,
                        "candidate_normalized_silhouette_iou": output_similarity,
                    }
                )
    if duplicate_pairs:
        hard_failures.append("probable_duplicate_views")

    source_board = _split_board(bundle / "inputs" / "source_four_view_board.png")
    v1_board = _split_board(bundle / "reference" / "intermediate" / "v1_four_view_board.png")
    v3_board = _split_board(bundle / "reference" / "output" / "v3_four_view_board.png")
    v1_ratios = []
    v3_ratios = []
    for view in FOUR_VIEWS:
        source_mask = _foreground_mask(source_board[view])
        source_density = _edge_density(source_board[view], source_mask)
        v1_ratios.append(
            _edge_density(v1_board[view], _foreground_mask(v1_board[view]))
            / max(source_density, 1.0e-12)
        )
        v3_ratios.append(
            _edge_density(v3_board[view], _foreground_mask(v3_board[view]))
            / max(source_density, 1.0e-12)
        )
    mean_v1_ratio = float(np.mean(v1_ratios))
    mean_v3_ratio = float(np.mean(v3_ratios))
    reduction = 1.0 - mean_v3_ratio / max(mean_v1_ratio, 1.0e-12)
    mean_iou = float(np.mean([item["raw_silhouette_iou"] for item in panels]))
    mean_center = float(np.mean([item["center_drift"] for item in panels]))
    promotion_gates = {
        "mean_raw_silhouette_iou_at_least_0p80": mean_iou >= 0.80,
        "mean_center_drift_at_most_0p05": mean_center <= 0.05,
        "v3_edge_density_reduction_vs_v1_at_least_0p15": reduction >= 0.15,
    }
    if not all(promotion_gates.values()):
        hard_failures.extend(
            f"promotion_gate:{name}"
            for name, passed in promotion_gates.items()
            if not passed
        )
    return {
        "schema_version": "1.0",
        "status": (
            "passed_machine_gates_requires_human_review"
            if not hard_failures
            else "failed_machine_gates"
        ),
        "input_kind": "calibrated_3d_render_images",
        "original_photo_used_as_generation_input": False,
        "final_views": list(FIVE_VIEWS),
        "panels": panels,
        "probable_duplicate_view_pairs": duplicate_pairs,
        "summary": {
            "mean_raw_silhouette_iou": mean_iou,
            "mean_center_drift": mean_center,
            "v1_mean_edge_density_ratio": mean_v1_ratio,
            "v3_mean_edge_density_ratio": mean_v3_ratio,
            "v3_edge_density_reduction_vs_v1": reduction,
        },
        "promotion_gates": promotion_gates,
        "hard_failures": hard_failures,
        "human_review_required": True,
        "machine_check_is_not_identity_or_anatomy_acceptance": True,
    }


def build_bundle(prompt_lab: Path, five_view_lab: Path, output: Path) -> dict[str, Any]:
    """Create a portable reference package from the frozen accepted experiment."""

    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty bundle: {output}")
    output.mkdir(parents=True, exist_ok=True)
    source_view_root = five_view_lab / "input" / "source_views"
    final_view_root = five_view_lab / "ai" / "views"
    for view in FIVE_VIEWS:
        _copy_rgb(
            source_view_root / f"{view}.png",
            output / "inputs" / "rendered_3d_views" / f"{view}.png",
        )
        _copy_rgb(
            final_view_root / f"{view}.png",
            output / "reference" / "output" / "views" / f"{view}.png",
        )
    _copy_four_view_board(
        prompt_lab / "input" / "source_four_view_board.png",
        output / "inputs" / "source_four_view_board.png",
    )
    for prompt in ("prompt_v1.md", "prompt_v3.md"):
        _copy(prompt_lab / "prompts" / prompt, output / "prompts" / prompt)
    _copy(
        five_view_lab / "prompts" / "prompt_v4_left.md",
        output / "prompts" / "prompt_v4_left.md",
    )
    _copy(
        prompt_lab / "candidates" / "prompt_v1.png",
        output / "reference" / "raw" / "prompt_v1_provider_output.png",
    )
    _copy_four_view_board(
        prompt_lab / "candidates" / "prompt_v1.png",
        output / "reference" / "intermediate" / "v1_four_view_board.png",
    )
    _copy(
        prompt_lab / "candidates" / "prompt_v3.png",
        output / "reference" / "raw" / "prompt_v3_provider_output.png",
    )
    _copy_four_view_board(
        prompt_lab / "candidates" / "prompt_v3.png",
        output / "reference" / "output" / "v3_four_view_board.png",
    )
    _copy(
        five_view_lab / "ai" / "generated" / "prompt_v4_left.png",
        output / "reference" / "intermediate" / "v4_left_raw.png",
    )
    _copy(
        prompt_lab / "review" / "prompt_iteration_report.json",
        output / "reports" / "original_prompt_iteration_report.json",
    )
    _copy(Path(__file__), output / "code" / "verify_bundle.py")
    (output / "README.md").write_text(_readme_text(), encoding="utf-8")
    (output / "reports" / "MANUAL_REVIEW.md").write_text(
        _manual_review_text(), encoding="utf-8"
    )
    (output / "requirements.txt").write_text("numpy\nPillow\n", encoding="utf-8")
    _write_json(output / "protocol.json", _protocol())
    _write_json(output / "run_config.template.json", _run_config_template())
    _build_five_view_board(
        {
            view: output / "inputs" / "rendered_3d_views" / f"{view}.png"
            for view in FIVE_VIEWS
        },
        output / "inputs" / "rendered_3d_views_contact_sheet.png",
    )
    _build_five_view_board(
        {
            view: output / "reference" / "output" / "views" / f"{view}.png"
            for view in FIVE_VIEWS
        },
        output / "reference" / "output" / "five_view_contact_sheet.png",
    )
    report = _acceptance_report(output)
    _write_json(output / "reports" / "acceptance_report.json", report)
    provenance = {
        "schema_version": "1.0",
        "status": "auditable_reference_not_pixel_deterministic",
        "input_kind": "calibrated_3d_render_images",
        "original_photo_bundled": False,
        "original_photo_used_as_generation_input": False,
        "reference_generator": "Codex built-in image generation",
        "model_identifier_exposed": False,
        "seed_exposed": False,
        "prompt_sha256": {
            name: _sha256(output / "prompts" / name)
            for name in ("prompt_v1.md", "prompt_v3.md", "prompt_v4_left.md")
        },
        "ordered_inputs_are_part_of_protocol": True,
        "claim_boundary": (
            "The package reproduces the workflow, prompts, reference ordering, "
            "sample inputs, outputs, and gates. Pixel-identical replay requires "
            "DGX to fill run_config.json with fixed generation settings."
        ),
    }
    _write_json(output / "reports" / "provenance.json", provenance)
    _write_json(output / "artifact_manifest.json", _artifact_manifest(output))
    return report


def verify_bundle(bundle: Path) -> dict[str, Any]:
    """Verify hashes, protocol boundaries, image contract, and sample metrics."""

    required = [
        "README.md",
        "protocol.json",
        "run_config.template.json",
        "artifact_manifest.json",
        "code/verify_bundle.py",
        "reports/MANUAL_REVIEW.md",
        "reports/acceptance_report.json",
    ]
    failures = [name for name in required if not (bundle / name).is_file()]
    protocol_path = bundle / "protocol.json"
    if protocol_path.is_file():
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        if protocol.get("views") != list(FIVE_VIEWS):
            failures.append("protocol_view_contract")
        stages = {item["id"]: item for item in protocol.get("stages", [])}
        v3_inputs = stages.get("v3_targeted_simplification", {}).get(
            "ordered_inputs", []
        )
        left_inputs = stages.get("v4_targeted_left", {}).get("ordered_inputs", [])
        if [item.get("path") for item in v3_inputs] != [
            "inputs/source_four_view_board.png",
            "work/v1_four_view_board.png",
        ]:
            failures.append("v3_input_order")
        if [item.get("path") for item in left_inputs] != [
            "inputs/rendered_3d_views/left.png",
            "work/v3_four_view_board.png",
        ]:
            failures.append("left_input_order")
    forbidden_path_tokens = {"hunyuan", "layer_a", "layer_b", "unfold"}
    for path in bundle.rglob("*"):
        if path.is_file() and any(
            token in part.lower() for token in forbidden_path_tokens for part in path.parts
        ):
            failures.append(f"out_of_scope_path:{path.relative_to(bundle)}")
    for view in FIVE_VIEWS:
        for relative in (
            Path("inputs/rendered_3d_views") / f"{view}.png",
            Path("reference/output/views") / f"{view}.png",
        ):
            path = bundle / relative
            if not path.is_file():
                failures.append(f"missing_view:{relative.as_posix()}")
                continue
            with Image.open(path) as image:
                if image.size != (PANEL_SIZE, PANEL_SIZE):
                    failures.append(f"view_size:{relative.as_posix()}:{image.size}")
    manifest_path = bundle / "artifact_manifest.json"
    manifest_mismatches = []
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in manifest.get("files", []):
            path = bundle / item["path"]
            if not path.is_file():
                manifest_mismatches.append(f"missing:{item['path']}")
            elif _sha256(path) != item["sha256"]:
                manifest_mismatches.append(f"sha256:{item['path']}")
        failures.extend(f"manifest:{item}" for item in manifest_mismatches)
    try:
        live_report = _acceptance_report(bundle)
    except (FileNotFoundError, ValueError, OSError) as error:
        live_report = {"status": "could_not_compute", "error": str(error)}
        failures.append("acceptance_report_recompute")
    else:
        if live_report["status"] != "passed_machine_gates_requires_human_review":
            failures.extend(live_report["hard_failures"])
    run_config_path = bundle / "run_config.json"
    missing_dgx_settings: list[str] = []
    if run_config_path.is_file():
        run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
        generation = run_config.get("generation", {})
        missing_dgx_settings = [
            field for field in REQUIRED_DGX_SETTINGS if generation.get(field) is None
        ]
        failures.extend(f"run_config:{field}" for field in missing_dgx_settings)
    return {
        "schema_version": "1.0",
        "status": "verified" if not failures else "failed",
        "bundle": str(bundle.resolve()),
        "failures": sorted(set(failures)),
        "manifest_mismatches": manifest_mismatches,
        "reference_acceptance": live_report,
        "dgx_run_config_present": run_config_path.is_file(),
        "missing_dgx_settings": missing_dgx_settings,
        "human_review_required": True,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build")
    build.add_argument("--prompt-lab", type=Path, required=True)
    build.add_argument("--five-view-lab", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--bundle", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "build":
        result = build_bundle(args.prompt_lab, args.five_view_lab, args.output)
    else:
        result = verify_bundle(args.bundle)
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.command == "verify" and result["status"] != "verified":
        sys.exit(1)


if __name__ == "__main__":
    main()
