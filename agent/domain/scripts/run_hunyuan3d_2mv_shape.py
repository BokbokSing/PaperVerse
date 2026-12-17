#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


PROJECT_ROOT = Path(
    os.environ.get("LOWPOLY_PROJECT_ROOT", Path(__file__).resolve().parents[3])
).expanduser().resolve()
DEFAULT_MANIFEST = ROOT / "assets" / "hunyuan_mv_inputs" / "hunyuan_mv_input_manifest.json"
DEFAULT_OUTPUT_ROOT = ROOT / "artifacts" / "hunyuan3d_2mv"
DEFAULT_LOCAL_MODEL = PROJECT_ROOT / "vendor" / "hunyuan3d_models" / "Hunyuan3D-2mv"
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / "vendor" / ".hf_cache"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run local Hunyuan3D-2mv shape-only inference for a prepared multi-view input.")
    parser.add_argument("--object-id", required=True, help="Object id in hunyuan_mv_input_manifest.json.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Prepared Hunyuan multi-view input manifest.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT, help="Output root for Hunyuan artifacts.")
    parser.add_argument("--model", help="Explicit local model path. A Hugging Face model id requires --allow-remote-model-download.")
    parser.add_argument(
        "--allow-remote-model-download",
        action="store_true",
        help="Explicitly permit a Hugging Face model id. Provider bindings intentionally omit this flag.",
    )
    parser.add_argument("--subfolder", default="hunyuan3d-dit-v2-mv-turbo", help="Model subfolder. Use mv-turbo for first local validation.")
    parser.add_argument("--variant", default="fp16", help="Model variant.")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"], help="Inference device.")
    parser.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16"], help="Torch dtype.")
    parser.add_argument("--steps", type=int, default=12, help="Inference steps. Keep low for local CPU smoke runs.")
    parser.add_argument("--octree-resolution", type=int, default=192, help="Octree resolution for mesh extraction.")
    parser.add_argument("--num-chunks", type=int, default=8000, help="Chunk count for decoder/extraction.")
    parser.add_argument("--seed", type=int, default=12345, help="Random seed.")
    args = parser.parse_args(argv)
    model_reference = resolve_hunyuan_model_reference(args.model)

    output_dir = args.output_root / args.object_id
    model_dir = output_dir / "model"
    reports_dir = output_dir / "reports"
    model_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = reports_dir / "hunyuan3d_2mv_shape_report.json"
    output_glb = model_dir / "hunyuan3d_2mv_shape.glb"

    started = time.time()
    base_report: dict[str, Any] = {
        "schema_version": "v1",
        "stage": "hunyuan3d_2mv_shape",
        "object_id": args.object_id,
        "status": "started",
        "model": model_reference["reference"],
        "model_source": model_reference,
        "subfolder": args.subfolder,
        "variant": args.variant,
        "requested_device": args.device,
        "requested_dtype": args.dtype,
        "settings": {
            "steps": args.steps,
            "octree_resolution": args.octree_resolution,
            "num_chunks": args.num_chunks,
            "seed": args.seed,
        },
        "camera_contract": {
            "profile": "hunyuan3d_2mv_gltf_y_up_front_plus_z_v1",
            "input_view_order": ["front", "left", "back"],
            "mesh_coordinate_space": "gltf_y_up",
            "expected_up_axis": [0.0, 1.0, 0.0],
            "expected_front_camera_direction": [0.0, 0.0, 1.0],
            "confidence": 0.82,
            "claim_boundary": "This is an inference/export convention prior. CanonicalFrameGraph must still evaluate all 24 proper axis frames.",
        },
        "outputs": {
            "mesh_glb": _display_path(output_glb),
            "report": _display_path(report_path),
        },
        "claim_boundary": {
            "can_claim_generated_3d_shape": True,
            "can_claim_true_source_reconstruction": False,
            "can_claim_manufacturable_papercraft": False,
            "can_claim_uv_texture": False,
            "meaning": "Hunyuan output is a real multi-view generated shape mesh. It is evidence for geometry/part analysis, not proof of exact source reconstruction and not a cut/fold paper model.",
        },
    }

    try:
        import torch
        from PIL import Image
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

        manifest = _read_manifest(args.manifest)
        entry = _find_object(manifest, args.object_id)
        input_gate = _validate_input_gate(entry)
        images = _load_images(entry)
        device = _resolve_device(args.device, torch)
        dtype = _resolve_dtype(args.dtype, device, torch)
        base_report.update({
            "status": "loading_model",
            "manifest": _display_path(args.manifest),
            "input_views": {key: _display_path(Path(value)) for key, value in entry.get("views", {}).items()},
            "input_quality_gate": input_gate,
            "resolved_device": device,
            "resolved_dtype": str(dtype).replace("torch.", ""),
            "runtime": {
                "torch": getattr(torch, "__version__", ""),
                "mps_built": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_built()),
                "mps_available": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
                "cuda_available": bool(torch.cuda.is_available()),
                "hf_home": os.environ.get("HF_HOME", ""),
            },
        })
        _write_json(report_path, base_report)
        if input_gate.get("status") != "passed":
            raise RuntimeError(
                "Hunyuan input quality gate failed: "
                + "; ".join(input_gate.get("hard_failures") or ["clean multiview inputs required"])
            )

        model_validation = validate_hunyuan_model_reference(
            model_reference,
            subfolder=args.subfolder,
            variant=args.variant,
            allow_remote_download=args.allow_remote_model_download,
        )
        base_report["model_validation"] = model_validation
        _write_json(report_path, base_report)

        pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            model_reference["reference"],
            subfolder=args.subfolder,
            variant=args.variant,
            device=device,
            dtype=dtype,
        )
        base_report["status"] = "running_inference"
        _write_json(report_path, base_report)

        inference_start = time.time()
        mesh = pipeline(
            image=images,
            num_inference_steps=args.steps,
            octree_resolution=args.octree_resolution,
            num_chunks=args.num_chunks,
            generator=torch.manual_seed(args.seed),
            output_type="trimesh",
        )[0]
        output_glb.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(output_glb)
        elapsed = time.time() - inference_start
        topology = _mesh_topology_stats(mesh)
        topology_passed = bool(topology["status"] == "passed")
        can_segment = bool(topology.get("claims", {}).get("can_proceed_to_part_segmentation", False))
        can_continue_product = bool(topology.get("claims", {}).get("can_proceed_to_texture_or_abstract_mesh", False))
        generated_mesh_usable = _generated_mesh_is_usable(mesh, output_glb)
        base_report.update({
            "status": "succeeded" if topology_passed else "succeeded_diagnostic",
            "elapsed_seconds": round(time.time() - started, 3),
            "inference_seconds": round(elapsed, 3),
            "mesh": _mesh_stats(mesh),
            "mesh_topology_gate": topology,
            "claims": {
                **base_report["claim_boundary"],
                "can_claim_generated_3d_shape": topology_passed,
                "can_proceed_to_part_segmentation": can_segment,
                "can_proceed_to_texture_or_abstract_mesh": can_continue_product,
                "can_proceed_to_segmentation_texture_or_abstract_mesh": can_continue_product,
            },
            "outputs": {
                "mesh_glb": _display_path(output_glb),
                "report": _display_path(report_path),
            },
        })
        _write_json(report_path, base_report)
        print(json.dumps({
            "status": base_report["status"],
            "object_id": args.object_id,
            "mesh_glb": _display_path(output_glb),
            "report": _display_path(report_path),
            "inference_seconds": round(elapsed, 3),
        }, ensure_ascii=False))
        # Shape is followed by semantic part segmentation.  A disconnected
        # component that still needs semantic attribution is not a Shape
        # execution failure when the mesh is otherwise valid and the topology
        # gate explicitly permits segmentation.  The downstream segmentation
        # evidence gate owns the decision about whether that component is a
        # source-backed part or disposable debris.
        return _shape_exit_code(
            generated_mesh_usable=generated_mesh_usable,
            topology_passed=topology_passed,
            can_segment=can_segment,
        )
    except Exception as exc:
        base_report.update({
            "status": "failed",
            "elapsed_seconds": round(time.time() - started, 3),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "recommended_action": _recommended_action(str(exc)),
        })
        _write_json(report_path, base_report)
        print(json.dumps({
            "status": "failed",
            "object_id": args.object_id,
            "error": base_report["error"],
            "report": _display_path(report_path),
        }, ensure_ascii=False), file=sys.stderr)
        return 1


def resolve_hunyuan_model_reference(
    requested: str | None,
    *,
    project_root: Path | str | None = None,
    environ: dict[str, str] | None = None,
) -> dict[str, Any]:
    env = os.environ if environ is None else environ
    root = Path(project_root or env.get("LOWPOLY_PROJECT_ROOT") or PROJECT_ROOT).expanduser().resolve()
    if requested:
        value = requested
        source = "cli"
    elif env.get("LOWPOLY_HUNYUAN_SHAPE_MODEL"):
        value = env["LOWPOLY_HUNYUAN_SHAPE_MODEL"]
        source = "environment"
    else:
        value = str(root / "vendor" / "hunyuan3d_models" / "Hunyuan3D-2mv")
        source = "project_default"
    candidate = Path(value).expanduser()
    is_local = bool(
        source in {"environment", "project_default"}
        or candidate.is_absolute()
        or value.startswith(("./", "../", "~"))
        or candidate.exists()
    )
    if is_local:
        if not candidate.is_absolute():
            candidate = root / candidate
        reference = str(candidate.resolve())
        kind = "local"
    else:
        reference = value
        kind = "huggingface_hub"
    return {
        "reference": reference,
        "kind": kind,
        "source": source,
        "project_root": str(root),
    }


def validate_hunyuan_model_reference(
    model_reference: dict[str, Any],
    *,
    subfolder: str,
    variant: str,
    allow_remote_download: bool,
) -> dict[str, Any]:
    if model_reference["kind"] != "local":
        if not allow_remote_download:
            raise RuntimeError(
                "remote Hunyuan model download is disabled for Provider jobs; install weights locally or pass "
                "--allow-remote-model-download explicitly outside the Provider runtime"
            )
        return {"status": "remote_download_explicitly_allowed", "reference": model_reference["reference"]}

    root = Path(model_reference["reference"])
    model_dir = root / subfolder
    config_path = model_dir / "config.yaml"
    weight_candidates = [
        model_dir / f"model.{variant}.safetensors",
        model_dir / "model.safetensors",
    ]
    missing = []
    if not config_path.is_file():
        missing.append(str(config_path))
    if not any(path.is_file() for path in weight_candidates):
        missing.append("one of: " + ", ".join(str(path) for path in weight_candidates))
    if missing:
        raise FileNotFoundError("local Hunyuan Shape model is incomplete: " + "; ".join(missing))
    return {
        "status": "local_model_complete",
        "reference": str(root),
        "subfolder": subfolder,
        "config": str(config_path),
        "weight": str(next(path for path in weight_candidates if path.is_file())),
    }


def _read_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Hunyuan input manifest missing: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Hunyuan input manifest must be a JSON object: {path}")
    return data


def _find_object(manifest: dict[str, Any], object_id: str) -> dict[str, Any]:
    for entry in manifest.get("objects", []):
        if entry.get("object_id") == object_id:
            return entry
    known = ", ".join(str(entry.get("object_id")) for entry in manifest.get("objects", []))
    raise KeyError(f"object_id {object_id!r} not found in Hunyuan input manifest. Known: {known}")


def _validate_input_gate(entry: dict[str, Any]) -> dict[str, Any]:
    evidence = entry.get("capture_evidence", {})
    gate_value = evidence.get("hunyuan_input_quality_gate")
    if not gate_value:
        return {
            "status": "legacy_not_declared",
            "enforced": False,
            "reason": "manifest entry predates V1.11 clean-subject contract",
        }
    gate_path = _resolve_path(str(gate_value))
    if not gate_path.is_file():
        raise FileNotFoundError(f"Hunyuan input quality gate missing: {gate_path}")
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    passed = bool(
        gate.get("status") == "passed"
        and gate.get("claims", {}).get("can_claim_three_clean_hunyuan_inputs", False)
    )
    return {
        "status": "passed" if passed else "failed",
        "enforced": True,
        "report": _display_path(gate_path),
        "execution_disposition": "continue" if passed else "stop",
        "claim_level": "development" if passed else "diagnostic",
        "hard_failures": list(gate.get("hard_failures") or []),
    }


def _load_images(entry: dict[str, Any]) -> dict[str, Any]:
    from PIL import Image

    views = entry.get("views") or {}
    required = ("front", "left", "back")
    missing = [view for view in required if view not in views]
    if missing:
        raise ValueError(f"Hunyuan3D-2mv requires views {required}; missing: {missing}")
    images: dict[str, Any] = {}
    for key in required:
        path = _resolve_path(str(views[key]))
        if not path.exists():
            raise FileNotFoundError(f"Hunyuan view missing for {key}: {path}")
        images[key] = Image.open(path).convert("RGBA")
    return images


def _resolve_device(requested: str, torch: Any) -> str:
    if requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("requested cuda but torch.cuda.is_available() is false")
        if requested == "mps" and not (torch.backends.mps.is_built() and torch.backends.mps.is_available()):
            raise RuntimeError("requested mps but torch.backends.mps.is_available() is false")
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_built() and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _resolve_dtype(requested: str, device: str, torch: Any) -> Any:
    if requested == "float32":
        return torch.float32
    if requested == "float16":
        return torch.float16
    return torch.float16 if device in {"cuda", "mps"} else torch.float32


def _mesh_stats(mesh: Any) -> dict[str, Any]:
    vertices = getattr(mesh, "vertices", [])
    faces = getattr(mesh, "faces", [])
    stats = {
        "vertices": int(len(vertices)),
        "faces": int(len(faces)),
    }
    try:
        stats["bounds"] = [[float(v) for v in row] for row in mesh.bounds.tolist()]
        stats["is_watertight"] = bool(mesh.is_watertight)
    except Exception:
        pass
    return stats


def _generated_mesh_is_usable(mesh: Any, output_glb: Path) -> bool:
    """Execution succeeds when a real non-empty mesh artifact exists; quality remains separate."""
    return bool(
        output_glb.is_file()
        and output_glb.stat().st_size > 0
        and len(getattr(mesh, "vertices", [])) > 0
        and len(getattr(mesh, "faces", [])) > 0
    )


def _shape_exit_code(*, generated_mesh_usable: bool, topology_passed: bool, can_segment: bool) -> int:
    return 0 if generated_mesh_usable and topology_passed and can_segment else 2


def _mesh_topology_stats(mesh: Any) -> dict[str, Any]:
    import numpy as np

    face_count = int(len(getattr(mesh, "faces", [])))
    if face_count == 0:
        return {
            "status": "failed",
            "connected_component_count": 0,
            "tiny_fragment_face_ratio": 1.0,
            "hard_failures": ["generated_mesh_has_no_faces"],
        }
    try:
        labels = mesh.graph.connected_component_labels(mesh.face_adjacency, node_count=face_count)
    except AttributeError:
        import trimesh

        labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=face_count)
    sizes = np.bincount(np.asarray(labels, dtype=np.int64))
    tiny_threshold = max(8, round(face_count * 0.0001))
    tiny_faces = int(sizes[sizes < tiny_threshold].sum())
    tiny_ratio = tiny_faces / max(face_count, 1)
    component_count = int(len(sizes))
    significant_count = int(np.count_nonzero(sizes >= tiny_threshold))
    watertight = bool(getattr(mesh, "is_watertight", False))
    passed = bool(component_count <= 64 and significant_count <= 32 and tiny_ratio <= 0.01)
    failures = []
    if component_count > 64:
        failures.append("generated_mesh_connected_component_count_high")
    if significant_count > 32:
        failures.append("generated_mesh_significant_component_count_high")
    if tiny_ratio > 0.01:
        failures.append("generated_mesh_tiny_fragment_face_ratio_high")
    component_evidence = _component_evidence(mesh, labels, sizes)
    unresolved = [item for item in component_evidence if item.get("requires_semantic_resolution")]
    unresolved_tiny = [item for item in unresolved if item.get("classification") == "remote_tiny_fragment"]
    requires_component_resolution = bool(unresolved)
    can_segment = bool(passed)
    can_continue_product = bool(passed and not requires_component_resolution)
    return {
        "status": "passed" if passed else "failed",
        "connected_component_count": component_count,
        "significant_component_count": significant_count,
        "tiny_fragment_face_ratio": round(tiny_ratio, 6),
        "largest_component_face_ratio": round(float(sizes.max() / face_count), 6),
        "is_watertight": watertight,
        "component_evidence": component_evidence,
        "unresolved_component_count": len(unresolved),
        "remote_tiny_fragment_count": len(unresolved_tiny),
        "requires_semantic_component_resolution": requires_component_resolution,
        "thresholds": {
            "max_connected_component_count": 64,
            "max_significant_component_count": 32,
            "max_tiny_fragment_face_ratio": 0.01,
            "remote_tiny_max_face_ratio": 0.0005,
            "remote_tiny_min_surface_distance_ratio": 0.02,
        },
        "hard_failures": failures,
        "quality_warnings": (
            ["generated_mesh_disconnected_components_require_semantic_resolution"]
            if requires_component_resolution and passed
            else []
        ),
        "claims": {
            "can_proceed_to_part_segmentation": can_segment,
            "can_proceed_to_texture_or_abstract_mesh": can_continue_product,
            "can_claim_component_identity": False,
            "meaning": (
                "Geometry-only topology may permit semantic part segmentation. Disconnected components "
                "must be attributed to source-backed parts before texture, AbstractMesh, or product claims."
            ),
        },
        "recommended_action": (
            "try_next_ranked_clean_view_triplet_or_seed"
            if not passed
            else (
                "run_part_segmentation_and_component_evidence_gate"
                if requires_component_resolution
                else "continue"
            )
        ),
    }


def _component_evidence(mesh: Any, labels: Any, sizes: Any) -> list[dict[str, Any]]:
    import numpy as np

    face_count = max(int(len(getattr(mesh, "faces", []))), 1)
    if not hasattr(mesh, "submesh"):
        return []
    order = sorted(range(len(sizes)), key=lambda label: int(sizes[label]), reverse=True)
    parts: list[tuple[int, Any]] = []
    for label in order:
        face_ids = np.flatnonzero(np.asarray(labels) == label)
        try:
            part = mesh.submesh([face_ids], append=True, repair=False)
        except (AttributeError, TypeError, ValueError):
            return []
        parts.append((label, part))
    if not parts:
        return []

    diagonal = max(float(np.linalg.norm(np.asarray(getattr(mesh, "extents", [1.0, 1.0, 1.0])))), 1e-8)
    nearest_trees: dict[int, Any] = {}
    try:
        from scipy.spatial import cKDTree

        nearest_trees[0] = cKDTree(np.asarray(parts[0][1].vertices))
    except (ImportError, ValueError):
        pass

    evidence: list[dict[str, Any]] = []
    for rank, (label, part) in enumerate(parts):
        ratio = float(len(part.faces) / face_count)
        nearest_ratio = 0.0 if rank == 0 else None
        tree = nearest_trees.get(0)
        if tree is not None and rank > 0 and len(part.vertices):
            distances, _ = tree.query(np.asarray(part.vertices), k=1)
            nearest_ratio = float(np.min(distances) / diagonal)
        remote_tiny = bool(
            rank > 0
            and ratio <= 0.0005
            and nearest_ratio is not None
            and nearest_ratio >= 0.02
        )
        near_surface_degenerate = bool(
            rank > 0
            and len(part.faces) <= 2
            and ratio <= 0.0005
            and nearest_ratio is not None
            and nearest_ratio <= 0.0001
        )
        evidence.append({
            "rank": rank,
            "component_label": int(label),
            "face_count": int(len(part.faces)),
            "face_ratio": round(ratio, 8),
            "centroid": [round(float(value), 6) for value in np.asarray(part.centroid)],
            "extents": [round(float(value), 6) for value in np.asarray(part.extents)],
            "nearest_main_surface_distance_ratio": (
                round(nearest_ratio, 6) if nearest_ratio is not None else None
            ),
            "classification": (
                "main_component"
                if rank == 0
                else (
                    "remote_tiny_fragment"
                    if remote_tiny
                    else ("near_surface_degenerate_fragment" if near_surface_degenerate else "unresolved_part_candidate")
                )
            ),
            "requires_semantic_resolution": bool(rank > 0 and not near_surface_degenerate),
        })
    return evidence


def _recommended_action(error: str) -> str:
    lower = error.lower()
    if "local hunyuan shape model" in lower or "remote hunyuan model download is disabled" in lower:
        return (
            "Install the Hunyuan3D-2mv subfolder under LOWPOLY_HUNYUAN_SHAPE_MODEL or "
            "LOWPOLY_PROJECT_ROOT/vendor/hunyuan3d_models/Hunyuan3D-2mv, then rerun the Provider job."
        )
    if "cuda" in lower or "mps" in lower or "memory" in lower or "mps backend" in lower:
        return "Use an available accelerator or lower steps/octree/num_chunks. Current Mac may only have CPU execution."
    if "connection" in lower or "timeout" in lower or "huggingface" in lower or "401" in lower or "403" in lower:
        return "Use the explicit weight download command outside the Provider, then point LOWPOLY_HUNYUAN_SHAPE_MODEL at it."
    return "Inspect traceback and rerun after fixing the local Hunyuan environment."


def _resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
