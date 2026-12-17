from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .primitives import write_abstract_mesh
from .vsa_layer_a.mesh_io import load_and_admit_glb, sha256_path
from .vsa_layer_a.pipeline import LayerAConfig, run as run_vsa_layer_a


BACKENDS = ("template", "vsa_layer_a", "partfield_mc")


def build_abstract_mesh(
    source_mesh: Path,
    output_dir: Path,
    *,
    primitive_graph: Path | None = None,
    partfield_mesh: Path | None = None,
    backend: str = "auto",
    fallback_backend: str = "auto",
    vsa_budgets: tuple[int, ...] = (128, 192, 256),
    vsa_thresholds: tuple[float, ...] = (0.15, 0.3, 0.6),
    vsa_metric: str = "l21",
    vsa_switch_sweeps: int = 20,
    vsa_maximum_self_intersection_pairs: int = 16,
    vsa_extremal_refinement_enabled: bool = True,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Run interchangeable AbstractMesh backends behind one artifact contract.

    ``auto`` preserves the trusted template route when it produces a product
    result.  When that route is only diagnostic, the real-mesh VSA route is
    evaluated and wins if it passes its machine geometry gate.  Explicit
    backend selection runs only that backend unless execution fails, in which
    case the configured fallback is attempted.
    """

    source_mesh = source_mesh.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    graph = _read_object(primitive_graph) if primitive_graph else None
    order = _execution_order(backend, fallback_backend, graph is not None, partfield_mesh is not None)
    attempts: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []

    for name in order:
        candidate_dir = output_dir / "candidates" / name
        try:
            if name == "template":
                if graph is None:
                    raise ValueError("template backend requires inputs.primitive_graph")
                candidate = _run_template(source_mesh, graph, candidate_dir)
            elif name == "vsa_layer_a":
                candidate = _run_vsa(
                    source_mesh,
                    candidate_dir,
                    budgets=vsa_budgets,
                    thresholds=vsa_thresholds,
                    metric=vsa_metric,
                    switch_sweeps=vsa_switch_sweeps,
                    maximum_self_intersection_pairs=vsa_maximum_self_intersection_pairs,
                    extremal_refinement_enabled=vsa_extremal_refinement_enabled,
                    progress_callback=progress_callback,
                )
            else:
                if partfield_mesh is None:
                    raise ValueError("partfield_mc backend requires inputs.partfield_mesh")
                candidate = _run_partfield_mc(partfield_mesh.resolve(), candidate_dir)
            attempts.append(_attempt_record(name, candidate))
            if candidate.get("artifact_output_written"):
                candidates.append(candidate)
        except Exception as exc:
            attempts.append({
                "backend": name,
                "execution_status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "artifact_output_written": False,
                "product_output_written": False,
                "machine_gate_passed": False,
            })

        if backend != "auto" and candidates:
            break
        if backend == "auto" and candidates and candidates[-1].get("product_output_written"):
            break

    selected = _select_candidate(candidates)
    if selected is None:
        detail = "; ".join(f"{item['backend']}: {item.get('error', 'no usable artifact')}" for item in attempts)
        raise RuntimeError(f"all AbstractMesh backends failed: {detail}")

    canonical_obj = output_dir / "model" / "abstract_mesh.obj"
    canonical_glb = output_dir / "model" / "abstract_mesh.glb"
    canonical_obj.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(selected["obj_path"], canonical_obj)
    shutil.copy2(selected["glb_path"], canonical_glb)

    selection = {
        "schema_version": "1.0",
        "stage": "abstract_backend_selection",
        "requested_backend": backend,
        "requested_fallback_backend": fallback_backend,
        "selected_backend": selected["backend"],
        "selection_reason": _selection_reason(selected, backend),
        "attempts": attempts,
        "interchangeability": {
            "canonical_obj": "model/abstract_mesh.obj",
            "canonical_glb": "model/abstract_mesh.glb",
            "manufacturing_coordinate_system": "z_up",
            "viewer_coordinate_system": "gltf_y_up",
            "viewer_vertex_transform": ["x", "z", "-y"],
            "downstream_contract_unchanged": True,
        },
    }
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "abstract_backend_selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = dict(selected["report"])
    report.update({
        "backend": selected["backend"],
        "backend_selection": selection,
        "abstract_mesh": "model/abstract_mesh.obj",
        "viewer_mesh": "model/abstract_mesh.glb",
        "artifact_output_written": True,
    })
    (reports_dir / "abstract_mesh_quality.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def _execution_order(backend: str, fallback: str, has_graph: bool, has_partfield: bool) -> list[str]:
    if backend not in {"auto", *BACKENDS}:
        raise ValueError(f"unknown AbstractMesh backend: {backend}")
    if fallback not in {"auto", "none", *BACKENDS}:
        raise ValueError(f"unknown AbstractMesh fallback backend: {fallback}")
    if backend == "auto":
        order = ["template"] if has_graph else []
        if has_partfield:
            order.append("partfield_mc")
        order.append("vsa_layer_a")
        return order
    order = [backend]
    automatic = {
        "template": "vsa_layer_a",
        "vsa_layer_a": "template" if has_graph else ("partfield_mc" if has_partfield else "none"),
        "partfield_mc": "template" if has_graph else "vsa_layer_a",
    }
    resolved_fallback = automatic[backend] if fallback == "auto" else fallback
    if resolved_fallback != "none" and resolved_fallback != backend:
        order.append(resolved_fallback)
    return order


def _run_template(source_mesh: Path, graph: dict[str, Any], root: Path) -> dict[str, Any]:
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    obj = root / "model" / "abstract_mesh.obj"
    report = write_abstract_mesh(source_mesh, obj, reports, graph)
    glb = root / "model" / "abstract_mesh.glb"
    _export_glb(obj, glb)
    return {
        "backend": "template",
        "obj_path": obj,
        "glb_path": glb,
        "report": report,
        "artifact_output_written": True,
        "product_output_written": bool(report.get("product_output_written")),
        "machine_gate_passed": bool(report.get("manufacturable")),
    }


def _run_partfield_mc(source_mesh: Path, root: Path) -> dict[str, Any]:
    import trimesh

    scene = trimesh.load(source_mesh, force="scene", process=False)
    face_count = sum(len(mesh.faces) for mesh in scene.geometry.values())
    if face_count <= 0:
        raise ValueError("PartField MC candidate has no renderable faces")
    obj = root / "model" / "abstract_mesh.obj"
    glb = root / "model" / "abstract_mesh.glb"
    obj.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_mesh, obj)
    _export_glb(obj, glb)
    report = {
        "schema_version": "1.0",
        "stage": "abstract_mesh",
        "status": "succeeded_diagnostic",
        "algorithm": "partfield_mc_cuboid_candidate",
        "face_count": int(face_count),
        "artifact_output_written": True,
        "product_output_written": False,
        "fabrication_ready": False,
        "human_geometry_promotion_required": True,
        "commercial_use_permitted": False,
        "note": "Class-agnostic PartField cuboids remain diagnostic until semantic, connector, and manufacturing gates pass.",
    }
    return {
        "backend": "partfield_mc",
        "obj_path": obj,
        "glb_path": glb,
        "report": report,
        "artifact_output_written": True,
        "product_output_written": False,
        "machine_gate_passed": True,
    }


def _run_vsa(
    source_mesh: Path,
    root: Path,
    *,
    budgets: tuple[int, ...],
    thresholds: tuple[float, ...],
    metric: str,
    switch_sweeps: int,
    maximum_self_intersection_pairs: int,
    extremal_refinement_enabled: bool,
    progress_callback: Callable[[dict[str, Any]], None] | None,
) -> dict[str, Any]:
    admitted_source, normalization = _prepare_vsa_source(source_mesh, root)
    result = run_vsa_layer_a(
        admitted_source,
        root,
        config=LayerAConfig(
            budgets=budgets,
            thresholds=thresholds,
            metric=metric,
            switch_sweeps=switch_sweeps,
            maximum_self_intersection_pairs=maximum_self_intersection_pairs,
            extremal_refinement_enabled=extremal_refinement_enabled,
        ),
        progress_callback=progress_callback,
    )
    passed = bool(result.get("stage_gate", {}).get("status") == "passed")
    selected = root / ("selected" if passed else "diagnostic_selected")
    obj = selected / "repaired_triangles.obj"
    glb = selected / "repaired_triangles.glb"
    artifact_written = obj.is_file() and glb.is_file()
    report = {
        "schema_version": "1.0",
        "stage": "abstract_mesh",
        "status": "succeeded_diagnostic" if artifact_written else "failed",
        "algorithm": result.get("algorithm"),
        "machine_gate_passed": passed,
        "product_output_written": False,
        "fabrication_ready": False,
        "human_geometry_promotion_required": True,
        "source_normalization": normalization,
        "note": (
            "VSA Layer-A supplies a real-mesh geometry carrier. Its machine gate does not promote "
            "the carrier to product quality until human geometry review and downstream manufacturing gates pass."
        ),
        "vsa_layer_a": result,
    }
    return {
        "backend": "vsa_layer_a",
        "obj_path": obj,
        "glb_path": glb,
        "report": report,
        "artifact_output_written": artifact_written,
        "product_output_written": False,
        "machine_gate_passed": passed,
    }


def _prepare_vsa_source(source_mesh: Path, root: Path) -> tuple[Path, dict[str, Any]]:
    """Keep strict Layer-A admission while repairing a derived Hunyuan copy.

    Hunyuan commonly emits a handful of zero-area triangles. They can make a
    visually closed surface fail strict manifold admission because their
    repeated edges have more than two owners. The immutable provider artifact
    is never changed; only a checksum-tracked geometry-only derivative is fed
    to VSA, and that derivative must pass the original strict admission check.
    """

    source_mesh = source_mesh.resolve()
    try:
        _, receipt = load_and_admit_glb(source_mesh)
        return source_mesh, {
            "schema_version": "1.0",
            "status": "not_required",
            "original_sha256": receipt["sha256_before"],
            "vsa_input_sha256": receipt["sha256_before"],
            "original_artifact_immutable": True,
        }
    except ValueError as admission_error:
        if source_mesh.suffix.lower() != ".glb" or not source_mesh.is_file():
            raise
        admission_reason = str(admission_error)

    import trimesh

    loaded = trimesh.load(source_mesh, force="scene", process=False)
    if not isinstance(loaded, trimesh.Scene):
        loaded = trimesh.Scene(loaded)
    mesh = loaded.to_geometry() if hasattr(loaded, "to_geometry") else loaded.dump(concatenate=True)
    if not isinstance(mesh, trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError("VSA topology normalization requires a non-empty triangle mesh")

    original_vertex_count = int(len(mesh.vertices))
    original_face_count = int(len(mesh.faces))
    nondegenerate = np.asarray(mesh.nondegenerate_faces(), dtype=bool)
    removed_degenerate = int(len(nondegenerate) - int(nondegenerate.sum()))
    mesh.update_faces(nondegenerate)
    unique = np.asarray(mesh.unique_faces(), dtype=bool)
    removed_duplicates = int(len(unique) - int(unique.sum()))
    mesh.update_faces(unique)
    mesh.remove_unreferenced_vertices()
    trimesh.repair.fix_winding(mesh)
    trimesh.repair.fix_normals(mesh, multibody=True)

    normalized = root / "input_normalization" / "source.normalized.glb"
    normalized.parent.mkdir(parents=True, exist_ok=True)
    payload = mesh.export(file_type="glb")
    if not isinstance(payload, bytes) or not payload:
        raise ValueError("topology normalization did not export a GLB")
    normalized.write_bytes(payload)
    _, normalized_receipt = load_and_admit_glb(normalized)
    report = {
        "schema_version": "1.0",
        "status": "normalized_derived_copy",
        "reason": admission_reason,
        "original_path": str(source_mesh),
        "original_sha256": sha256_path(source_mesh),
        "original_artifact_immutable": True,
        "normalized_path": str(normalized),
        "vsa_input_sha256": normalized_receipt["sha256_before"],
        "operations": [
            "apply_scene_node_transforms",
            "remove_degenerate_faces",
            "remove_duplicate_faces",
            "remove_unreferenced_vertices",
            "repair_winding_and_normals",
            "strict_closed_oriented_manifold_readmission",
        ],
        "original_vertex_count": original_vertex_count,
        "original_face_count": original_face_count,
        "normalized_vertex_count": int(len(mesh.vertices)),
        "normalized_face_count": int(len(mesh.faces)),
        "removed_degenerate_face_count": removed_degenerate,
        "removed_duplicate_face_count": removed_duplicates,
        "strict_admission": normalized_receipt["topology"],
    }
    (normalized.parent / "topology_normalization.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return normalized, report


def _select_candidate(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    usable = [item for item in candidates if item.get("artifact_output_written")]
    if not usable:
        return None
    return max(
        usable,
        key=lambda item: (
            bool(item.get("product_output_written")),
            bool(item.get("machine_gate_passed")),
            {"template": 0, "partfield_mc": 1, "vsa_layer_a": 2}.get(str(item.get("backend")), -1),
        ),
    )


def _attempt_record(name: str, candidate: dict[str, Any]) -> dict[str, Any]:
    return {
        "backend": name,
        "execution_status": "succeeded",
        "artifact_output_written": bool(candidate.get("artifact_output_written")),
        "product_output_written": bool(candidate.get("product_output_written")),
        "machine_gate_passed": bool(candidate.get("machine_gate_passed")),
    }


def _selection_reason(selected: dict[str, Any], requested: str) -> str:
    if requested != "auto":
        return "explicit_backend_completed"
    if selected.get("product_output_written"):
        return "product_backed_template_available"
    if selected.get("backend") == "vsa_layer_a" and selected.get("machine_gate_passed"):
        return "template_was_diagnostic_and_vsa_machine_gate_passed"
    return "best_available_diagnostic_artifact"


def _read_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON input must be an object: {path}")
    return payload


def _export_glb(obj_path: Path, glb_path: Path) -> None:
    import trimesh

    scene = trimesh.load(obj_path, force="scene", process=False)
    if not scene.geometry or sum(len(mesh.faces) for mesh in scene.geometry.values()) == 0:
        raise ValueError("generated AbstractMesh OBJ contains no renderable faces")
    # Manufacturing geometry is authored Z-up, while glTF viewers (including
    # Three.js) interpret +Y as up.  Keep the canonical OBJ unchanged for the
    # cut/unfold chain and rotate only the browser-facing GLB.  This is the
    # inverse of the input normalization used by abstract.plan:
    # glTF (x, y, z) -> internal (x, -z, y).
    scene.apply_transform(
        np.asarray(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
    )
    glb_path.parent.mkdir(parents=True, exist_ok=True)
    payload = scene.export(file_type="glb")
    if not isinstance(payload, bytes) or not payload:
        raise ValueError("trimesh did not produce a non-empty AbstractMesh GLB")
    glb_path.write_bytes(payload)
