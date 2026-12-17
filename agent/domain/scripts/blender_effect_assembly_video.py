from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import bpy
from mathutils import Vector


def main() -> int:
    args = _parse_args()
    effect_dir = Path(args.effect_dir)
    manifest_path = Path(args.manifest)
    manifest = _read_json(manifest_path)
    body = _read_json(effect_dir / manifest["source_artifacts"]["gore_body_model"])
    fold_map = _read_json(effect_dir / manifest["source_artifacts"]["fold_map"])
    edge_mates = _read_json(effect_dir / manifest["source_artifacts"]["edge_mate_map"])
    reverse_assembly = _read_json(effect_dir / manifest["source_artifacts"]["reverse_assembly_report"])

    _clear_scene()
    materials = _materials()
    panel_objects = _build_panel_shape_key_objects(body, fold_map, edge_mates, materials)
    feature_objects = _build_feature_objects(body, materials)
    label_objects = _build_labels(body, edge_mates, materials)
    _animate_panels(panel_objects, manifest)
    _animate_features(feature_objects, manifest)
    _animate_label_visibility(label_objects, manifest)
    _add_phase_title(manifest, materials)
    _add_camera_and_lights()
    frames_dir = effect_dir / manifest["outputs"]["frames_dir"]
    frames_dir.mkdir(parents=True, exist_ok=True)
    (effect_dir / manifest["outputs"]["animation_frames_dir"]).mkdir(parents=True, exist_ok=True)
    render_settings = manifest["render_settings"]
    _configure_scene(render_settings, effect_dir / manifest["outputs"]["animation_frames_dir"])
    _render_key_frames(manifest, effect_dir)
    bpy.ops.render.render(animation=True)

    report = {
        "schema_version": "v1",
        "stage": "assembly_video_render",
        "status": "frames_rendered",
        "tool": "blender_cli",
        "algorithm": manifest["algorithm"],
        "source_manifest": manifest_path.name,
        "claim_boundary": manifest["claim_boundary"],
        "outputs": {
            "video": manifest["outputs"]["video"],
            "render_report": manifest["outputs"]["render_report"],
            "frames_dir": manifest["outputs"]["frames_dir"],
            "key_frames": manifest["outputs"]["key_frames"],
            "animation_frames_dir": manifest["outputs"]["animation_frames_dir"],
            "video": manifest["outputs"]["video"],
        },
        "scene": {
            "panel_objects": len(panel_objects),
            "feature_objects": len(feature_objects),
            "label_objects": len(label_objects),
            "frame_start": bpy.context.scene.frame_start,
            "frame_end": bpy.context.scene.frame_end,
            "fps": bpy.context.scene.render.fps,
        },
        "evidence": {
            "fold_map_ok": bool(fold_map.get("qa", {}).get("ok")),
            "edge_mate_map_ok": bool(edge_mates.get("qa", {}).get("ok")),
            "reverse_assembly_ok": bool(reverse_assembly.get("qa", {}).get("ok")),
            "not_a_physics_simulation": True,
            "video_encoder_required": True,
        },
    }
    _write_json(effect_dir / manifest["outputs"]["render_report"], report)
    manifest["qa"]["frame_sequence_rendered"] = True
    manifest["qa"]["can_claim_video_evidence"] = False
    _write_json(manifest_path, manifest)
    return 0


def _build_panel_shape_key_objects(
    body: dict[str, Any],
    fold_map: dict[str, Any],
    edge_mates: dict[str, Any],
    materials: dict[str, bpy.types.Material],
) -> list[bpy.types.Object]:
    profiles = body["gore_panel_spec"]["profiles"]
    panel_count = max(1, len(profiles))
    unit = float(body.get("units_per_mm", 0.01) or 0.01)
    max_len = max(float(profile.get("centerline_length_mm", 1.0)) for profile in profiles) * unit
    panel_width = max(
        max(float(row["half_width_left_mm"]) + float(row["half_width_right_mm"]) for row in profile.get("rows", []))
        for profile in profiles
    ) * unit
    spacing = panel_width * 1.36
    start_x = -spacing * (panel_count - 1) / 2.0
    flat_y = -1.42
    top_shift = 0.04
    objects = []
    for index, profile in enumerate(profiles):
        u_range = profile.get("u_range")
        if isinstance(u_range, (list, tuple)) and len(u_range) == 2:
            u0, u1 = (float(u_range[0]), float(u_range[1]))
        else:
            u0 = 2.0 * math.pi * index / panel_count
            u1 = 2.0 * math.pi * (index + 1) / panel_count
        rows = profile["rows"]
        assembled_vertices = []
        flat_vertices = []
        center_x = start_x + index * spacing
        for row in rows:
            v = float(row.get("v", row.get("t", 0.0)))
            left = _surface_point(body, float(u0), v)
            right = _surface_point(body, float(u1), v)
            assembled_vertices.extend([left, right])
            z = float(row["centerline_mm"]) * unit - max_len * 0.5 + top_shift
            flat_vertices.extend([
                (center_x - float(row["half_width_left_mm"]) * unit, flat_y, z),
                (center_x + float(row["half_width_right_mm"]) * unit, flat_y, z),
            ])
        faces = []
        for row_index in range(len(rows) - 1):
            a = row_index * 2
            faces.append((a, a + 1, a + 3, a + 2))
        mesh = bpy.data.meshes.new(f"{profile['panel_id']}_mesh")
        mesh.from_pydata(assembled_vertices, [], faces)
        mesh.update()
        obj = bpy.data.objects.new(profile["panel_id"], mesh)
        bpy.context.collection.objects.link(obj)
        obj.data.materials.append(materials["apple_dark" if index % 2 == 0 else "apple_red"])
        obj.shape_key_add(name="Basis")
        flat_key = obj.shape_key_add(name="flat_2d")
        for vert_index, co in enumerate(flat_vertices):
            flat_key.data[vert_index].co = co
        objects.append(obj)
    _add_wireframe_overlay(objects, materials["edge_line"])
    _add_flat_edge_labels(profiles, fold_map, edge_mates, unit, start_x, spacing, flat_y, max_len, materials)
    return objects


def _build_feature_objects(body: dict[str, Any], materials: dict[str, bpy.types.Material]) -> list[bpy.types.Object]:
    anchors = body.get("feature_anchors", {})
    stem = anchors.get("stem_anchor", {})
    leaf = anchors.get("leaf_anchor", {})
    stem_pos = tuple(float(v) for v in stem.get("position", [0, 0, 0]))
    stem_h = float(stem.get("stem_height", 0.18))
    stem_r = float(stem.get("stem_radius", 0.025))
    bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=stem_r, depth=stem_h, location=(stem_pos[0], stem_pos[1], stem_pos[2] + stem_h * 0.45))
    stem_obj = bpy.context.object
    stem_obj.name = "S01_stem_insert"
    stem_obj.data.materials.append(materials["stem"])
    stem_obj["assembled_location"] = stem_obj.location[:]
    stem_obj["flat_location"] = (1.13, -1.42, 0.36)

    leaf_pos = tuple(float(v) for v in leaf.get("position", [0.18, -0.08, 1.02]))
    leaf_obj = _make_leaf_mesh("L01_leaf_layer", leaf_pos, width=0.28, height=0.16, material=materials["leaf"])
    leaf_obj["assembled_location"] = leaf_obj.location[:]
    leaf_obj["flat_location"] = (1.40, -1.42, 0.30)
    return [stem_obj, leaf_obj]


def _build_labels(body: dict[str, Any], edge_mates: dict[str, Any], materials: dict[str, bpy.types.Material]) -> list[bpy.types.Object]:
    labels = []
    labels.append(_text("2D edge labels map to 3D seams", (-0.92, -1.44, 0.94), 0.044, materials["label"]))
    labels.append(_text("S01 stem slot / L01 leaf layer", (1.02, -1.44, 0.54), 0.034, materials["label"]))
    final = ""
    for item in edge_mates.get("side_seams", []):
        if item.get("final_closure"):
            final = item.get("label", "")
    if final:
        labels.append(_text(f"final closure: {final}", (0.76, -1.44, -0.62), 0.036, materials["warn"]))
    return labels


def _add_flat_edge_labels(
    profiles: list[dict[str, Any]],
    fold_map: dict[str, Any],
    edge_mates: dict[str, Any],
    unit: float,
    start_x: float,
    spacing: float,
    flat_y: float,
    max_len: float,
    materials: dict[str, bpy.types.Material],
) -> None:
    _ = fold_map
    top_labels = {item["from_edge"].split(".")[0]: item["label"] for item in edge_mates.get("top_closure", [])}
    bottom_labels = {item["from_edge"].split(".")[0]: item["label"] for item in edge_mates.get("bottom_closure", [])}
    side_labels = {item["from_edge"].split(".")[0]: item["label"] for item in edge_mates.get("side_seams", [])}
    for index, profile in enumerate(profiles):
        center_x = start_x + index * spacing
        panel_id = profile["panel_id"]
        _text(side_labels.get(panel_id, f"W{index + 1:02d}"), (center_x + spacing * 0.36, flat_y - 0.01, -0.03), 0.027, materials["label"])
        _text(top_labels.get(panel_id, f"T{index + 1:02d}"), (center_x - spacing * 0.16, flat_y - 0.01, max_len * 0.5 + 0.055), 0.024, materials["label"])
        _text(bottom_labels.get(panel_id, f"B{index + 1:02d}"), (center_x - spacing * 0.18, flat_y - 0.01, -max_len * 0.5 - 0.055), 0.024, materials["label"])


def _animate_panels(objects: list[bpy.types.Object], manifest: dict[str, Any]) -> None:
    phases = {item["phase"]: item for item in manifest["phase_timeline"]}
    hold = phases["assembled_3d_hold"]["frame_end"]
    flat_end = phases["unfold_3d_to_2d"]["frame_end"]
    inspect_end = phases["inspect_2d_layout"]["frame_end"]
    reverse_end = phases["reverse_assembly_2d_to_3d"]["frame_end"]
    for obj in objects:
        key = obj.data.shape_keys.key_blocks["flat_2d"]
        for frame, value in [(1, 0.0), (hold, 0.0), (flat_end, 1.0), (inspect_end, 1.0), (reverse_end, 0.0)]:
            key.value = value
            key.keyframe_insert("value", frame=frame)


def _animate_features(objects: list[bpy.types.Object], manifest: dict[str, Any]) -> None:
    phases = {item["phase"]: item for item in manifest["phase_timeline"]}
    hold = phases["assembled_3d_hold"]["frame_end"]
    flat_end = phases["unfold_3d_to_2d"]["frame_end"]
    inspect_end = phases["inspect_2d_layout"]["frame_end"]
    reverse_end = phases["reverse_assembly_2d_to_3d"]["frame_end"]
    for obj in objects:
        assembled = Vector(obj["assembled_location"])
        flat = Vector(obj["flat_location"])
        for frame, loc in [(1, assembled), (hold, assembled), (flat_end, flat), (inspect_end, flat), (reverse_end, assembled)]:
            obj.location = loc
            obj.keyframe_insert("location", frame=frame)


def _animate_label_visibility(labels: list[bpy.types.Object], manifest: dict[str, Any]) -> None:
    phases = {item["phase"]: item for item in manifest["phase_timeline"]}
    visible_start = phases["unfold_3d_to_2d"]["frame_start"]
    visible_end = phases["reverse_assembly_2d_to_3d"]["frame_end"]
    for obj in labels:
        for frame, hidden in [(1, True), (visible_start, False), (visible_end, False), (manifest["render_settings"]["frame_count"], True)]:
            obj.hide_render = hidden
            obj.hide_viewport = hidden
            obj.keyframe_insert("hide_render", frame=frame)
            obj.keyframe_insert("hide_viewport", frame=frame)


def _add_phase_title(manifest: dict[str, Any], materials: dict[str, bpy.types.Material]) -> None:
    title = _text("3D -> 2D FoldMap -> reverse 3D assembly", (0.0, -1.70, 1.12), 0.046, materials["title"])
    title.name = "assembly_evidence_title"


def _add_wireframe_overlay(objects: list[bpy.types.Object], material: bpy.types.Material) -> None:
    for obj in objects:
        wire = obj.modifiers.new("edge_wire", "WIREFRAME")
        wire.thickness = 0.002
        wire.use_even_offset = True
        wire.use_replace = False
        obj.data.materials.append(material)


def _make_leaf_mesh(name: str, center: tuple[float, float, float], *, width: float, height: float, material: bpy.types.Material) -> bpy.types.Object:
    cx, cy, cz = center
    verts = [
        (cx, cy, cz),
        (cx + width * 0.55, cy - 0.02, cz + height * 0.36),
        (cx + width, cy, cz),
        (cx + width * 0.55, cy + 0.02, cz - height * 0.36),
    ]
    mesh = bpy.data.meshes.new(f"{name}_mesh")
    mesh.from_pydata(verts, [], [(0, 1, 2, 3)])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(material)
    obj.location = (0, 0, 0)
    return obj


def _render_key_frames(manifest: dict[str, Any], effect_dir: Path) -> None:
    scene = bpy.context.scene
    original_format = scene.render.image_settings.file_format
    original_path = scene.render.filepath
    original_extension = scene.render.use_file_extension
    scene.render.image_settings.file_format = "PNG"
    scene.render.use_file_extension = False
    phase_frames = {
        "assembled_3d": manifest["phase_timeline"][0]["frame_end"],
        "unfolded_2d": manifest["phase_timeline"][2]["frame_start"],
        "reverse_assembly": manifest["phase_timeline"][3]["frame_start"],
        "final_assembled": manifest["phase_timeline"][-1]["frame_end"],
    }
    for key, rel in manifest["outputs"]["key_frames"].items():
        scene.frame_set(phase_frames[key])
        scene.render.filepath = (effect_dir / rel).as_posix()
        bpy.ops.render.render(write_still=True)
    scene.render.image_settings.file_format = original_format
    scene.render.filepath = original_path
    scene.render.use_file_extension = original_extension


def _configure_scene(settings: dict[str, Any], animation_dir: Path) -> None:
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = int(settings["frame_count"])
    scene.render.fps = int(settings["fps"])
    scene.render.resolution_x = int(settings["resolution"]["width"])
    scene.render.resolution_y = int(settings["resolution"]["height"])
    if not os.environ.get("DISPLAY"):
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = 8
        scene.cycles.use_denoising = False
    else:
        try:
            scene.render.engine = "BLENDER_EEVEE_NEXT"
        except TypeError:
            scene.render.engine = "BLENDER_EEVEE"
    scene.render.filepath = (animation_dir / "frame_").as_posix()
    scene.render.image_settings.file_format = "PNG"
    scene.render.use_file_extension = True
    scene.view_settings.view_transform = "Standard"
    try:
        scene.view_settings.look = "Medium High Contrast"
    except TypeError:
        scene.view_settings.look = "None"
    scene.world.color = (0.96, 0.98, 0.99)


def _add_camera_and_lights() -> None:
    bpy.ops.object.light_add(type="AREA", location=(0.0, -3.2, 3.2))
    light = bpy.context.object
    light.name = "softbox"
    light.data.energy = 520
    light.data.size = 4.0
    bpy.ops.object.camera_add(location=(0.0, -6.4, 1.42), rotation=(math.radians(76), 0, 0))
    camera = bpy.context.object
    camera.name = "assembly_evidence_camera"
    camera.data.lens = 23
    bpy.context.scene.camera = camera


def _materials() -> dict[str, bpy.types.Material]:
    return {
        "apple_red": _mat("apple_red", (0.86, 0.12, 0.24, 1.0)),
        "apple_dark": _mat("apple_dark", (0.24, 0.09, 0.08, 1.0)),
        "edge_line": _mat("edge_line", (0.04, 0.06, 0.07, 1.0)),
        "stem": _mat("stem", (0.15, 0.07, 0.035, 1.0)),
        "leaf": _mat("leaf", (0.12, 0.48, 0.21, 1.0)),
        "label": _mat("label", (0.82, 0.92, 0.96, 1.0)),
        "warn": _mat("warn", (0.95, 0.24, 0.18, 1.0)),
        "title": _mat("title", (0.90, 0.96, 0.98, 1.0)),
    }


def _mat(name: str, color: tuple[float, float, float, float]) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = color
    mat.use_nodes = True
    principled = mat.node_tree.nodes.get("Principled BSDF")
    if principled:
        principled.inputs["Base Color"].default_value = color
        principled.inputs["Roughness"].default_value = 0.72
    return mat


def _text(text: str, location: tuple[float, float, float], size: float, material: bpy.types.Material) -> bpy.types.Object:
    bpy.ops.object.text_add(location=location, rotation=(math.radians(90), 0, 0))
    obj = bpy.context.object
    obj.name = f"label_{text[:24]}"
    obj.data.body = text
    obj.data.align_x = "CENTER"
    obj.data.align_y = "CENTER"
    obj.data.size = size
    obj.data.materials.append(material)
    return obj


def _surface_point(body: dict[str, Any], u: float, v: float) -> tuple[float, float, float]:
    dims = body.get("dimensions_units")
    if not isinstance(dims, dict):
        unit = float(body.get("units_per_mm", 0.01) or 0.01)
        dimensions_mm = body["dimensions_mm"]
        dims = {
            key: float(dimensions_mm[key]) * unit
            for key in ("width", "depth", "height")
        }
    width = float(dims["width"])
    depth = float(dims["depth"])
    height = float(dims["height"])
    deform = body.get("deformations", {})
    v = _bounded(v, 0.0, 1.0)
    q = 2.0 * v - 1.0
    ring = math.sqrt(max(0.0, 1.0 - q * q))
    shoulder = float(deform.get("shoulder_flattening", 0.0))
    shoulder_field = math.exp(-((v - 0.66) / 0.18) ** 2)
    top_neck = 1.0 - 0.12 * math.exp(-((v - 0.92) / 0.09) ** 2)
    bottom_neck = 1.0 - 0.06 * math.exp(-((v - 0.08) / 0.08) ** 2)
    radius_scale = max(0.0, ring * (1.0 + shoulder * shoulder_field) * top_neck * bottom_neck)
    x = math.cos(u) * width * 0.5 * radius_scale
    y = math.sin(u) * depth * 0.5 * radius_scale
    z = height * v
    top_depth = float(deform.get("top_dimple_depth_ratio", 0.0)) * height
    top_width = max(float(deform.get("top_dimple_width_ratio", 0.20)), 0.02)
    z -= top_depth * math.exp(-((v - 0.965) / max(top_width * 0.35, 0.035)) ** 2)
    bottom_depth = float(deform.get("bottom_dimple_depth_ratio", 0.0)) * height
    bottom_width = max(float(deform.get("bottom_dimple_width_ratio", 0.16)), 0.02)
    z += bottom_depth * math.exp(-((v - 0.035) / max(bottom_width * 0.35, 0.035)) ** 2)
    asymmetry = float(deform.get("asymmetry_ratio", 0.0))
    asym_field = math.sin(math.pi * v) ** 2
    x += width * asymmetry * 0.35 * asym_field
    y -= depth * asymmetry * 0.22 * asym_field
    return float(x), float(y), float(z)


def _bounded(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, float(value)))


def _clear_scene() -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--effect-dir", required=True)
    parser.add_argument("--manifest", required=True)
    return parser.parse_args(_argv_after_double_dash())


def _argv_after_double_dash() -> list[str]:
    import sys

    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1 :]
    return []


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
