#!/usr/bin/env python3
"""Render neutral-material input/output views; execute through Blender Python."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import bpy
from mathutils import Vector


VIEWS = {
    "front": (0.0, -1.0, 0.15), "front_right": (0.75, -0.75, 0.18),
    "right": (1.0, 0.0, 0.15), "back_right": (0.75, 0.75, 0.18),
    "back": (0.0, 1.0, 0.15), "back_left": (-0.75, 0.75, 0.18),
    "left": (-1.0, 0.0, 0.15), "front_left": (-0.75, -0.75, 0.18),
}


def parse_args() -> argparse.Namespace:
    arguments = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    return parser.parse_args(arguments)


def import_glb(path: Path, prefix: str) -> list:
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path.resolve()))
    objects = [obj for obj in bpy.data.objects if obj not in before and obj.type == "MESH"]
    if not objects:
        raise RuntimeError(f"no mesh objects imported from {path}")
    for index, obj in enumerate(objects):
        obj.name = f"{prefix}_{index:03d}"
    return objects


def make_material(name: str, color: tuple[float, float, float, float]):
    result = bpy.data.materials.new(name=name)
    result.diffuse_color = color
    result.use_nodes = True
    shader = result.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = color
    shader.inputs["Roughness"].default_value = 0.82
    return result


def assign_material(objects: list, value) -> None:
    for obj in objects:
        obj.data.materials.clear()
        obj.data.materials.append(value)


def world_bounds(objects: list) -> tuple[Vector, float]:
    points = [obj.matrix_world @ Vector(corner) for obj in objects for corner in obj.bound_box]
    minimum = Vector(tuple(min(point[axis] for point in points) for axis in range(3)))
    maximum = Vector(tuple(max(point[axis] for point in points) for axis in range(3)))
    return (minimum + maximum) * 0.5, max((maximum - minimum).length * 0.5, 1.0e-3)


def setup_scene():
    scene = bpy.context.scene
    # EEVEE requires an OpenGL display even in Blender 3.0 background mode.
    # Cycles CPU is slower but deterministic and works in the headless DGX provider.
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False
    scene.render.resolution_x = scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.world.color = (0.92, 0.92, 0.92)
    camera_data = bpy.data.cameras.new("ReviewCamera")
    camera = bpy.data.objects.new("ReviewCamera", camera_data)
    bpy.context.collection.objects.link(camera)
    camera_data.lens = 58
    scene.camera = camera
    for name, energy, location, size in (
        ("Key", 1200.0, (4.0, -5.0, 7.0), 5.0),
        ("Fill", 700.0, (-5.0, -2.0, 4.0), 4.0),
        ("Rim", 900.0, (1.0, 5.0, 6.0), 4.0),
    ):
        data = bpy.data.lights.new(name, "AREA")
        data.energy, data.shape, data.size = energy, "DISK", size
        light = bpy.data.objects.new(name, data)
        light.location = location
        bpy.context.collection.objects.link(light)
    return camera


def render_group(label: str, visible: list, hidden: list, center: Vector, radius: float, camera, destination: Path) -> list[str]:
    for obj in visible:
        obj.hide_render = False
    for obj in hidden:
        obj.hide_render = True
    paths = []
    target = center + Vector((0.0, 0.0, radius * 0.03))
    for view_name, direction_value in VIEWS.items():
        direction = Vector(direction_value).normalized()
        camera.location = center + direction * radius * 3.1
        camera.rotation_euler = (target - camera.location).to_track_quat("-Z", "Y").to_euler()
        path = destination / label / f"{view_name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        bpy.context.scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        paths.append(str(path.resolve()))
    return paths


def main() -> None:
    args = parse_args()
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    source = import_glb(args.source, "source")
    output = import_glb(args.output, "layer_a")
    assign_material(source, make_material("SourceNeutral", (0.72, 0.76, 0.82, 1.0)))
    assign_material(output, make_material("LayerANeutral", (0.92, 0.49, 0.16, 1.0)))
    center, radius = world_bounds(source + output)
    camera = setup_scene()
    input_frames = render_group("input", source, output, center, radius, camera, args.dest)
    output_frames = render_group("output", output, source, center, radius, camera, args.dest)
    report = {
        "schema_version": "1.0", "status": "rendered",
        "renderer": "Blender neutral-material geometry comparison",
        "blender_version": bpy.app.version_string, "input_glb": str(args.source.resolve()),
        "output_glb": str(args.output.resolve()), "camera_center": list(center),
        "camera_radius": radius, "view_names": list(VIEWS),
        "input_frames": input_frames, "output_frames": output_frames,
        "texture_acceptance_claimed": False,
    }
    (args.dest / "render_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
