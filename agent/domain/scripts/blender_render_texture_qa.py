from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector


VIEW_AXES = {
    "front": Vector((0.0, -1.0, 0.0)),
    "left": Vector((1.0, 0.0, 0.0)),
    "back": Vector((0.0, 1.0, 0.0)),
    "right": Vector((-1.0, 0.0, 0.0)),
    "top": Vector((0.0, 0.0, 1.0)),
    "bottom": Vector((0.0, 0.0, -1.0)),
}


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-glb", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--camera-graph", type=Path)
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.import_scene.gltf(filepath=str(args.input_glb))
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError("input GLB contains no Blender mesh objects")
    neutral_shape_material = _configure_qa_materials(meshes)
    points = [obj.matrix_world @ Vector(corner) for obj in meshes for corner in obj.bound_box]
    center = sum(points, Vector()) / len(points)
    mins = Vector(tuple(min(point[index] for point in points) for index in range(3)))
    maxs = Vector(tuple(max(point[index] for point in points) for index in range(3)))
    dimensions = maxs - mins
    extent = max(dimensions)

    camera_data = bpy.data.cameras.new("TextureQACamera")
    camera = bpy.data.objects.new("TextureQACamera", camera_data)
    bpy.context.collection.objects.link(camera)
    camera.data.type = "ORTHO"
    bpy.context.scene.camera = camera
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = args.resolution
    scene.render.resolution_y = args.resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "Medium High Contrast"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = (
        0.18 if neutral_shape_material else 0.0
    )
    if neutral_shape_material:
        _add_shape_qa_lights(center, extent)

    view_configs = (
        _calibrated_view_configs(args.camera_graph)
        if args.camera_graph
        else {name: {"axis": axis} for name, axis in VIEW_AXES.items()}
    )
    outputs = {}
    for view_name, config in view_configs.items():
        axis = config["axis"]
        camera.location = center + axis * max(extent * 4.0, 1.0)
        if "right" in config and "up" in config:
            # Camera local +X/+Y/+Z map to calibrated image-right/image-up/object-to-camera.
            rotation = Matrix((config["right"], config["up"], axis)).transposed().to_4x4()
            rotation.translation = camera.location
            camera.matrix_world = rotation
        else:
            camera.rotation_euler = ((center - camera.location).to_track_quat("-Z", "Y")).to_euler()
            camera.rotation_euler.rotate_axis("Z", math.pi)
        camera.data.ortho_scale = extent * 1.12
        output_path = args.output_dir / f"{view_name}.png"
        scene.render.filepath = str(output_path)
        bpy.ops.render.render(write_still=True)
        outputs[view_name] = output_path.as_posix()
    print(json.dumps({"status": "succeeded", "outputs": outputs}))


def _calibrated_view_configs(path: Path) -> dict[str, dict[str, Vector]]:
    graph = json.loads(path.read_text(encoding="utf-8"))
    configs: dict[str, dict[str, Vector]] = {}
    for item in graph.get("views", []):
        view_name = str(item.get("view", ""))
        direction = item.get("camera_direction", [])
        right = item.get("right_axis", [])
        up = item.get("up_axis", [])
        if view_name not in VIEW_AXES or len(direction) != 3 or len(right) != 3 or len(up) != 3:
            continue
        axis = _source_to_blender_vector(direction)
        right_axis = _source_to_blender_vector(right)
        up_axis = _source_to_blender_vector(up)
        if min(axis.length, right_axis.length, up_axis.length) <= 1e-8:
            continue
        configs[view_name] = {
            "axis": axis.normalized(),
            "right": right_axis.normalized(),
            "up": up_axis.normalized(),
        }
    missing = set(VIEW_AXES) - set(configs)
    if missing:
        raise RuntimeError(f"camera graph missing calibrated views: {sorted(missing)}")
    return configs


def _source_to_blender_vector(values: list[float]) -> Vector:
    # Trimesh/glTF export maps source (x, y, z) to Blender (x, -z, y).
    source_x, source_y, source_z = (float(value) for value in values)
    return Vector((source_x, -source_z, source_y))


def _configure_qa_materials(meshes: list[bpy.types.Object]) -> bool:
    neutral_shape_material = False
    for obj in meshes:
        added_neutral_material = False
        if not obj.data.materials:
            material = bpy.data.materials.new(name=f"{obj.name}_NeutralQA")
            material.diffuse_color = (0.62, 0.68, 0.72, 1.0)
            obj.data.materials.append(material)
            neutral_shape_material = True
            added_neutral_material = True
        for material in obj.data.materials:
            if not material:
                continue
            material.use_nodes = True
            nodes = material.node_tree.nodes
            links = material.node_tree.links
            output = next((node for node in nodes if node.type == "OUTPUT_MATERIAL"), None)
            image_node = next((node for node in nodes if node.type == "TEX_IMAGE" and node.image), None)
            principled = next((node for node in nodes if node.type == "BSDF_PRINCIPLED"), None)
            if output is None:
                continue
            for link in list(output.inputs["Surface"].links):
                links.remove(link)
            if image_node is None:
                neutral_shape_material = True
                if principled is None:
                    principled = nodes.new("ShaderNodeBsdfPrincipled")
                    principled.inputs["Base Color"].default_value = (0.46, 0.57, 0.64, 1.0)
                elif added_neutral_material:
                    principled.inputs["Base Color"].default_value = material.diffuse_color
                principled.inputs["Roughness"].default_value = 0.72
                links.new(principled.outputs["BSDF"], output.inputs["Surface"])
                continue
            emission = nodes.new("ShaderNodeEmission")
            emission.inputs["Strength"].default_value = 1.0
            links.new(image_node.outputs["Color"], emission.inputs["Color"])
            links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return neutral_shape_material


def _add_shape_qa_lights(center: Vector, extent: float) -> None:
    for name, direction, energy, size in (
        ("ShapeQAKey", Vector((-2.0, -3.0, 4.0)), 850.0, 4.0),
        ("ShapeQAFill", Vector((3.0, -1.0, 2.0)), 420.0, 5.0),
        ("ShapeQARim", Vector((0.0, 4.0, 3.0)), 500.0, 3.0),
    ):
        light_data = bpy.data.lights.new(name=name, type="AREA")
        light_data.energy = energy
        light_data.size = max(extent * size, 1.0)
        light = bpy.data.objects.new(name=name, object_data=light_data)
        bpy.context.collection.objects.link(light)
        light.location = center + direction.normalized() * max(extent * 3.0, 1.0)
        light.rotation_euler = ((center - light.location).to_track_quat("-Z", "Y")).to_euler()


if __name__ == "__main__":
    main()
