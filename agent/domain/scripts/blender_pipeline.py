from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--input")
    parser.add_argument("--output")
    parser.add_argument("--report")
    parser.add_argument("--target-faces", type=int, default=500)
    return parser.parse_args(argv)


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()


def import_model(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".obj":
        bpy.ops.wm.obj_import(filepath=str(path))
    elif suffix in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif suffix == ".stl":
        bpy.ops.wm.stl_import(filepath=str(path))
    else:
        raise ValueError(f"Unsupported model format: {suffix}")
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise ValueError("No mesh object imported")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    return bpy.context.object


def process(obj, target_faces: int):
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles()
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.mesh.quads_convert_to_tris(quad_method="BEAUTY", ngon_method="BEAUTY")
    bpy.ops.object.mode_set(mode="OBJECT")

    face_count = len(obj.data.polygons)
    if face_count > target_faces:
        modifier = obj.modifiers.new("lowpoly_decimate", "DECIMATE")
        modifier.ratio = max(0.01, target_faces / face_count)
        modifier.use_collapse_triangulate = True
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=modifier.name)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.quads_convert_to_tris(quad_method="BEAUTY", ngon_method="BEAUTY")
        bpy.ops.mesh.normals_make_consistent(inside=False)
        bpy.ops.object.mode_set(mode="OBJECT")
    return obj


def export_obj(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.obj_export(filepath=str(path), export_selected_objects=True, export_materials=False)


def mesh_report(obj):
    mesh = obj.data
    return {
        "object": obj.name,
        "vertices": len(mesh.vertices),
        "faces": len(mesh.polygons),
        "triangulated": all(len(poly.vertices) == 3 for poly in mesh.polygons),
    }


def run_self_test():
    clear_scene()
    bpy.ops.mesh.primitive_cube_add(size=2)
    obj = bpy.context.object
    process(obj, 12)
    report = mesh_report(obj)
    if not report["triangulated"]:
        raise RuntimeError("self-test did not triangulate cube")
    print(json.dumps(report))


def main():
    args = parse_args()
    if args.self_test:
        run_self_test()
        return
    if not args.input or not args.output or not args.report:
        raise ValueError("--input, --output and --report are required")
    clear_scene()
    obj = import_model(Path(args.input))
    obj = process(obj, args.target_faces)
    export_obj(obj, Path(args.output))
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(mesh_report(obj), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

