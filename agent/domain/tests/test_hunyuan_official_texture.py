from types import SimpleNamespace

from PIL import Image

from lowpoly_paper.hunyuan_official_texture import (
    _export_base_color_texture,
    run_hunyuan_official_texture_reproduction,
)


def test_export_base_color_texture_materializes_embedded_atlas(tmp_path):
    atlas = Image.new("RGB", (8, 4), color=(12, 34, 56))
    material = SimpleNamespace(baseColorTexture=atlas, image=None)
    geometry = SimpleNamespace(visual=SimpleNamespace(material=material))
    textured_scene = SimpleNamespace(geometry={"mesh": geometry})
    output = tmp_path / "texture_atlas.png"

    result = _export_base_color_texture(
        textured_scene,
        output,
        exported_glb=tmp_path / "unused.glb",
    )

    assert result == output
    assert output.stat().st_size > 0
    with Image.open(output) as saved:
        assert saved.mode == "RGBA"
        assert saved.size == (8, 4)


def test_final_abstract_mesh_uses_distinct_textured_output_name(tmp_path):
    report = run_hunyuan_official_texture_reproduction(
        "object_test",
        manifest_path=tmp_path / "missing_manifest.json",
        input_glb=tmp_path / "abstract_mesh.glb",
        output_root=tmp_path / "output",
    )

    assert report["input_geometry_role"] == "final_papercraft_abstract_geometry"
    assert report["outputs"]["textured_glb"].endswith("textured_abstract_mesh.glb")
