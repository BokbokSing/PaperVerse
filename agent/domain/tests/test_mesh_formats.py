import trimesh

from lowpoly_paper.mesh import read_mesh


def test_read_mesh_accepts_glb(tmp_path):
    path = tmp_path / "mesh.glb"
    trimesh.creation.box(extents=(1.0, 2.0, 3.0)).export(path)

    mesh = read_mesh(path)

    assert len(mesh.vertices) == 8
    assert len(mesh.faces) == 12
    assert mesh.validation_report()["watertight"] is True
