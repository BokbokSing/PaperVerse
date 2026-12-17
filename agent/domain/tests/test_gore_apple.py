from __future__ import annotations

from src.lowpoly_paper.fold_validation import build_gore_edge_mate_map, build_gore_fold_map, validate_gore_reverse_assembly
from src.lowpoly_paper.gore_apple import build_gore_apple_body_model, make_deformed_gore_apple_mesh, panel_outline_points


def test_gore_apple_model_closes_and_unfolds() -> None:
    model = build_gore_apple_body_model({"width_mm": 84, "depth_mm": 70, "height_mm": 90, "gore_count": 8})
    profiles = model["gore_panel_spec"]["profiles"]
    assert len(profiles) == 8
    assert all(profile["left_edge_length_mm"] == profile["right_edge_length_mm"] for profile in profiles)
    outline = panel_outline_points(profiles[0], 20.0, 30.0)
    assert len(outline) == len(profiles[0]["rows"]) * 2
    fold_map = build_gore_fold_map(model)
    mate_map = build_gore_edge_mate_map(model, fold_map)
    assert validate_gore_reverse_assembly(model, fold_map, mate_map)["qa"]["ok"] is True


def test_gore_apple_mesh_is_watertight() -> None:
    mesh = make_deformed_gore_apple_mesh(build_gore_apple_body_model())
    report = mesh.validation_report()
    assert report["watertight"] is True
    assert report["degenerate_faces"] == 0
    assert report["max_extent"] > 0.5
