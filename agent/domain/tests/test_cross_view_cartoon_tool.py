from __future__ import annotations

from src.lowpoly_paper.api_client import _multipart_body_parts

import importlib.util
from pathlib import Path

def test_ordered_image_multipart_preserves_repeated_image_order() -> None:
    payload = _multipart_body_parts(
        "boundary",
        {"model": "configured image model"},
        [
            ("image[]", ("ordered-input-1.png", "image/png", b"first-image")),
            ("image[]", ("ordered-input-2.png", "image/png", b"second-image")),
        ],
    )
    assert payload.count(b'name="image[]"') == 2
    assert payload.index(b"first-image") < payload.index(b"second-image")


def test_cpu_crossview_rasterizer_produces_nonempty_calibrated_view() -> None:
    import pytest

    np = pytest.importorskip("numpy")
    trimesh = pytest.importorskip("trimesh")
    script = Path(__file__).resolve().parents[1] / "scripts" / "render_cross_view_five.py"
    spec = importlib.util.spec_from_file_location("crossview_renderer", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    mesh = trimesh.creation.box(extents=(2.0, 1.0, 0.5))
    colors = np.tile(np.asarray([[180.0, 150.0, 120.0]]), (len(mesh.faces), 1))
    image = module._render(mesh, colors, (0.0, 0.0, -1.0), 64)
    assert image.shape == (64, 64, 3)
    assert int(image.min()) < 200
    assert int(image.max()) >= 240
