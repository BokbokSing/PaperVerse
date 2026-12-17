from __future__ import annotations

from pathlib import Path
import json


ROOT = Path(__file__).resolve().parents[2]
DOCKER = ROOT / "agent" / "runtime" / "dgx" / "docker"


def _read(name: str) -> str:
    return (DOCKER / name).read_text(encoding="utf-8")


def test_hunyuan_image_retains_all_official_readme_install_steps() -> None:
    dockerfile = _read("Dockerfile.hunyuan")
    assert "COPY vendor/Hunyuan3D-2 /opt/Hunyuan3D-2" in dockerfile
    assert "f8db63096c8282cb27354314d896feba5ba6ff8a" in dockerfile
    assert "-r /opt/Hunyuan3D-2/requirements.txt" in dockerfile
    assert "-e /opt/Hunyuan3D-2" in dockerfile
    assert "hy3dgen/texgen/custom_rasterizer" in dockerfile
    assert "hy3dgen/texgen/differentiable_renderer" in dockerfile
    assert "trust_remote_code=True" in dockerfile
    assert "numpy==2.2.6 rembg==2.0.69" in dockerfile
    assert "pip check" in dockerfile
    assert dockerfile.count("python3 setup.py install") == 2


def test_p3sam_image_installs_official_sonata_and_chamfer3d() -> None:
    dockerfile = _read("Dockerfile.p3sam")
    assert "COPY vendor/sonata /opt/sonata" in dockerfile
    assert "COPY vendor/Hunyuan3D-Part /opt/Hunyuan3D-Part" in dockerfile
    assert "/P3-SAM/utils/chamfer3D" in dockerfile
    for package in ("viser", "fpsample", "trimesh", "numba", "gradio"):
        assert package in dockerfile
    assert "enable_flash.*False" in dockerfile
    assert "import sonata, model, chamfer_3D" in dockerfile


def test_sam2_uses_readme_supported_editable_install() -> None:
    dockerfile = _read("Dockerfile.runtime")
    assert "COPY vendor/sam2 /opt/sam2" in dockerfile
    assert "2b90b9f5ceec907a1c18123530e92e794ad901a4" in dockerfile
    assert "SAM2_BUILD_CUDA=0" in dockerfile
    assert "--no-build-isolation" in dockerfile
    assert "-e '/opt/sam2[notebooks]'" in dockerfile
    assert "COPY vendor/eva-decord /opt/eva-decord" in dockerfile
    assert "cmake .. -DUSE_CUDA=0" in dockerfile
    assert "EVA Decord ARM64 source install: PASS" in dockerfile
    assert "from sam2.sam2_image_predictor import SAM2ImagePredictor" in dockerfile


def test_asset_stage_pins_all_official_source_repositories() -> None:
    script = _read("prepare_vendor_sources.sh")
    for repository in (
        "Tencent-Hunyuan/Hunyuan3D-2.git",
        "Tencent-Hunyuan/Hunyuan3D-Part.git",
        "facebookresearch/sam2.git",
        "facebookresearch/sonata.git",
        "georgia-tech-db/eva-decord.git",
    ):
        assert repository in script


def test_product_bff_has_a_supported_node24_python_image() -> None:
    dockerfile = _read("Dockerfile.bff")
    assert "FROM node:24" in dockerfile
    assert "python3" in dockerfile


def test_companion_models_share_their_official_pipeline_provider() -> None:
    binding_root = ROOT / "agent" / "runtime" / "dgx" / "provider_bindings"
    sam2 = json.loads((binding_root / "sam2.cuda.v1.json").read_text(encoding="utf-8"))
    p3sam = json.loads((binding_root / "p3sam.cuda.v1.json").read_text(encoding="utf-8"))
    paint = json.loads((binding_root / "hunyuan_paint.cuda.v1.json").read_text(encoding="utf-8"))
    assert sam2["provider_id"] == "sam2"
    p3_paths = set(p3sam["tools"][0]["required_paths"])
    paint_paths = set(paint["tools"][0]["required_paths"])
    assert "vendor/hunyuan3d_models/sonata/sonata.pth" in p3_paths
    assert "vendor/hunyuan3d_models/Hunyuan3D-2/hunyuan3d-delight-v2-0" in paint_paths
