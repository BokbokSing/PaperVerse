from __future__ import annotations

from lowpoly_agent.viewer_manifest import compile_viewer_manifest


def test_manifest_keeps_view_and_download_separate() -> None:
    project = {
        "project_id": "project_test1234",
        "sources": [{
            "artifact_id": "source_test1234",
            "filename": "front.png",
            "media_type": "image/png",
            "view_url": "/view",
            "download_url": "/download",
        }],
    }
    run = {
        "run_id": "run_test1234",
        "current_stage": "provide_object",
        "artifacts": [{
            "artifact_id": "report_test1234",
            "name": "subject_mask_report.json",
            "media_type": "application/json",
            "stage": "provide_object",
        }],
        "quality_gates": [{"gate_id": "subject", "status": "failed", "stage": "provide_object"}],
        "review_tasks": [{
            "review_id": "review_test1234",
            "status": "open",
            "stage": "provide_object",
            "evidence_artifact_ids": ["report_test1234"],
        }],
        "execution_policy": {"automatic_repair_enabled": False},
    }
    manifest = compile_viewer_manifest(project, run, [])
    assert manifest["assets"][0]["viewer"] == "image"
    assert manifest["assets"][0]["view_url"] != manifest["assets"][0]["download_url"]
    report = next(item for item in manifest["assets"] if item["asset_id"] == "report_test1234")
    assert report["review_relevant"] is True
    assert manifest["human_review"]["active"]["review_id"] == "review_test1234"
    assert manifest["human_review"]["automatic_repair_enabled"] is False


def test_manifest_uses_inline_viewers_for_glb_and_svg_but_not_dxf() -> None:
    project = {"project_id": "project_test1234", "sources": []}
    run = {
        "run_id": "run_test1234",
        "current_stage": "design_papercraft",
        "artifacts": [
            {
                "artifact_id": "mesh_test1234",
                "name": "abstract_mesh.glb",
                "media_type": "model/gltf-binary",
                "uri": "https://gateway.invalid/artifacts/model/abstract_mesh.glb",
                "stage": "design_papercraft",
            },
            {
                "artifact_id": "layout_test1234",
                "name": "layout.svg",
                "media_type": "image/svg+xml",
                "uri": "https://gateway.invalid/artifacts/paper/layout.svg",
                "stage": "design_papercraft",
            },
            {
                "artifact_id": "obj_test1234",
                "name": "abstract_mesh.obj",
                "media_type": "model/obj",
                "uri": "https://gateway.invalid/artifacts/model/abstract_mesh.obj",
                "stage": "design_papercraft",
            },
            {
                "artifact_id": "dxf_test1234",
                "name": "layout.dxf",
                "media_type": "image/vnd.dxf",
                "uri": "https://gateway.invalid/artifacts/paper/layout.dxf",
                "stage": "design_papercraft",
            },
            {
                "artifact_id": "manual_test1234",
                "name": "assembly_guide.html",
                "media_type": "text/html",
                "uri": "https://gateway.invalid/artifacts/reports/assembly_guide.html",
                "stage": "print_assemble",
            },
        ],
    }

    manifest = compile_viewer_manifest(project, run, [])
    viewers = {asset["asset_id"]: asset["viewer"] for asset in manifest["assets"]}
    assert viewers == {
        "mesh_test1234": "model3d",
        "layout_test1234": "document",
        "obj_test1234": "download",
        "dxf_test1234": "download",
        "manual_test1234": "download",
    }


def test_manifest_uses_artifact_label_when_uri_does_not_expose_the_extension() -> None:
    project = {"project_id": "project_test1234", "sources": []}
    run = {
        "run_id": "run_test1234",
        "current_stage": "package",
        "artifacts": [
            {
                "artifact_id": "house_model1234",
                "label": "model/house_proxy.glb",
                "media_type": "application/octet-stream",
                "uri": "artifact://opaque-id",
                "producer": {"tool": "papercraft.house_compile"},
            },
            {
                "artifact_id": "house_cover1234",
                "label": "work/bundle/house/v13_unified_overview_contact_sheet.png",
                "media_type": "image/png",
                "uri": "artifact://opaque-cover",
                "producer": {"tool": "product.package"},
            },
            {
                "artifact_id": "house_print_preview1234",
                "label": "work/bundle/house/refined/print_sheet_01.png",
                "media_type": "image/png",
                "uri": "artifact://opaque-print-preview",
                "producer": {"tool": "product.package"},
            },
            {
                "artifact_id": "house_print1234",
                "label": "product/printable_net.pdf",
                "media_type": "application/pdf",
                "uri": "artifact://opaque-printable",
                "producer": {"tool": "papercraft.house_compile"},
            },
        ],
    }

    manifest = compile_viewer_manifest(project, run, [])

    assert manifest["preferred_assets"] == {
        "cover": "house_print_preview1234",
        "model": "house_model1234",
        "printable": "house_print1234",
    }
    assert manifest["default_view"] == "house_print_preview1234"
    assert next(item for item in manifest["assets"] if item["asset_id"] == "house_model1234")["viewer"] == "model3d"


def test_manifest_prefers_manufacturable_abstract_mesh_over_shape_texture() -> None:
    project = {"project_id": "project_test1234", "sources": []}
    run = {
        "run_id": "run_test1234",
        "current_stage": "print_assemble",
        "artifacts": [
            {
                "artifact_id": "shape_textured1234",
                "name": "model/hunyuan_official_paint_textured.glb",
                "media_type": "model/gltf-binary",
                "producer": {"tool": "texture.hunyuan3d_paint"},
            },
            {
                "artifact_id": "papercraft_abstract1234",
                "name": "model/abstract_mesh.glb",
                "media_type": "model/gltf-binary",
                "producer": {"tool": "abstract.build"},
            },
        ],
    }

    manifest = compile_viewer_manifest(project, run, [])

    assert manifest["preferred_assets"]["model"] == "papercraft_abstract1234"


def test_manifest_prefers_textured_final_abstract_mesh() -> None:
    project = {"project_id": "project_test1234", "sources": []}
    run = {
        "run_id": "run_test1234",
        "current_stage": "print_assemble",
        "artifacts": [
            {
                "artifact_id": "shape_textured1234",
                "name": "model/hunyuan_official_paint_textured.glb",
                "media_type": "model/gltf-binary",
                "producer": {"tool": "texture.hunyuan3d_paint"},
            },
            {
                "artifact_id": "papercraft_abstract1234",
                "name": "model/abstract_mesh.glb",
                "media_type": "model/gltf-binary",
                "producer": {"tool": "abstract.build"},
            },
            {
                "artifact_id": "papercraft_textured1234",
                "name": "model/textured_abstract_mesh.glb",
                "media_type": "model/gltf-binary",
                "producer": {"tool": "texture.hunyuan3d_paint"},
            },
        ],
    }

    manifest = compile_viewer_manifest(project, run, [])

    assert manifest["preferred_assets"]["model"] == "papercraft_textured1234"


def test_manifest_hides_superseded_artifacts_but_keeps_latest_tool_output() -> None:
    project = {"project_id": "project_test1234", "sources": []}
    run = {
        "run_id": "run_test1234",
        "current_stage": "inspect_3d",
        "artifacts": [
            {
                "artifact_id": "texture_old1234",
                "name": "old_texture.glb",
                "media_type": "model/gltf-binary",
                "producer": {"tool": "texture.hunyuan3d_paint", "job_id": "job_old1234"},
                "superseded_by_job_id": "job_new1234",
            },
            {
                "artifact_id": "texture_new1234",
                "name": "latest_texture.glb",
                "media_type": "model/gltf-binary",
                "producer": {"tool": "texture.hunyuan3d_paint", "job_id": "job_new1234"},
            },
        ],
    }

    manifest = compile_viewer_manifest(project, run, [])
    assert [asset["asset_id"] for asset in manifest["assets"]] == ["texture_new1234"]


def test_manifest_exposes_texture_triplet_as_separate_roles() -> None:
    project = {"project_id": "project_test1234", "sources": []}
    run = {
        "run_id": "run_test1234",
        "current_stage": "inspect_3d",
        "artifacts": [
            {
                "artifact_id": "shape_base1234",
                "name": "shape.glb",
                "media_type": "model/gltf-binary",
                "producer": {"tool": "shape.hunyuan3d_2mv", "job_id": "job_shape1234"},
            },
            {
                "artifact_id": "texture_map1234",
                "name": "paint_texture_atlas.png",
                "media_type": "image/png",
                "producer": {"tool": "texture.hunyuan3d_paint", "job_id": "job_paint1234"},
            },
            {
                "artifact_id": "texture_glb1234",
                "name": "paint_textured.glb",
                "media_type": "model/gltf-binary",
                "producer": {"tool": "texture.hunyuan3d_paint", "job_id": "job_paint1234"},
            },
        ],
    }

    manifest = compile_viewer_manifest(project, run, [])
    roles = {asset["asset_id"]: asset["artifact_role"] for asset in manifest["assets"]}
    assert roles == {
        "shape_base1234": "base_geometry",
        "texture_map1234": "texture_map",
        "texture_glb1234": "textured_geometry",
    }


def test_manifest_marks_large_text_for_truncated_preview() -> None:
    project = {"project_id": "project_test1234", "sources": []}
    run = {
        "run_id": "run_test1234",
        "current_stage": "print_assemble",
        "artifacts": [{
            "artifact_id": "report_large1234",
            "name": "quality_report.json",
            "media_type": "application/json",
            "size_bytes": 32_000,
        }],
    }

    manifest = compile_viewer_manifest(project, run, [], text_preview_max_bytes=16_384)
    assert manifest["assets"][0]["preview_mode"] == "truncated"
