from __future__ import annotations

from typing import Any


def compile_viewer_manifest(
    project: dict[str, Any],
    run: dict[str, Any],
    events: list[dict[str, Any]],
    *,
    text_preview_max_bytes: int = 16 * 1024,
) -> dict[str, Any]:
    assets: list[dict[str, Any]] = []
    review_tasks = list(run.get("review_tasks") or [])
    active_review = next((item for item in reversed(review_tasks) if item.get("status") == "open"), None)
    review_asset_ids = set(active_review.get("evidence_artifact_ids") or []) if active_review else set()
    for source in project.get("sources", []):
        assets.append(
            {
                "asset_id": source["artifact_id"],
                "kind": source.get("kind", "file"),
                "label": source.get("filename", "source"),
                "media_type": source.get("media_type", "application/octet-stream"),
                "viewer": _viewer_for(source.get("media_type", ""), source.get("filename", "")),
                "view_url": source.get("view_url"),
                "download_url": source.get("download_url"),
                "stage": "provide_object",
                "size_bytes": int(source.get("size_bytes") or 0),
                "artifact_role": "source",
            }
        )
    for artifact in run.get("artifacts", []):
        if artifact.get("superseded_by_job_id"):
            continue
        media_type = artifact.get("media_type", "application/octet-stream")
        label = artifact.get("label") or artifact.get("name") or artifact.get("artifact_id")
        viewer = _viewer_for(media_type, str(label or artifact.get("uri", "")))
        size_bytes = int(artifact.get("size_bytes") or 0)
        assets.append(
            {
                "asset_id": artifact.get("artifact_id"),
                "kind": artifact.get("kind", "artifact"),
                "label": label,
                "media_type": media_type,
                "viewer": viewer,
                "view_url": f"/api/v2/gateway-artifacts/{artifact.get('artifact_id')}/view",
                "download_url": f"/api/v2/gateway-artifacts/{artifact.get('artifact_id')}/download",
                "stage": artifact.get("stage") or run.get("current_stage"),
                "review_relevant": artifact.get("artifact_id") in review_asset_ids,
                "size_bytes": size_bytes,
                "preview_mode": "truncated" if viewer == "text" and size_bytes > text_preview_max_bytes else "inline",
                "artifact_role": artifact_role_for(artifact),
            }
        )
    preferred_assets = _preferred_assets(assets)
    return {
        "schema_version": "1.0",
        "project_id": project["project_id"],
        "run_id": run["run_id"],
        "current_stage": run.get("current_stage"),
        "assets": assets,
        "visual_evidence": [event.get("payload", {}).get("visual_evidence") for event in events if event.get("payload", {}).get("visual_evidence")],
        "selection_maps": [],
        "default_view": next(iter(preferred_assets.values()), assets[0]["asset_id"] if assets else None),
        "preferred_assets": preferred_assets,
        "quality_gates": list(run.get("quality_gates") or []),
        "texture_artifact_contract": dict(run.get("texture_artifact_contract") or {}),
        "agentic_loop": dict(run.get("agentic_loop") or {}),
        "human_review": {
            "active": active_review,
            "history": review_tasks,
            "automatic_repair_enabled": bool(
                (run.get("execution_policy") or {}).get("automatic_repair_enabled", False)
            ),
        },
    }


def artifact_role_for(artifact: dict[str, Any]) -> str:
    producer = str((artifact.get("producer") or {}).get("tool") or "")
    media_type = str(artifact.get("media_type") or "")
    name = str(artifact.get("label") or artifact.get("name") or artifact.get("uri") or "").lower()
    if media_type in {"model/gltf-binary", "model/gltf+json"} or name.endswith((".glb", ".gltf")):
        if producer == "shape.hunyuan3d_2mv":
            return "base_geometry"
        if producer == "texture.hunyuan3d_paint" or "textured" in name:
            return "textured_geometry"
        if producer in {"segment.p3sam", "segment.partfield"}:
            return "segmented_geometry"
        if producer in {"abstract.build", "abstract.partfield_mc"} or "abstract_mesh" in name:
            return "abstract_geometry"
        return "geometry"
    if producer == "texture.hunyuan3d_paint" and media_type.startswith("image/"):
        if "texture_atlas" in name or "mat_whole_object" in name or "albedo" in name:
            return "texture_map"
        return "texture_evidence"
    if media_type.startswith("image/"):
        if any(token in name for token in (
            "final_preview",
            "unified_overview_contact_sheet",
            "simulation_comparison_contact_sheet",
            "simulated_reassembly_contact_sheet",
            "canonical_model_front",
        )):
            return "final_preview"
        if any(token in name for token in ("print_sheet", "numbered_parts", "layout_page")):
            return "printable_preview"
        return "image_evidence"
    if producer == "papercraft.house_compile" and media_type == "application/pdf":
        return "printable" if "printable" in name else "assembly_manual"
    if producer == "papercraft.house_compile" and media_type.startswith("video/"):
        return "assembly_video"
    if producer == "papercraft.house_compile" and name.endswith("house_bundle.zip"):
        return "product_bundle"
    if producer in {"architecture.house_analyze", "quality.house_review"}:
        return "report"
    if media_type.startswith("text/") or media_type == "application/json":
        return "report"
    return "artifact"


def _preferred_assets(assets: list[dict[str, Any]]) -> dict[str, str]:
    def best(
        viewer: str | tuple[str, ...],
        role_scores: dict[str, int],
        name_scores: tuple[tuple[str, int], ...],
        *,
        allow: Any = None,
    ) -> str | None:
        viewers = (viewer,) if isinstance(viewer, str) else viewer
        candidates = [
            item for item in assets
            if item.get("viewer") in viewers and (allow is None or allow(item))
        ]
        if not candidates:
            return None

        def score(item: dict[str, Any]) -> int:
            role = str(item.get("artifact_role") or "")
            label = str(item.get("label") or "").lower()
            value = role_scores.get(role, 0)
            value += max((points for token, points in name_scores if token in label), default=0)
            if role == "source":
                value -= 1000
            return value

        return str(max(candidates, key=score).get("asset_id"))

    selections = {
        "cover": best(
            ("image", "document"),
            {"printable_preview": 2000, "final_preview": 600, "texture_map": 100, "image_evidence": 50},
            (
                ("work/bundle/house/refined/print_sheet", 1400),
                ("work/upstream/house/refined/print_sheet", 1300),
                ("print_sheet", 1000),
                ("layout_page", 950),
                ("/layout.svg", 900),
                ("numbered_parts", 850),
                ("unified_overview_contact_sheet", 500),
                ("simulation_comparison_contact_sheet", 450),
                ("simulated_reassembly_contact_sheet", 425),
                ("canonical_model_front_audit_clean", 400),
                ("canonical_model_front", 375),
                ("view_pose_contact_sheet", 150),
                ("texture_atlas", 100),
                ("mask", -500),
            ),
            allow=lambda item: item.get("viewer") == "image"
            or str(item.get("label") or "").lower().endswith(".svg"),
        ),
        "model": best(
            "model3d",
            {"abstract_geometry": 1600, "textured_geometry": 1000, "geometry": 700, "base_geometry": 600, "segmented_geometry": 300},
            (
                ("textured_abstract_mesh", 1400),
                ("abstract_mesh", 500),
                ("house_proxy", 400),
                ("textured", 300),
            ),
        ),
        "printable": best(
            "document",
            {"printable": 1000, "assembly_manual": 500},
            (("printable_net", 500), ("layout.pdf", 400), ("layout.svg", 350), ("assembly_instructions", 100)),
        ),
        "bundle": next(
            (str(item.get("asset_id")) for item in assets if item.get("artifact_role") == "product_bundle"),
            None,
        ),
    }
    return {key: value for key, value in selections.items() if value}


def _viewer_for(media_type: str, name: str) -> str:
    lowered = name.lower()
    if media_type in {"image/vnd.dxf", "application/dxf"} or lowered.endswith(".dxf"):
        return "download"
    if media_type == "text/html" or lowered.endswith((".html", ".htm")):
        return "download"
    if media_type in {"image/svg+xml", "application/pdf"} or lowered.endswith((".svg", ".pdf")):
        return "document"
    if media_type.startswith("image/"):
        return "image"
    if media_type.startswith("video/"):
        return "video"
    if media_type in {"model/gltf-binary", "model/gltf+json"} or lowered.endswith((".glb", ".gltf")):
        return "model3d"
    if media_type.startswith("text/") or media_type == "application/json" or lowered.endswith((".json", ".txt", ".md")):
        return "text"
    return "download"
