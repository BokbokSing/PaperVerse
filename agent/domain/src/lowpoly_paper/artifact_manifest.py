from __future__ import annotations

import mimetypes
import json
from pathlib import Path
from typing import Any

from .artifacts import ArtifactStore
from .stages import STAGE_DEFINITIONS, stage_for_path, stage_title


def build_artifact_manifest(store: ArtifactStore, job_id: str) -> dict[str, Any]:
    artifacts = []
    context = _artifact_context(store, job_id)
    for item in store.list_files(job_id):
        path = item["path"]
        kind = artifact_kind(path)
        quality = artifact_quality_metadata(path, context)
        artifacts.append({
            "id": artifact_id(path),
            "stage": stage_for_path(path),
            "stage_title": stage_title(stage_for_path(path)),
            "path": path,
            "bytes": item["bytes"],
            "kind": kind,
            "viewer": artifact_viewer(path, kind),
            "viewable": artifact_viewer(path, kind) != "download_only",
            "downloadable": True,
            "caption": artifact_caption(path, context),
            "qa_path": quality.get("qa_path") or qa_path_for(path),
            "product_candidate": quality["product_candidate"],
            "evidence_role": quality["evidence_role"],
            "qa_status": quality["qa_status"],
            "qa_message": quality["qa_message"],
        })
    return {
        "job_id": job_id,
        "stages": [
            {
                "id": stage.id,
                "title": stage.title,
                "purpose": stage.purpose,
                "artifact_count": sum(1 for item in artifacts if item["stage"] == stage.id),
            }
            for stage in STAGE_DEFINITIONS
        ],
        "artifacts": artifacts,
    }


def write_artifact_manifest(store: ArtifactStore, job_id: str) -> dict[str, Any]:
    manifest = build_artifact_manifest(store, job_id)
    store.write_json(job_id, "reports/artifact_manifest.json", manifest)
    return manifest


def artifact_id(path: str) -> str:
    return Path(path).as_posix().replace("/", "__").replace(".", "_")


def artifact_kind(path: str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in {".obj", ".glb", ".gltf", ".stl"}:
        return "model/3d"
    if suffix in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
        return "image"
    if suffix == ".json":
        return "application/json"
    if suffix in {".md", ".txt"}:
        return "text/markdown" if suffix == ".md" else "text/plain"
    if suffix == ".svg":
        return "image/svg+xml"
    if suffix == ".pdf":
        return "application/pdf"
    if suffix == ".html":
        return "text/html"
    return mimetypes.guess_type(path)[0] or "application/octet-stream"


def artifact_viewer(path: str, kind: str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix == ".obj":
        return "model3d_obj"
    if suffix in {".glb", ".gltf", ".stl"}:
        return "model3d_download_or_converted"
    if kind == "image":
        return "image"
    if kind in {"application/json", "text/plain", "text/markdown"}:
        return "text"
    if suffix in {".svg", ".pdf", ".html"}:
        return "frame"
    if suffix == ".dxf":
        return "download_only"
    return "text"


def artifact_caption(path: str, context: dict[str, Any] | None = None) -> str:
    context = context or {}
    if path.startswith("image_to_3d/") and path.endswith("/mesh.glb"):
        if _flatness_is_evidence_only(context):
            return "SF3D GLB（扁平失败候选，仅作为调试证据）"
        return "SF3D GLB 候选 textured mesh"
    if path == "model/processed.obj" and _flatness_is_evidence_only(context):
        return "Blender OBJ（SF3D 已降级为 texture/pose/color 证据）"
    if path.startswith("model/processed_attempt_") and _flatness_is_evidence_only(context):
        return f"{Path(path).stem} OBJ（扁平重试失败候选）"
    if path == "model/abstract_mesh.obj":
        abstract = context.get("abstract_mesh") or {}
        if abstract.get("does_not_claim_true_mesh_abstraction"):
            return "Pattern volume-prior AbstractMesh（产品候选，不声明真实 mesh 抽象）"
    captions = {
        "reports/source_subject_mask.png": "单主体分割 mask",
        "reports/source_subject_cutout.png": "主主体 cutout",
        "reports/source_foreground_mask.png": "rembg 全前景 mask",
        "reports/source_foreground_cutout.png": "rembg 全前景 cutout",
        "input/abstraction_agent_context.json": "AI 抽象 agent 输入上下文",
        "input/abstraction_rule.json": "AI 抽象规则决策",
        "reports/abstraction_agent_report.json": "AI 抽象 agent 决策报告",
        "reports/text_prompt_agent_report.json": "AI 文本 prompt agent 报告",
        "reports/subject_component_report.json": "主体组件选择报告",
        "reports/subject_selection_agent_report.json": "AI 主体判别与完整度报告",
        "reports/subject_selection_applied_report.json": "AI 主体选择应用报告",
        "reports/subject_mask_adapter_request.json": "SAM2 主体 mask 请求",
        "reports/subject_mask_adapter_report.json": "SAM2 主体 mask 诊断报告",
        "reports/subject_mask_adapter_output.json": "SAM2 主体 mask 候选输出",
        "reports/subject_mask_adapter_selected_candidate.json": "SAM2 选中主体 mask 候选",
        "reports/subject_mask_adapter_applied_report.json": "SAM2 主体 mask 应用报告",
        "reports/controlled_reference_image.png": "保形受控参考图",
        "reports/controlled_reference_strategy.json": "受控参考图策略",
        "reports/controlled_reference_source_profile.json": "原图主体保形特征",
        "reports/controlled_reference_readiness_report.json": "SF3D 前参考图质量重试报告",
        "reports/controlled_reference_variant_report.json": "受控参考图候选搜索报告",
        "model/processed.obj": "Blender 清理后的 OBJ",
        "model/abstract_mesh.obj": "纸模友好 AbstractMesh OBJ",
        "model/abstract_mesh_optimized_candidate.obj": "开发期优化候选 AbstractMesh",
        "reports/whole_mesh_segments.json": "3D segment 候选区域",
        "reports/multiview_face_id.json": "多视角 face-id 投影报告",
        "reports/mesh_flatness_report.json": "image-to-3D 扁平度门禁报告",
        "reports/image_to_3d_retry_report.json": "image-to-3D 扁平重试报告",
        "reports/volume_prior_reconstruction_report.json": "pattern 体积先验重构报告",
        "reports/multiview_render_report.json": "Blender 多视角渲染诊断",
        "reports/part_mask_adapter_request.json": "部件 SAM2 adapter 请求",
        "reports/part_mask_adapter_report.json": "部件 SAM2 adapter 诊断",
        "reports/part_mask_adapter_output.json": "部件 SAM2 adapter 输出",
        "reports/part_segments.json": "语义部件 face-set 分割",
        "reports/part_segments_quality.json": "语义部件 face-set 质量",
        "reports/part_evidence_graph.json": "部件-primitive-装配证据图",
        "reports/semantic_parts.json": "语义部件列表",
        "reports/primitive_graph.json": "primitive 拟合图",
        "reports/primitive_graph_assembled.json": "装配约束后的 primitive 图",
        "reports/primitive_assembly_report.json": "primitive 装配约束报告",
        "reports/primitive_graph_optimized_candidate.json": "开发期 primitive 优化候选",
        "reports/primitive_optimization_report.json": "primitive 优化报告",
        "reports/primitive_optimized_candidate_quality.json": "优化候选质量报告",
        "reports/pattern_selection_report.json": "纸模 pattern 选择报告",
        "reports/papercraft_pattern_graph.json": "纸模 pattern 图",
        "reports/pattern_quality_report.json": "pattern 产品质量门禁",
        "reports/dieline_graph.json": "语义切割/折线图层",
        "reports/fabrication_profile.json": "制作方式与材料参数",
        "reports/pattern_assembly_plan.json": "pattern 拼装步骤计划",
        "reports/connector_plan.json": "连接计划",
        "reports/cut_plan.json": "切割和折线计划",
        "reports/quality_optimization_plan.json": "质量优化计划",
        "paper/pattern_layout.svg": "pattern 语义图纸 SVG",
        "paper/layout.svg": "SVG 展开总览",
        "paper/layout.pdf": "PDF 打印文件",
        "paper/layout.dxf": "DXF 切割文件",
        "paper/assembly_guide.html": "拼装说明书",
    }
    if path.startswith("reports/mesh_flatness_attempt_"):
        return f"{Path(path).stem} 扁平度重试快照"
    if path.startswith("reports/mesh_report_attempt_"):
        return f"{Path(path).stem} mesh 解析快照"
    if path.startswith("reports/blender_report_attempt_"):
        return f"{Path(path).stem} Blender 快照"
    if path.startswith("model/processed_attempt_"):
        return f"{Path(path).stem} OBJ 快照"
    return captions.get(path, Path(path).name)


def qa_path_for(path: str) -> str:
    if path.startswith("reports/controlled_reference_depth_retry_") and not path.endswith("_qa.json"):
        stem = Path(path).stem
        if stem.endswith("_source_profile") or stem.endswith("_strategy") or stem.endswith("_prompt"):
            stem = stem.rsplit("_", 2)[0] if stem.endswith("_source_profile") else stem.rsplit("_", 1)[0]
        return f"reports/{stem}_qa.json"
    mapping = {
        "reports/source_subject_cutout.png": "reports/subject_segmentation_report.json",
        "reports/source_subject_mask.png": "reports/subject_component_report.json",
        "reports/source_foreground_cutout.png": "reports/subject_component_report.json",
        "reports/source_foreground_mask.png": "reports/subject_component_report.json",
        "reports/subject_component_report.json": "reports/subject_component_report.json",
        "reports/subject_selection_agent_report.json": "reports/subject_selection_agent_report.json",
        "reports/subject_selection_applied_report.json": "reports/subject_selection_agent_report.json",
        "reports/subject_mask_adapter_request.json": "reports/subject_mask_adapter_report.json",
        "reports/subject_mask_adapter_report.json": "reports/subject_mask_adapter_report.json",
        "reports/subject_mask_adapter_output.json": "reports/subject_mask_adapter_report.json",
        "reports/subject_mask_adapter_selected_candidate.json": "reports/subject_mask_adapter_report.json",
        "reports/subject_mask_adapter_applied_report.json": "reports/subject_mask_adapter_report.json",
        "reports/controlled_reference_image.png": "reports/controlled_reference_qa.json",
        "reports/controlled_reference_readiness_report.json": "reports/controlled_reference_readiness_report.json",
        "reports/controlled_reference_variant_report.json": "reports/controlled_reference_variant_report.json",
        "model/processed.obj": "reports/mesh_report.json",
        "reports/mesh_flatness_report.json": "reports/mesh_flatness_report.json",
        "reports/image_to_3d_retry_report.json": "reports/image_to_3d_retry_report.json",
        "reports/volume_prior_reconstruction_report.json": "reports/volume_prior_reconstruction_report.json",
        "reports/whole_mesh_segments.json": "reports/whole_mesh_segments_quality.json",
        "reports/multiview_face_id.json": "reports/multiview_render_report.json",
        "reports/multiview_render_report.json": "reports/multiview_render_report.json",
        "reports/part_mask_adapter_request.json": "reports/part_mask_adapter_report.json",
        "reports/part_mask_adapter_output.json": "reports/part_mask_adapter_report.json",
        "reports/part_mask_adapter_report.json": "reports/part_mask_adapter_report.json",
        "reports/part_segments.json": "reports/part_segments_quality.json",
        "reports/part_segments_quality.json": "reports/part_segments_quality.json",
        "reports/part_evidence_graph.json": "reports/part_evidence_graph.json",
        "reports/semantic_parts.json": "reports/semantic_alignment_quality.json",
        "reports/primitive_graph.json": "reports/primitive_fit_report.json",
        "reports/primitive_graph_assembled.json": "reports/primitive_assembly_report.json",
        "reports/primitive_assembly_report.json": "reports/primitive_assembly_report.json",
        "reports/pattern_selection_report.json": "reports/pattern_selection_report.json",
        "reports/papercraft_pattern_graph.json": "reports/pattern_quality_report.json",
        "reports/dieline_graph.json": "reports/dieline_graph.json",
        "reports/fabrication_profile.json": "reports/fabrication_profile.json",
        "reports/cut_plan.json": "reports/cut_plan.json",
        "paper/pattern_layout.svg": "reports/dieline_graph.json",
        "paper/layout.svg": "reports/unfold_report.json",
        "paper/layout.pdf": "reports/unfold_report.json",
        "paper/assembly_guide.html": "reports/assembly_plan.json",
    }
    return mapping.get(path, "")


def artifact_quality_metadata(path: str, context: dict[str, Any] | None = None) -> dict[str, Any]:
    context = context or {}
    metadata = {
        "product_candidate": _default_product_candidate(path),
        "evidence_role": _default_evidence_role(path),
        "qa_status": "",
        "qa_message": "",
        "qa_path": "",
    }
    flatness = context.get("mesh_flatness") or {}
    abstract = context.get("abstract_mesh") or {}
    flatness_evidence_only = _flatness_is_evidence_only(context)

    if path.startswith("image_to_3d/"):
        metadata["product_candidate"] = False
        metadata["evidence_role"] = "image_to_3d_candidate_input" if path.endswith("/input.png") else "image_to_3d_candidate_mesh"
        attempt = _attempt_index_for_image_to_3d_path(path)
        if path.endswith("/mesh.glb"):
            attempt_report = context.get("flatness_attempts", {}).get(attempt)
            if flatness_evidence_only or _flatness_report_failed(attempt_report):
                metadata["evidence_role"] = "rejected_flat_image_to_3d_mesh"
                metadata["qa_status"] = "failed"
                metadata["qa_message"] = "SF3D/Blender candidate failed the mesh flatness gate and is not a product model."
            metadata["qa_path"] = f"reports/mesh_flatness_attempt_{attempt}.json"
        return metadata

    if path == "model/processed.obj":
        if flatness_evidence_only:
            metadata["product_candidate"] = False
            metadata["evidence_role"] = flatness.get("sf3d_evidence_role") or "texture_pose_color_only"
            metadata["qa_status"] = "evidence_only"
            metadata["qa_message"] = "Blender processed OBJ comes from a flat image-to-3D mesh; it is kept only for diagnosis."
        else:
            metadata["product_candidate"] = True
            metadata["evidence_role"] = "processed_mesh_candidate"
            metadata["qa_status"] = "passed" if flatness.get("status") == "passed" else ""
        metadata["qa_path"] = "reports/mesh_flatness_report.json"
        return metadata

    if path.startswith("model/processed_attempt_") and path.endswith(".obj"):
        metadata["product_candidate"] = False
        metadata["evidence_role"] = "rejected_flat_processed_mesh" if flatness_evidence_only else "processed_mesh_attempt"
        attempt = _attempt_index_for_processed_attempt(path)
        attempt_report = context.get("flatness_attempts", {}).get(attempt)
        if flatness_evidence_only or _flatness_report_failed(attempt_report):
            metadata["qa_status"] = "failed"
            metadata["qa_message"] = "This processed OBJ belongs to a rejected image-to-3D retry candidate."
        metadata["qa_path"] = f"reports/mesh_flatness_attempt_{attempt}.json"
        return metadata

    if path == "model/abstract_mesh.obj":
        metadata["product_candidate"] = abstract.get("status") in {"succeeded", "succeeded_with_pattern_volume_prior"}
        metadata["evidence_role"] = (
            "pattern_volume_prior_manufacturing_model"
            if abstract.get("does_not_claim_true_mesh_abstraction")
            else "mesh_derived_manufacturing_model"
        )
        metadata["qa_status"] = "passed" if metadata["product_candidate"] else "failed"
        metadata["qa_message"] = (
            "Generated from a trusted papercraft pattern after flat SF3D retry exhaustion; does not claim true mesh abstraction."
            if abstract.get("does_not_claim_true_mesh_abstraction")
            else "Generated from primitive graph evidence for papercraft manufacturing."
        )
        metadata["qa_path"] = "reports/abstract_mesh_quality.json"
        return metadata

    if path.startswith("paper/"):
        metadata["product_candidate"] = True
        metadata["evidence_role"] = "manufacturing_output"
    return metadata


def _artifact_context(store: ArtifactStore, job_id: str) -> dict[str, Any]:
    flatness_attempts: dict[int, dict[str, Any]] = {}
    base = store.job_dir(job_id)
    for path in sorted((base / "reports").glob("mesh_flatness_attempt_*.json")) if (base / "reports").exists() else []:
        try:
            index = int(path.stem.rsplit("_", 1)[-1])
        except ValueError:
            continue
        flatness_attempts[index] = _read_json(path)
    return {
        "mesh_flatness": _read_json(store.path(job_id, "reports/mesh_flatness_report.json"), create=False),
        "abstract_mesh": _read_json(store.path(job_id, "reports/abstract_mesh_quality.json"), create=False),
        "volume_prior": _read_json(store.path(job_id, "reports/volume_prior_reconstruction_report.json"), create=False),
        "flatness_attempts": flatness_attempts,
    }


def _read_json(path: Path, create: bool = True) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _default_product_candidate(path: str) -> bool:
    if path in {
        "model/abstract_mesh.obj",
        "paper/layout.svg",
        "paper/layout.pdf",
        "paper/layout.dxf",
        "paper/pattern_layout.svg",
        "paper/assembly_guide.html",
    }:
        return True
    if path == "model/processed.obj":
        return True
    return False


def _default_evidence_role(path: str) -> str:
    if path.startswith("reports/"):
        return "report"
    if path.startswith("input/"):
        return "input"
    if path.startswith("paper/"):
        return "manufacturing_output"
    if path.startswith("image_to_3d/"):
        return "image_to_3d_evidence"
    if path.startswith("model/"):
        return "model"
    return "artifact"


def _flatness_is_evidence_only(context: dict[str, Any]) -> bool:
    flatness = context.get("mesh_flatness") or {}
    volume_prior = context.get("volume_prior") or {}
    return (
        flatness.get("status") == "evidence_only_volume_prior_required"
        or flatness.get("sf3d_evidence_role") == "texture_pose_color_only"
        or volume_prior.get("sf3d_evidence_role") == "texture_pose_color_only"
    )


def _flatness_report_failed(report: dict[str, Any] | None) -> bool:
    report = report or {}
    return bool(report.get("hard_failures")) or report.get("status") in {"blocked_retry_required", "failed"}


def _attempt_index_for_image_to_3d_path(path: str) -> int:
    parts = Path(path).parts
    for part in parts:
        if part.startswith("sf3d_retry_"):
            try:
                return int(part.rsplit("_", 1)[-1])
            except ValueError:
                return 0
    return 0


def _attempt_index_for_processed_attempt(path: str) -> int:
    stem = Path(path).stem
    try:
        return int(stem.rsplit("_", 1)[-1])
    except ValueError:
        return 0
