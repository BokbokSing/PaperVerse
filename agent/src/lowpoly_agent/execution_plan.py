from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from typing import Any

from .plan_compiler import PlanCompileContext, PlanCompileError, PlanCompiler


PLANNING_ROLES = (
    "reconstruction_specialist",
    "fabrication_engineer",
    "quality_reviewer",
)

CORE_TOOLS = (
    "shape.hunyuan3d_2mv",
    "segment.p3sam",
    "abstract.plan",
    "abstract.build",
    "connector.solve",
    "papercraft.cutplan",
    "papercraft.unfold",
    "manual.compile",
    "texture.hunyuan3d_paint",
    "quality.review",
    "product.package",
)

OPTIONAL_TOOLS = frozenset({"segment.partfield", "abstract.partfield_mc", "image.cross_view_cartoon_five"})
MANUFACTURING_ROUTES = frozenset({"template", "vsa_layer_a", "partfield_mc", "house_v22"})

AGENT_SAFE_PARAMETER_KEYS: dict[str, frozenset[str]] = {
    "shape.hunyuan3d_2mv": frozenset({"steps", "octree_resolution", "seed"}),
    "segment.p3sam": frozenset({"seed"}),
    "segment.partfield": frozenset({
        "clusters", "clustering", "adjacency", "n_point_per_face", "n_sample_each",
        "preprocess_mesh", "up_axis",
    }),
    "abstract.partfield_mc": frozenset({
        "clusters", "fit_mode", "grid_divisions", "category", "face_resolution",
        "surface_samples", "palette_size", "up_axis", "resolve_overlaps", "part_gap_ratio",
    }),
    "abstract.plan": frozenset({"complexity_budget"}),
    "abstract.build": frozenset({
        "vsa_budgets", "vsa_thresholds", "vsa_metric", "vsa_switch_sweeps",
        "vsa_maximum_self_intersection_pairs", "vsa_extremal_refinement_enabled",
    }),
    "connector.solve": frozenset({"joint_type_policy", "assembly_clearance_mm"}),
    "papercraft.cutplan": frozenset({"glue_tab_width_mm", "tab_side"}),
    "papercraft.unfold": frozenset({"paper", "tab_width_mm"}),
    "manual.compile": frozenset({"instruction_granularity"}),
    "texture.hunyuan3d_paint": frozenset({"conditioning_view"}),
    "quality.review": frozenset({"paper", "tab_width_mm"}),
    "product.package": frozenset({"deliverable_profile"}),
}

HOUSE_TOOLS = (
    "architecture.house_analyze",
    "papercraft.house_compile",
    "quality.house_review",
    "product.package",
)

TOOL_OUTPUTS: dict[str, dict[str, tuple[str, ...]]] = {
    "media.prepare_text_views": {
        "manifest": ("hunyuan_mv_input_manifest.json",),
        "front_image": ("front.png",),
    },
    "media.prepare_views": {
        "manifest": ("hunyuan_mv_input_manifest.json",),
        "front_image": ("front.png",),
    },
    "shape.hunyuan3d_2mv": {"shape_mesh": ("hunyuan3d_2mv_shape.glb", ".glb")},
    "segment.p3sam": {"part_segments": ("part_segments.json",)},
    "segment.partfield": {
        "normalized_mesh": ("partfield_normalized_mesh.ply",),
        "labels": ("partfield_labels.npy",),
        "part_segments": ("partfield_part_segments.json",),
    },
    "abstract.partfield_mc": {
        "partfield_mesh": ("partfield_mc_abstract_mesh.obj",),
        "partfield_mesh_glb": ("partfield_mc_abstract_mesh.glb",),
        "parts": ("partfield_mc_parts.json",),
    },
    "image.cross_view_cartoon_five": {
        "contact_sheet": ("five_view_contact_sheet.png",),
        "acceptance_report": ("acceptance_report.json",),
    },
    "abstract.plan": {
        "recipe": ("recipe.json",),
        "primitive_graph": ("primitive_graph_assembled.json",),
        "semantic_parts": ("semantic_parts.json",),
    },
    "abstract.build": {
        "abstract_mesh": ("abstract_mesh.obj",),
        "abstract_mesh_glb": ("abstract_mesh.glb",),
    },
    "connector.solve": {"connector_plan": ("connector_plan.json",)},
    "papercraft.cutplan": {"cut_plan": ("cut_plan.json",)},
    "papercraft.unfold": {
        "layout_pdf": ("layout.pdf",),
        "layout_svg": ("layout.svg",),
    },
    "manual.compile": {
        "assembly_guide": ("assembly_guide.html",),
        "assembly_plan": ("assembly_plan.json",),
    },
    "texture.hunyuan3d_paint": {
        "textured_mesh": ("textured_abstract_mesh.glb", "hunyuan_official_paint_textured.glb"),
    },
    "quality.review": {"quality_report": ("quality_report.json",)},
    "architecture.house_analyze": {"analysis": ("house_analysis.json",)},
    "papercraft.house_compile": {
        "bundle": ("house_bundle.zip",),
        "printable_pdf": ("printable_net.pdf",),
        "instructions_pdf": ("assembly_instructions.pdf",),
        "model_glb": ("house_proxy.glb",),
        "atomic_steps": ("atomic_steps.json",),
    },
    "quality.house_review": {"quality_report": ("quality_report.json",)},
    "product.package": {"package": ("papercraft_product.zip", ".zip")},
}

TOOL_INPUT_KEYS: dict[str, set[str]] = {
    "media.prepare_text_views": {"object_id", "prompt"},
    "media.prepare_views": {"object_id", "paths"},
    "shape.hunyuan3d_2mv": {"object_id", "manifest"},
    "segment.p3sam": {"mesh"},
    "segment.partfield": {"mesh"},
    "abstract.partfield_mc": {"source_mesh"},
    "image.cross_view_cartoon_five": {"input_glb"},
    "abstract.plan": {"source_mesh", "part_segments"},
    "abstract.build": {"source_mesh", "primitive_graph"},
    "connector.solve": {"recipe", "primitive_graph"},
    "papercraft.cutplan": {"recipe", "primitive_graph", "connector_plan"},
    "papercraft.unfold": {"abstract_mesh"},
    "manual.compile": {"recipe", "connector_plan", "cut_plan"},
    "texture.hunyuan3d_paint": {"object_id", "manifest", "input_glb"},
    "quality.review": {
        "abstract_mesh",
        "recipe",
        "part_segments",
        "primitive_graph",
        "connector_plan",
        "semantic_parts",
    },
    "architecture.house_analyze": {"image"},
    "papercraft.house_compile": {"image", "analysis"},
    "quality.house_review": {"image", "bundle"},
    "product.package": {"artifacts", "object_id"},
}

CONTEXT_INPUTS: dict[tuple[str, str], str] = {
    ("media.prepare_text_views", "object_id"): "run_id",
    ("media.prepare_text_views", "prompt"): "prompt",
    ("media.prepare_views", "object_id"): "run_id",
    ("media.prepare_views", "paths"): "source_paths",
    ("shape.hunyuan3d_2mv", "object_id"): "run_id",
    ("texture.hunyuan3d_paint", "object_id"): "run_id",
    ("product.package", "object_id"): "run_id",
    ("architecture.house_analyze", "image"): "primary_source_path",
    ("papercraft.house_compile", "image"): "primary_source_path",
    ("quality.house_review", "image"): "primary_source_path",
}

ARTIFACT_INPUTS: dict[tuple[str, str], tuple[str, str]] = {
    ("shape.hunyuan3d_2mv", "manifest"): ("capture", "manifest"),
    ("segment.p3sam", "mesh"): ("shape.hunyuan3d_2mv", "shape_mesh"),
    ("segment.partfield", "mesh"): ("shape.hunyuan3d_2mv", "shape_mesh"),
    ("abstract.partfield_mc", "source_mesh"): ("shape.hunyuan3d_2mv", "shape_mesh"),
    ("image.cross_view_cartoon_five", "input_glb"): ("shape.hunyuan3d_2mv", "shape_mesh"),
    ("abstract.partfield_mc", "normalized_mesh"): ("segment.partfield", "normalized_mesh"),
    ("abstract.partfield_mc", "labels"): ("segment.partfield", "labels"),
    ("abstract.plan", "source_mesh"): ("shape.hunyuan3d_2mv", "shape_mesh"),
    ("abstract.plan", "part_segments"): ("segment.p3sam", "part_segments"),
    ("abstract.build", "source_mesh"): ("shape.hunyuan3d_2mv", "shape_mesh"),
    ("abstract.build", "primitive_graph"): ("abstract.plan", "primitive_graph"),
    ("abstract.build", "partfield_mesh"): ("abstract.partfield_mc", "partfield_mesh"),
    ("connector.solve", "recipe"): ("abstract.plan", "recipe"),
    ("connector.solve", "primitive_graph"): ("abstract.plan", "primitive_graph"),
    ("papercraft.cutplan", "recipe"): ("abstract.plan", "recipe"),
    ("papercraft.cutplan", "primitive_graph"): ("abstract.plan", "primitive_graph"),
    ("papercraft.cutplan", "connector_plan"): ("connector.solve", "connector_plan"),
    ("papercraft.unfold", "abstract_mesh"): ("abstract.build", "abstract_mesh"),
    ("manual.compile", "recipe"): ("abstract.plan", "recipe"),
    ("manual.compile", "connector_plan"): ("connector.solve", "connector_plan"),
    ("manual.compile", "cut_plan"): ("papercraft.cutplan", "cut_plan"),
    ("texture.hunyuan3d_paint", "manifest"): ("capture", "manifest"),
    ("texture.hunyuan3d_paint", "input_glb"): ("abstract.build", "abstract_mesh_glb"),
    ("quality.review", "abstract_mesh"): ("abstract.build", "abstract_mesh"),
    ("quality.review", "recipe"): ("abstract.plan", "recipe"),
    ("quality.review", "part_segments"): ("segment.p3sam", "part_segments"),
    ("quality.review", "primitive_graph"): ("abstract.plan", "primitive_graph"),
    ("quality.review", "connector_plan"): ("connector.solve", "connector_plan"),
    ("quality.review", "semantic_parts"): ("abstract.plan", "semantic_parts"),
    ("architecture.house_analyze", "image"): ("capture", "front_image"),
    ("papercraft.house_compile", "image"): ("capture", "front_image"),
    ("papercraft.house_compile", "analysis"): ("architecture.house_analyze", "analysis"),
    ("quality.house_review", "image"): ("capture", "front_image"),
    ("quality.house_review", "bundle"): ("papercraft.house_compile", "bundle"),
}


class ExecutionPlanError(ValueError):
    pass


def execution_plan_template(
    *,
    run_id: str,
    mode: str,
    permitted_tool_specs: list[dict[str, Any]],
) -> dict[str, Any]:
    capture_tool = "media.prepare_text_views" if mode == "text" else "media.prepare_views"
    versions = {str(item.get("name")): str(item.get("version")) for item in permitted_tool_specs}

    def version(tool: str) -> str:
        return versions.get(tool, "1.0.0")

    def context(name: str) -> dict[str, str]:
        return {"context": name}

    def artifact(node_id: str, output: str) -> dict[str, dict[str, str]]:
        return {"artifact": {"node_id": node_id, "output": output}}

    nodes: list[dict[str, Any]] = [
        {
            "id": "capture",
            "tool": capture_tool,
            "tool_version": version(capture_tool),
            "depends_on": [],
            "inputs": (
                {"object_id": context("run_id"), "prompt": context("prompt")}
                if mode == "text"
                else {"object_id": context("run_id"), "paths": context("source_paths")}
            ),
            "parameters": {},
        },
        {
            "id": "shape",
            "tool": "shape.hunyuan3d_2mv",
            "tool_version": version("shape.hunyuan3d_2mv"),
            "depends_on": ["capture"],
            "inputs": {"object_id": context("run_id"), "manifest": artifact("capture", "manifest")},
            "parameters": {"steps": 5, "octree_resolution": 256, "seed": 42},
        },
        {
            "id": "segment",
            "tool": "segment.p3sam",
            "tool_version": version("segment.p3sam"),
            "depends_on": ["shape"],
            "inputs": {"mesh": artifact("shape", "shape_mesh")},
            "parameters": {"seed": 42},
        },
        {
            "id": "abstract_plan",
            "tool": "abstract.plan",
            "tool_version": version("abstract.plan"),
            "depends_on": ["shape", "segment"],
            "inputs": {
                "source_mesh": artifact("shape", "shape_mesh"),
                "part_segments": artifact("segment", "part_segments"),
            },
            "parameters": {"complexity_budget": 12},
        },
        {
            "id": "abstract_build",
            "tool": "abstract.build",
            "tool_version": version("abstract.build"),
            "depends_on": ["shape", "abstract_plan"],
            "inputs": {
                "source_mesh": artifact("shape", "shape_mesh"),
                "primitive_graph": artifact("abstract_plan", "primitive_graph"),
            },
            "parameters": {"backend": "template"},
        },
        {
            "id": "connector",
            "tool": "connector.solve",
            "tool_version": version("connector.solve"),
            "depends_on": ["abstract_plan"],
            "inputs": {
                "recipe": artifact("abstract_plan", "recipe"),
                "primitive_graph": artifact("abstract_plan", "primitive_graph"),
            },
            "parameters": {"joint_type_policy": "auto", "assembly_clearance_mm": 0.4},
        },
        {
            "id": "cutplan",
            "tool": "papercraft.cutplan",
            "tool_version": version("papercraft.cutplan"),
            "depends_on": ["abstract_plan", "connector"],
            "inputs": {
                "recipe": artifact("abstract_plan", "recipe"),
                "primitive_graph": artifact("abstract_plan", "primitive_graph"),
                "connector_plan": artifact("connector", "connector_plan"),
            },
            "parameters": {"glue_tab_width_mm": 6.0, "tab_side": "outside"},
        },
        {
            "id": "unfold",
            "tool": "papercraft.unfold",
            "tool_version": version("papercraft.unfold"),
            "depends_on": ["abstract_build", "cutplan"],
            "inputs": {"abstract_mesh": artifact("abstract_build", "abstract_mesh")},
            "parameters": {"paper": "A4", "tab_width_mm": 6.0},
        },
        {
            "id": "manual",
            "tool": "manual.compile",
            "tool_version": version("manual.compile"),
            "depends_on": ["abstract_plan", "connector", "cutplan", "unfold"],
            "inputs": {
                "recipe": artifact("abstract_plan", "recipe"),
                "connector_plan": artifact("connector", "connector_plan"),
                "cut_plan": artifact("cutplan", "cut_plan"),
            },
            "parameters": {"instruction_granularity": "standard"},
        },
        {
            "id": "texture",
            "tool": "texture.hunyuan3d_paint",
            "tool_version": version("texture.hunyuan3d_paint"),
            "depends_on": ["capture", "abstract_build", "manual"],
            "inputs": {
                "object_id": context("run_id"),
                "manifest": artifact("capture", "manifest"),
                "input_glb": artifact("abstract_build", "abstract_mesh_glb"),
            },
            "parameters": {"conditioning_view": "front"},
        },
        {
            "id": "quality",
            "tool": "quality.review",
            "tool_version": version("quality.review"),
            "depends_on": ["segment", "abstract_plan", "abstract_build", "connector", "texture"],
            "inputs": {
                "abstract_mesh": artifact("abstract_build", "abstract_mesh"),
                "recipe": artifact("abstract_plan", "recipe"),
                "part_segments": artifact("segment", "part_segments"),
                "primitive_graph": artifact("abstract_plan", "primitive_graph"),
                "connector_plan": artifact("connector", "connector_plan"),
                "semantic_parts": artifact("abstract_plan", "semantic_parts"),
            },
            "parameters": {"paper": "A4", "tab_width_mm": 6.0},
        },
        {
            "id": "package",
            "tool": "product.package",
            "tool_version": version("product.package"),
            "depends_on": [
                "shape", "segment", "abstract_plan", "abstract_build", "connector", "cutplan",
                "unfold", "manual", "texture", "quality",
            ],
            "inputs": {
                "object_id": context("run_id"),
                "artifacts": {
                    "upstream_artifacts": {
                        "node_ids": [
                            "shape", "segment", "abstract_plan", "abstract_build", "connector", "cutplan",
                            "unfold", "manual", "texture", "quality",
                        ],
                        "max_items": 64,
                    }
                },
            },
            "parameters": {"deliverable_profile": "full"},
        },
    ]
    return {
        "schema_version": "1.0",
        "plan_id": f"{run_id}:execution-plan:1",
        "run_id": run_id,
        "nodes": nodes,
        "quality_gates": [{"node_id": "quality", "required": True, "score_gte": 70.0}],
        "deliverables": [
            {"node_id": "abstract_build", "output": "abstract_mesh", "required": True},
            {"node_id": "unfold", "output": "layout_pdf", "required": True},
            {"node_id": "manual", "output": "assembly_guide", "required": True},
            {"node_id": "texture", "output": "textured_mesh", "required": True},
            {"node_id": "quality", "output": "quality_report", "required": True},
            {"node_id": "package", "output": "package", "required": True},
        ],
        "failure_policy": {
            "automatic_repair": True,
            "max_repair_rounds": 2,
            "max_attempts_per_node": 1,
            "reuse_succeeded_nodes": True,
            "failed_quality_action": "human_review",
        },
        "planning_reports": {
            role: {
                "summary": "REPLACE_WITH_ROLE_REPORT",
                "decisions": [],
                "risks": [],
                "parameter_changes": {},
            }
            for role in PLANNING_ROLES
        },
    }


def house_execution_plan_template(
    *,
    run_id: str,
    mode: str,
    permitted_tool_specs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Return the exact architecture-specific alternative product closure."""
    if mode not in {"text", "images"}:
        raise ExecutionPlanError("house_v22 lane supports text or image projects")
    versions = {str(item.get("name")): str(item.get("version")) for item in permitted_tool_specs}

    def version(tool: str) -> str:
        return versions.get(tool, "1.0.0")

    def context(name: str) -> dict[str, str]:
        return {"context": name}

    def artifact(node_id: str, output: str) -> dict[str, dict[str, str]]:
        return {"artifact": {"node_id": node_id, "output": output}}

    nodes: list[dict[str, Any]] = []
    if mode == "text":
        nodes.append({
            "id": "capture",
            "tool": "media.prepare_text_views",
            "tool_version": version("media.prepare_text_views"),
            "depends_on": [],
            "inputs": {"object_id": context("run_id"), "prompt": context("prompt")},
            "parameters": {},
        })
        image_binding = artifact("capture", "front_image")
        analyze_dependencies = ["capture"]
    else:
        image_binding = context("primary_source_path")
        analyze_dependencies = []
    nodes.extend([
        {
            "id": "house_analyze",
            "tool": "architecture.house_analyze",
            "tool_version": version("architecture.house_analyze"),
            "depends_on": analyze_dependencies,
            "inputs": {"image": image_binding},
            "parameters": {},
        },
        {
            "id": "house_compile",
            "tool": "papercraft.house_compile",
            "tool_version": version("papercraft.house_compile"),
            "depends_on": [*analyze_dependencies, "house_analyze"],
            "inputs": {
                "image": image_binding,
                "analysis": artifact("house_analyze", "analysis"),
            },
            "parameters": {},
        },
        {
            "id": "house_quality",
            "tool": "quality.house_review",
            "tool_version": version("quality.house_review"),
            "depends_on": [*analyze_dependencies, "house_compile"],
            "inputs": {
                "image": image_binding,
                "bundle": artifact("house_compile", "bundle"),
            },
            "parameters": {},
        },
        {
            "id": "package",
            "tool": "product.package",
            "tool_version": version("product.package"),
            "depends_on": ["house_analyze", "house_compile", "house_quality"],
            "inputs": {
                "object_id": context("run_id"),
                "artifacts": {
                    "upstream_artifacts": {
                        "node_ids": ["house_analyze", "house_compile", "house_quality"],
                        "max_items": 64,
                    }
                },
            },
            "parameters": {"deliverable_profile": "full"},
        },
    ])
    return {
        "schema_version": "1.0",
        "plan_id": f"{run_id}:execution-plan:house-v22:1",
        "run_id": run_id,
        "nodes": nodes,
        "quality_gates": [{"node_id": "house_quality", "required": True, "score_gte": 70.0}],
        "deliverables": [
            {"node_id": "house_compile", "output": "printable_pdf", "required": True},
            {"node_id": "house_compile", "output": "instructions_pdf", "required": True},
            {"node_id": "house_compile", "output": "atomic_steps", "required": True},
            {"node_id": "house_quality", "output": "quality_report", "required": True},
            {"node_id": "package", "output": "package", "required": True},
        ],
        "failure_policy": {
            "automatic_repair": True,
            "max_repair_rounds": 2,
            "max_attempts_per_node": 1,
            "reuse_succeeded_nodes": True,
            "failed_quality_action": "human_review",
        },
        "planning_reports": {
            role: {
                "summary": "REPLACE_WITH_ROLE_REPORT",
                "decisions": [],
                "risks": [],
                "parameter_changes": {},
            }
            for role in PLANNING_ROLES
        },
    }


def manufacturing_route_plan_template(
    *,
    run_id: str,
    mode: str,
    permitted_tool_specs: list[dict[str, Any]],
    manufacturing_route: str,
    include_cross_view_cartoon: bool = False,
) -> dict[str, Any]:
    """Build the exact server-owned topology for the selected manufacturing route."""
    if manufacturing_route not in MANUFACTURING_ROUTES:
        raise ExecutionPlanError(f"unknown manufacturing route: {manufacturing_route}")
    if manufacturing_route == "house_v22":
        if include_cross_view_cartoon:
            raise ExecutionPlanError("cross-view cartoon is not supported for house_v22")
        return house_execution_plan_template(
            run_id=run_id, mode=mode, permitted_tool_specs=permitted_tool_specs
        )

    versions = {str(item.get("name")): str(item.get("version")) for item in permitted_tool_specs}
    plan = deepcopy(execution_plan_template(
        run_id=run_id, mode=mode, permitted_tool_specs=permitted_tool_specs
    ))
    abstract = next(node for node in plan["nodes"] if node["id"] == "abstract_build")
    abstract["parameters"] = {"backend": manufacturing_route}
    if manufacturing_route != "partfield_mc":
        plan["plan_id"] = f"{run_id}:execution-plan:{manufacturing_route}:1"
    else:
        nodes = plan["nodes"]
        abstract_index = next(index for index, node in enumerate(nodes) if node["id"] == "abstract_build")
        nodes[abstract_index:abstract_index] = [
        {
            "id": "segment_partfield",
            "tool": "segment.partfield",
            "tool_version": versions.get("segment.partfield", "1.0.0"),
            "depends_on": ["shape"],
            "inputs": {"mesh": {"artifact": {"node_id": "shape", "output": "shape_mesh"}}},
            "parameters": {
                "clusters": 10, "clustering": "agglo", "adjacency": "mst",
                "n_point_per_face": 200, "n_sample_each": 3000,
                "preprocess_mesh": False, "up_axis": "y", "force": False,
            },
        },
        {
            "id": "abstract_partfield_mc",
            "tool": "abstract.partfield_mc",
            "tool_version": versions.get("abstract.partfield_mc", "1.0.0"),
            "depends_on": ["shape", "segment_partfield"],
            "inputs": {
                "source_mesh": {"artifact": {"node_id": "shape", "output": "shape_mesh"}},
                "normalized_mesh": {
                    "artifact": {"node_id": "segment_partfield", "output": "normalized_mesh"}
                },
                "labels": {"artifact": {"node_id": "segment_partfield", "output": "labels"}},
            },
            "parameters": {
                "clusters": 10, "fit_mode": "aabb", "grid_divisions": 32,
                "category": "generic", "face_resolution": 64,
                "surface_samples": 300000, "palette_size": 0, "up_axis": "y",
                "resolve_overlaps": False, "part_gap_ratio": 0.0,
            },
        },
        ]
        abstract["depends_on"].append("abstract_partfield_mc")
        abstract["inputs"]["partfield_mesh"] = {
            "artifact": {"node_id": "abstract_partfield_mc", "output": "partfield_mesh"}
        }
        package = next(node for node in nodes if node["id"] == "package")
        package["depends_on"].extend(["segment_partfield", "abstract_partfield_mc"])
        package["inputs"]["artifacts"]["upstream_artifacts"]["node_ids"].extend(
            ["segment_partfield", "abstract_partfield_mc"]
        )
        plan["plan_id"] = f"{run_id}:execution-plan:partfield-mc:1"

    if include_cross_view_cartoon:
        tool_version = versions.get("image.cross_view_cartoon_five")
        if not tool_version:
            raise ExecutionPlanError("cross-view cartoon tool is not permitted")
        nodes = plan["nodes"]
        shape_index = next(index for index, node in enumerate(nodes) if node["id"] == "shape")
        nodes.insert(shape_index + 1, {
            "id": "crossview_cartoon",
            "tool": "image.cross_view_cartoon_five",
            "tool_version": tool_version,
            "depends_on": ["shape"],
            "inputs": {"input_glb": {"artifact": {"node_id": "shape", "output": "shape_mesh"}}},
            "parameters": {},
        })
        package = next(node for node in nodes if node["id"] == "package")
        package["depends_on"].append("crossview_cartoon")
        package["inputs"]["artifacts"]["upstream_artifacts"]["node_ids"].append(
            "crossview_cartoon"
        )
        plan["deliverables"].append({
            "node_id": "crossview_cartoon", "output": "contact_sheet", "required": True,
        })
        plan["plan_id"] = plan["plan_id"].removesuffix(":1") + ":crossview:1"
    return plan


def validate_execution_plan(
    plan: Any,
    *,
    expected_run_id: str,
    mode: str,
    permitted_tool_specs: list[dict[str, Any]],
    manufacturing_route: str | None = None,
    include_cross_view_cartoon: bool | None = None,
) -> dict[str, Any]:
    from .lowpoly_plan_plugin import LowPolyPlanPlugin

    context = PlanCompileContext(
        expected_run_id=expected_run_id,
        permitted_tool_specs=tuple(
            (str(item.get("name")), str(item.get("version"))) for item in permitted_tool_specs
        ),
        domain_context={"mode": mode, "manufacturing_route": manufacturing_route},
    )
    try:
        compiled = PlanCompiler().compile(plan, context=context, plugin=LowPolyPlanPlugin())
        if include_cross_view_cartoon is not None:
            has_cross_view = any(
                node.get("tool") == "image.cross_view_cartoon_five"
                for node in compiled.get("nodes", [])
                if isinstance(node, dict)
            )
            if has_cross_view != include_cross_view_cartoon:
                expected = "present" if include_cross_view_cartoon else "absent"
                raise ExecutionPlanError(
                    "cross-view delivery topology does not match the persisted project "
                    f"selection: image.cross_view_cartoon_five must be {expected}"
                )
        return compiled
    except (PlanCompileError, ExecutionPlanError) as exc:
        raise ExecutionPlanError(str(exc)) from exc


def execution_plan_sha256(plan: dict[str, Any]) -> str:
    payload = json.dumps(plan, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def apply_planning_parameter_changes(plan: Any) -> dict[str, Any]:
    """Compile specialist proposals into bounded node parameters with provenance.

    Planning agents may tune only parameters already declared by the server-owned
    plan.  They cannot add nodes, change dependencies, inputs, providers, routes,
    or execution policy.  Conflicting proposals fail closed instead of silently
    choosing whichever role happened to run last.
    """
    if not isinstance(plan, dict):
        raise ExecutionPlanError("execution_plan proposal must be an object")
    compiled = deepcopy(plan)
    nodes = compiled.get("nodes")
    reports = compiled.get("planning_reports")
    if not isinstance(nodes, list) or not isinstance(reports, dict):
        raise ExecutionPlanError("execution_plan cannot compile planning parameter changes")
    node_by_id = {
        str(node.get("id") or ""): node for node in nodes if isinstance(node, dict)
    }
    provenance: dict[str, Any] = {}
    rejections: list[dict[str, Any]] = []
    proposed_values: dict[tuple[str, str], Any] = {}
    for role in PLANNING_ROLES:
        report = reports.get(role)
        normalized_references = _normalize_planning_parameter_change_node_ids(report, node_by_id)
        _validate_planning_report(role, report)
        for node_id, proposal in report["parameter_changes"].items():
            node = node_by_id.get(node_id)
            if node is None or node_id == "capture":
                raise ExecutionPlanError(
                    f"planning report references an unknown or server-owned node: {role}.{node_id}"
                )
            parameters = proposal["parameters"]
            declared = node.get("parameters")
            safe_keys = AGENT_SAFE_PARAMETER_KEYS.get(str(node.get("tool") or ""), frozenset())
            if not isinstance(declared, dict) or not set(parameters) <= safe_keys:
                raise ExecutionPlanError(
                    f"planning report attempts an undeclared Agent-safe parameter: {role}.{node_id}"
                )
            try:
                _validate_parameters(str(node.get("tool") or ""), {**declared, **parameters})
            except ExecutionPlanError as exc:
                rejections.append(
                    {
                        "role": role,
                        "node_id": node_id,
                        "proposed_reference": normalized_references.get(node_id, node_id),
                        "reason": str(exc),
                        "action": "server_defaults_retained",
                    }
                )
                continue
            for name, value in parameters.items():
                key = (node_id, name)
                if key in proposed_values and proposed_values[key] != value:
                    raise ExecutionPlanError(
                        f"planning reports conflict on parameter: {node_id}.{name}"
                    )
                proposed_values[key] = value
                node["parameters"][name] = value
                provenance[f"{node_id}.{name}"] = {
                    "source": "planning_agent",
                    "proposed_by": role,
                    "reason": proposal["reason"].strip(),
                    "evidence": list(proposal.get("evidence") or []),
                }
    compiled["parameter_provenance"] = provenance
    compiled["planning_parameter_rejections"] = rejections
    return compiled


def _normalize_planning_parameter_change_node_ids(
    report: Any,
    node_by_id: dict[str, dict[str, Any]],
) -> dict[str, str]:
    """Resolve an unambiguous tool name to its server-owned node ID.

    Specialist models occasionally use the catalog tool name (for example
    ``abstract.plan``) even though the report contract asks for the plan node
    ID (``abstract_plan``). This normalization changes no topology or
    parameters; ambiguous and unknown references still fail closed below.
    """

    if not isinstance(report, dict) or not isinstance(report.get("parameter_changes"), dict):
        return {}
    changes = report["parameter_changes"]
    tool_to_ids: dict[str, list[str]] = {}
    for node_id, node in node_by_id.items():
        tool_to_ids.setdefault(str(node.get("tool") or ""), []).append(node_id)
    normalized: dict[str, Any] = {}
    references: dict[str, str] = {}
    for reference, proposal in changes.items():
        target = reference
        if isinstance(reference, str) and reference not in node_by_id:
            candidates = tool_to_ids.get(reference, [])
            if len(candidates) == 1:
                target = candidates[0]
        if target in normalized:
            raise ExecutionPlanError(
                f"planning report contains duplicate node references after normalization: {reference}"
            )
        normalized[target] = proposal
        if isinstance(target, str) and isinstance(reference, str):
            references[target] = reference
    report["parameter_changes"] = normalized
    return references


def _validate_bindings(
    node_id: str,
    tool: str,
    inputs: dict[str, Any],
    node_by_id: dict[str, dict[str, Any]],
    ancestors: set[str],
) -> None:
    for input_name, binding in inputs.items():
        if not isinstance(binding, dict) or len(binding) != 1:
            raise ExecutionPlanError(f"execution_plan input binding is invalid: {node_id}.{input_name}")
        if "context" in binding:
            context = binding["context"]
            if CONTEXT_INPUTS.get((tool, input_name)) != context:
                raise ExecutionPlanError(f"execution_plan context binding is invalid: {node_id}.{input_name}")
            continue
        if "artifact" in binding:
            reference = binding["artifact"]
            if not isinstance(reference, dict) or set(reference) != {"node_id", "output"}:
                raise ExecutionPlanError(f"execution_plan artifact binding is invalid: {node_id}.{input_name}")
            source_id = str(reference.get("node_id") or "")
            output = str(reference.get("output") or "")
            if source_id not in ancestors or source_id not in node_by_id:
                raise ExecutionPlanError(f"execution_plan artifact source is not an upstream dependency: {node_id}.{input_name}")
            source_tool = str(node_by_id[source_id]["tool"])
            if output not in TOOL_OUTPUTS[source_tool]:
                raise ExecutionPlanError(f"execution_plan artifact output is invalid: {source_id}.{output}")
            expected_source_tool, expected_output = ARTIFACT_INPUTS.get((tool, input_name), ("", ""))
            if expected_source_tool == "capture":
                source_type_matches = source_tool in {"media.prepare_text_views", "media.prepare_views"}
            else:
                source_type_matches = source_tool == expected_source_tool
            if not source_type_matches or output != expected_output:
                raise ExecutionPlanError(f"execution_plan artifact type is invalid: {node_id}.{input_name}")
            continue
        if "upstream_artifacts" in binding and tool == "product.package" and input_name == "artifacts":
            selection = binding["upstream_artifacts"]
            if not isinstance(selection, dict) or set(selection) != {"node_ids", "max_items"}:
                raise ExecutionPlanError("execution_plan package artifact selector is invalid")
            selected = selection["node_ids"]
            maximum = selection["max_items"]
            if (
                not isinstance(selected, list)
                or not selected
                or len(selected) != len(set(selected))
                or any(value not in ancestors for value in selected)
                or not isinstance(maximum, int)
                or maximum < 1
                or maximum > 64
            ):
                raise ExecutionPlanError("execution_plan package artifact selector exceeds its safe closure")
            continue
        raise ExecutionPlanError(f"execution_plan input binding kind is invalid: {node_id}.{input_name}")


def _validate_parameters(tool: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ExecutionPlanError(f"execution_plan parameters must be an object for {tool}")
    parameters = dict(value)
    allowed: set[str] = set()
    if tool == "shape.hunyuan3d_2mv":
        allowed = {"steps", "octree_resolution", "seed"}
        if not isinstance(parameters.get("steps"), int) or not 1 <= parameters["steps"] <= 50:
            raise ExecutionPlanError("execution_plan Shape steps must be between 1 and 50")
        if parameters.get("octree_resolution") not in {64, 128, 256, 384, 512}:
            raise ExecutionPlanError("execution_plan Shape octree_resolution is invalid")
        if not isinstance(parameters.get("seed"), int):
            raise ExecutionPlanError("execution_plan Shape seed must be an integer")
    elif tool == "segment.p3sam":
        allowed = {"seed"}
        if not isinstance(parameters.get("seed"), int):
            raise ExecutionPlanError("execution_plan P3-SAM seed must be an integer")
    elif tool == "segment.partfield":
        allowed = {
            "clusters", "clustering", "adjacency", "n_point_per_face", "n_sample_each",
            "preprocess_mesh", "up_axis", "force",
        }
        clusters = parameters.get("clusters")
        if not isinstance(clusters, int) or not 2 <= clusters <= 64:
            raise ExecutionPlanError("execution_plan PartField clusters must be between 2 and 64")
        if parameters.get("clustering") not in {"agglo", "kmeans"}:
            raise ExecutionPlanError("execution_plan PartField clustering is invalid")
        if parameters.get("adjacency") not in {"naive", "mst"}:
            raise ExecutionPlanError("execution_plan PartField adjacency is invalid")
        if not isinstance(parameters.get("n_point_per_face"), int) or not 50 <= parameters["n_point_per_face"] <= 2000:
            raise ExecutionPlanError("execution_plan PartField n_point_per_face is invalid")
        if not isinstance(parameters.get("n_sample_each"), int) or not 500 <= parameters["n_sample_each"] <= 20000:
            raise ExecutionPlanError("execution_plan PartField n_sample_each is invalid")
        if not isinstance(parameters.get("preprocess_mesh"), bool) or not isinstance(parameters.get("force"), bool):
            raise ExecutionPlanError("execution_plan PartField boolean controls are invalid")
        if parameters.get("up_axis") not in {"x", "y", "z"}:
            raise ExecutionPlanError("execution_plan PartField up_axis is invalid")
    elif tool == "abstract.partfield_mc":
        allowed = {
            "clusters", "fit_mode", "grid_divisions", "category", "face_resolution",
            "surface_samples", "palette_size", "up_axis", "resolve_overlaps", "part_gap_ratio",
        }
        if not isinstance(parameters.get("clusters"), int) or not 1 <= parameters["clusters"] <= 64:
            raise ExecutionPlanError("execution_plan PartField-MC clusters is invalid")
        if parameters.get("fit_mode") not in {"obb", "aabb", "shared"}:
            raise ExecutionPlanError("execution_plan PartField-MC fit_mode is invalid")
        if not isinstance(parameters.get("grid_divisions"), int) or not 0 <= parameters["grid_divisions"] <= 256:
            raise ExecutionPlanError("execution_plan PartField-MC grid_divisions is invalid")
        if parameters.get("category") not in {"generic", "auto", "animal", "person"}:
            raise ExecutionPlanError("execution_plan PartField-MC category is invalid")
        if not isinstance(parameters.get("face_resolution"), int) or not 16 <= parameters["face_resolution"] <= 256:
            raise ExecutionPlanError("execution_plan PartField-MC face_resolution is invalid")
        if not isinstance(parameters.get("surface_samples"), int) or not 10000 <= parameters["surface_samples"] <= 2000000:
            raise ExecutionPlanError("execution_plan PartField-MC surface_samples is invalid")
        if not isinstance(parameters.get("palette_size"), int) or not 0 <= parameters["palette_size"] <= 256:
            raise ExecutionPlanError("execution_plan PartField-MC palette_size is invalid")
        if parameters.get("up_axis") not in {"x", "y", "z"}:
            raise ExecutionPlanError("execution_plan PartField-MC up_axis is invalid")
        if not isinstance(parameters.get("resolve_overlaps"), bool):
            raise ExecutionPlanError("execution_plan PartField-MC resolve_overlaps is invalid")
        gap = parameters.get("part_gap_ratio")
        if not isinstance(gap, (int, float)) or not 0 <= float(gap) <= 0.25:
            raise ExecutionPlanError("execution_plan PartField-MC part_gap_ratio is invalid")
    elif tool == "abstract.plan":
        allowed = {"complexity_budget"}
        budget = parameters.get("complexity_budget")
        if not isinstance(budget, int) or not 1 <= budget <= 64:
            raise ExecutionPlanError("execution_plan primitive complexity_budget must be between 1 and 64")
    elif tool == "abstract.build":
        allowed = set()
        if parameters:
            supported = {
                "backend", "fallback_backend", "vsa_budgets", "vsa_thresholds", "vsa_metric",
                "vsa_switch_sweeps", "vsa_maximum_self_intersection_pairs",
                "vsa_extremal_refinement_enabled",
            }
            if not set(parameters) <= supported:
                raise ExecutionPlanError("execution_plan AbstractMesh parameters contain unsupported keys")
            allowed = set(parameters)
            if "backend" in parameters and parameters.get("backend") not in {"template", "vsa_layer_a", "partfield_mc", "auto"}:
                raise ExecutionPlanError("execution_plan AbstractMesh backend is invalid")
            if "fallback_backend" in parameters and parameters.get("fallback_backend") not in {"auto", "none", "template", "vsa_layer_a", "partfield_mc"}:
                raise ExecutionPlanError("execution_plan AbstractMesh fallback backend is invalid")
            if "vsa_metric" in parameters and parameters.get("vsa_metric") not in {"l2", "l21"}:
                raise ExecutionPlanError("execution_plan VSA metric is invalid")
            if "vsa_extremal_refinement_enabled" in parameters and not isinstance(parameters["vsa_extremal_refinement_enabled"], bool):
                raise ExecutionPlanError("execution_plan VSA extremal refinement control is invalid")
    elif tool == "connector.solve":
        allowed = {"joint_type_policy", "assembly_clearance_mm"}
        if parameters.get("joint_type_policy") not in {"auto", "glue_tab", "tab_slot_lock"}:
            raise ExecutionPlanError("execution_plan connector joint_type_policy is invalid")
        clearance = parameters.get("assembly_clearance_mm")
        if not isinstance(clearance, (int, float)) or not 0 <= float(clearance) <= 2.0:
            raise ExecutionPlanError("execution_plan connector assembly_clearance_mm is invalid")
    elif tool == "papercraft.cutplan":
        allowed = {"glue_tab_width_mm", "tab_side"}
        width = parameters.get("glue_tab_width_mm")
        if not isinstance(width, (int, float)) or not 0.5 <= float(width) <= 20.0:
            raise ExecutionPlanError("execution_plan cut-plan glue_tab_width_mm is invalid")
        if parameters.get("tab_side") not in {"outside", "inside"}:
            raise ExecutionPlanError("execution_plan cut-plan tab_side is invalid")
    elif tool == "manual.compile":
        allowed = {"instruction_granularity"}
        if parameters.get("instruction_granularity") not in {"compact", "standard", "detailed"}:
            raise ExecutionPlanError("execution_plan manual instruction_granularity is invalid")
    elif tool == "texture.hunyuan3d_paint":
        allowed = {"conditioning_view"}
        if parameters.get("conditioning_view") not in {"front", "left", "back"}:
            raise ExecutionPlanError("execution_plan texture conditioning_view is invalid")
    elif tool in {"papercraft.unfold", "quality.review"}:
        allowed = {"paper", "tab_width_mm"}
        if parameters.get("paper") not in {"A4", "A3", "Letter"}:
            raise ExecutionPlanError(f"execution_plan paper is invalid for {tool}")
        width = parameters.get("tab_width_mm")
        if not isinstance(width, (int, float)) or not 0.5 <= float(width) <= 20.0:
            raise ExecutionPlanError(f"execution_plan tab_width_mm is invalid for {tool}")
    elif tool == "product.package":
        allowed = {"deliverable_profile"}
        if parameters.get("deliverable_profile") not in {"core", "full", "audit"}:
            raise ExecutionPlanError("execution_plan package deliverable_profile is invalid")
    if set(parameters) != allowed:
        raise ExecutionPlanError(f"execution_plan parameters contain unsupported keys for {tool}")
    return parameters


def _validate_quality_gates(value: Any, node_by_id: dict[str, dict[str, Any]]) -> None:
    if not isinstance(value, list) or len(value) != 1 or not isinstance(value[0], dict):
        raise ExecutionPlanError("execution_plan requires exactly one final quality gate")
    gate = value[0]
    if set(gate) != {"node_id", "required", "score_gte"}:
        raise ExecutionPlanError("execution_plan quality gate fields are invalid")
    node = node_by_id.get(str(gate.get("node_id") or ""))
    if not node or node.get("tool") not in {"quality.review", "quality.house_review"} or gate.get("required") is not True:
        raise ExecutionPlanError("execution_plan final quality gate must bind its required quality tool")
    score = gate.get("score_gte")
    if not isinstance(score, (int, float)) or not 0 <= float(score) <= 100:
        raise ExecutionPlanError("execution_plan quality score threshold is invalid")


def _validate_deliverables(value: Any, node_by_id: dict[str, dict[str, Any]]) -> None:
    if not isinstance(value, list) or not value:
        raise ExecutionPlanError("execution_plan deliverables must be a non-empty array")
    seen: set[tuple[str, str]] = set()
    for item in value:
        if not isinstance(item, dict) or set(item) != {"node_id", "output", "required"}:
            raise ExecutionPlanError("execution_plan deliverable is invalid")
        node_id = str(item.get("node_id") or "")
        output = str(item.get("output") or "")
        node = node_by_id.get(node_id)
        if not node or output not in TOOL_OUTPUTS[str(node["tool"])] or item.get("required") is not True:
            raise ExecutionPlanError(f"execution_plan deliverable is not a required declared output: {node_id}.{output}")
        seen.add((str(node["tool"]), output))
    tools = {str(node["tool"]) for node in node_by_id.values()}
    if "papercraft.house_compile" in tools:
        required = {
            ("papercraft.house_compile", "printable_pdf"),
            ("papercraft.house_compile", "instructions_pdf"),
            ("papercraft.house_compile", "atomic_steps"),
            ("quality.house_review", "quality_report"),
            ("product.package", "package"),
        }
    else:
        required = {
            ("abstract.build", "abstract_mesh"),
            ("papercraft.unfold", "layout_pdf"),
            ("manual.compile", "assembly_guide"),
            ("texture.hunyuan3d_paint", "textured_mesh"),
            ("quality.review", "quality_report"),
            ("product.package", "package"),
        }
    if not required <= seen:
        raise ExecutionPlanError("execution_plan is missing mandatory product deliverables")


def _validate_planning_report(role: str, report: Any) -> None:
    required_keys = {"summary", "decisions", "risks", "parameter_changes"}
    if not isinstance(report, dict) or set(report) != required_keys:
        raise ExecutionPlanError(f"execution_plan planning report schema is invalid: {role}")
    summary = report.get("summary")
    if not isinstance(summary, str) or not summary.strip() or summary == "REPLACE_WITH_ROLE_REPORT" or len(summary) > 1200:
        raise ExecutionPlanError(f"execution_plan planning report summary is invalid: {role}")
    for field in ("decisions", "risks"):
        values = report.get(field)
        if (
            not isinstance(values, list)
            or len(values) > 8
            or any(not isinstance(value, str) or not value.strip() or len(value) > 500 for value in values)
        ):
            raise ExecutionPlanError(f"execution_plan planning report {field} is invalid: {role}")
    changes = report.get("parameter_changes")
    if not isinstance(changes, dict) or len(json.dumps(changes, ensure_ascii=False)) > 1200:
        raise ExecutionPlanError(f"execution_plan planning report parameter_changes is invalid: {role}")
    for node_id, proposal in changes.items():
        if (
            not isinstance(node_id, str)
            or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", node_id)
            or not isinstance(proposal, dict)
            or set(proposal) - {"parameters", "reason", "evidence"}
            or not {"parameters", "reason"} <= set(proposal)
            or not isinstance(proposal.get("parameters"), dict)
            or not proposal["parameters"]
            or len(proposal["parameters"]) > 8
            or not isinstance(proposal.get("reason"), str)
            or not proposal["reason"].strip()
            or len(proposal["reason"]) > 500
        ):
            raise ExecutionPlanError(f"execution_plan planning parameter proposal is invalid: {role}.{node_id}")
        evidence = proposal.get("evidence", [])
        if (
            not isinstance(evidence, list)
            or len(evidence) > 4
            or any(not isinstance(item, str) or not item.strip() or len(item) > 240 for item in evidence)
        ):
            raise ExecutionPlanError(f"execution_plan planning parameter evidence is invalid: {role}.{node_id}")
    if len(json.dumps(report, ensure_ascii=False)) > 4000:
        raise ExecutionPlanError(f"execution_plan planning report is too large: {role}")
