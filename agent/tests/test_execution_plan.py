from __future__ import annotations

from copy import deepcopy

import pytest

from lowpoly_agent.domain_dag import planned_node_inputs, planned_node_parameters
from lowpoly_agent.execution_plan import (
    CORE_TOOLS,
    HOUSE_TOOLS,
    ExecutionPlanError,
    PLANNING_ROLES,
    apply_planning_parameter_changes,
    execution_plan_sha256,
    execution_plan_template,
    house_execution_plan_template,
    validate_execution_plan,
    manufacturing_route_plan_template,
)


def _specs(mode: str = "text") -> list[dict]:
    capture = "media.prepare_text_views" if mode == "text" else "media.prepare_views"
    return [{"name": tool, "version": "1.0.0"} for tool in (capture, *CORE_TOOLS)]


def _partfield_specs(mode: str = "text") -> list[dict]:
    return [*_specs(mode), {"name": "segment.partfield", "version": "1.0.0"}, {"name": "abstract.partfield_mc", "version": "1.0.0"}]


def _crossview_specs(mode: str = "text") -> list[dict]:
    return [*_specs(mode), {"name": "image.cross_view_cartoon_five", "version": "1.0.0"}]


def _house_specs(mode: str = "images") -> list[dict]:
    tools = list(HOUSE_TOOLS)
    if mode == "text":
        tools.insert(0, "media.prepare_text_views")
    return [{"name": tool, "version": "1.0.0"} for tool in tools]


def _house_plan(mode: str = "images") -> dict:
    plan = house_execution_plan_template(
        run_id="run_real1234",
        mode=mode,
        permitted_tool_specs=_house_specs(mode),
    )
    plan["planning_reports"] = {
        role: {
            "summary": f"{role} completed",
            "decisions": [],
            "risks": [],
            "parameter_changes": {},
        }
        for role in PLANNING_ROLES
    }
    return plan


def _plan(mode: str = "text") -> dict:
    plan = execution_plan_template(
        run_id="run_real1234",
        mode=mode,
        permitted_tool_specs=_specs(mode),
    )
    plan["planning_reports"] = {
        role: {
            "summary": f"{role} completed",
            "decisions": [],
            "risks": [],
            "parameter_changes": {},
        }
        for role in PLANNING_ROLES
    }
    return plan


def test_validated_plan_is_run_scoped_hashed_and_contains_symbolic_bindings() -> None:
    plan = validate_execution_plan(
        _plan(),
        expected_run_id="run_real1234",
        mode="text",
        permitted_tool_specs=_specs(),
    )

    assert plan["nodes"][1]["inputs"]["manifest"] == {
        "artifact": {"node_id": "capture", "output": "manifest"}
    }
    texture = next(node for node in plan["nodes"] if node["id"] == "texture")
    assert texture["inputs"]["input_glb"] == {
        "artifact": {"node_id": "abstract_build", "output": "abstract_mesh_glb"}
    }
    assert "abstract_build" in texture["depends_on"]
    assert len(execution_plan_sha256(plan)) == 64


def test_plan_rejects_unknown_parameters_and_non_upstream_artifacts() -> None:
    unknown_parameter = _plan()
    unknown_parameter["nodes"][1]["parameters"]["device"] = "cuda"
    with pytest.raises(ExecutionPlanError, match="unsupported keys"):
        validate_execution_plan(
            unknown_parameter,
            expected_run_id="run_real1234",
            mode="text",
            permitted_tool_specs=_specs(),
        )

    broken_binding = _plan()
    broken_binding["nodes"][1]["inputs"]["manifest"] = {
        "artifact": {"node_id": "quality", "output": "quality_report"}
    }
    with pytest.raises(ExecutionPlanError, match="not an upstream dependency"):
        validate_execution_plan(
            broken_binding,
            expected_run_id="run_real1234",
            mode="text",
            permitted_tool_specs=_specs(),
        )

    wrong_type = _plan()
    wrong_type["nodes"][2]["inputs"]["mesh"] = {
        "artifact": {"node_id": "capture", "output": "manifest"}
    }
    with pytest.raises(ExecutionPlanError, match="artifact type is invalid"):
        validate_execution_plan(
            wrong_type,
            expected_run_id="run_real1234",
            mode="text",
            permitted_tool_specs=_specs(),
        )


def test_plan_rejects_missing_role_report_and_mandatory_tool() -> None:
    missing_report = _plan()
    missing_report["planning_reports"]["reconstruction_specialist"]["summary"] = ""
    with pytest.raises(ExecutionPlanError, match="planning report summary is invalid"):
        validate_execution_plan(
            missing_report,
            expected_run_id="run_real1234",
            mode="text",
            permitted_tool_specs=_specs(),
        )

    missing_tool = _plan()
    missing_tool["nodes"] = [node for node in missing_tool["nodes"] if node["id"] != "texture"]
    with pytest.raises(ExecutionPlanError):
        validate_execution_plan(
            missing_tool,
            expected_run_id="run_real1234",
            mode="text",
            permitted_tool_specs=_specs(),
        )


def test_planned_bindings_resolve_exact_artifact_refs_and_server_device() -> None:
    plan = validate_execution_plan(
        _plan(),
        expected_run_id="run_real1234",
        mode="text",
        permitted_tool_specs=_specs(),
    )
    shape = next(node for node in plan["nodes"] if node["id"] == "shape")
    artifacts = [
        {
            "name": "hunyuan_mv_input_manifest.json",
            "uri": "http://gateway/capture-manifest",
            "producer": {"tool": "media.prepare_text_views"},
        }
    ]

    inputs = planned_node_inputs(
        shape,
        plan=plan,
        run_id="run_real1234",
        prompt="apple",
        source_paths=[],
        artifacts=artifacts,
    )
    parameters = planned_node_parameters(shape, execution_profile="dgx_cuda")

    assert inputs == {"object_id": "run_real1234", "manifest": "http://gateway/capture-manifest"}
    assert parameters == {"device": "cuda", "steps": 5, "octree_resolution": 256, "seed": 42}


def test_plan_hash_changes_when_safe_parameter_changes() -> None:
    first = _plan()
    second = deepcopy(first)
    second["nodes"][1]["parameters"]["steps"] = 6
    assert execution_plan_sha256(first) != execution_plan_sha256(second)


def test_agent_parameter_proposals_are_merged_with_provenance() -> None:
    plan = _plan()
    plan["planning_reports"]["fabrication_engineer"]["parameter_changes"] = {
        "connector": {
            "parameters": {"joint_type_policy": "tab_slot_lock", "assembly_clearance_mm": 0.65},
            "reason": "The assembly report identifies a reusable mechanical joint.",
            "evidence": ["Dry-fit clearance is required."],
        },
        "manual": {
            "parameters": {"instruction_granularity": "detailed"},
            "reason": "Mechanical joints require an alignment check.",
        },
    }

    merged = apply_planning_parameter_changes(plan)
    validated = validate_execution_plan(
        merged,
        expected_run_id="run_real1234",
        mode="text",
        permitted_tool_specs=_specs(),
    )

    connector = next(node for node in validated["nodes"] if node["id"] == "connector")
    assert connector["parameters"] == {
        "joint_type_policy": "tab_slot_lock",
        "assembly_clearance_mm": 0.65,
    }
    assert validated["parameter_provenance"]["connector.assembly_clearance_mm"]["proposed_by"] == "fabrication_engineer"


def test_agent_parameter_proposals_fail_closed_on_conflict_or_undeclared_key() -> None:
    conflict = _plan()
    for role, value in (("fabrication_engineer", 5.0), ("quality_reviewer", 8.0)):
        conflict["planning_reports"][role]["parameter_changes"] = {
            "cutplan": {"parameters": {"glue_tab_width_mm": value}, "reason": "Evidence-backed width."}
        }
    with pytest.raises(ExecutionPlanError, match="conflict"):
        apply_planning_parameter_changes(conflict)

    undeclared = _plan()
    undeclared["planning_reports"]["reconstruction_specialist"]["parameter_changes"] = {
        "shape": {"parameters": {"device": "cuda"}, "reason": "Attempted infrastructure override."}
    }
    with pytest.raises(ExecutionPlanError, match="undeclared"):
        apply_planning_parameter_changes(undeclared)


def test_agent_parameter_proposals_accept_unambiguous_tool_name_references() -> None:
    plan = _plan()
    plan["planning_reports"]["reconstruction_specialist"]["parameter_changes"] = {
        "abstract.plan": {
            "parameters": {"complexity_budget": 8},
            "reason": "A compact object benefits from a bounded primitive budget.",
        },
        "segment.p3sam": {
            "parameters": {"seed": 7},
            "reason": "Use a deterministic segmentation seed.",
        },
    }

    merged = apply_planning_parameter_changes(plan)
    abstract = next(node for node in merged["nodes"] if node["id"] == "abstract_plan")
    segment = next(node for node in merged["nodes"] if node["id"] == "segment")
    assert abstract["parameters"]["complexity_budget"] == 8
    assert segment["parameters"]["seed"] == 7
    assert merged["parameter_provenance"]["abstract_plan.complexity_budget"]["proposed_by"] == "reconstruction_specialist"


def test_invalid_agent_parameter_value_is_recorded_and_server_default_is_retained() -> None:
    plan = _plan()
    plan["planning_reports"]["reconstruction_specialist"]["parameter_changes"] = {
        "abstract.plan": {
            "parameters": {"complexity_budget": "low"},
            "reason": "The intent asks for a simple object.",
        }
    }

    merged = apply_planning_parameter_changes(plan)
    abstract = next(node for node in merged["nodes"] if node["id"] == "abstract_plan")
    assert abstract["parameters"]["complexity_budget"] == 12
    assert merged["planning_parameter_rejections"] == [
        {
            "role": "reconstruction_specialist",
            "node_id": "abstract_plan",
            "proposed_reference": "abstract.plan",
            "reason": "execution_plan primitive complexity_budget must be between 1 and 64",
            "action": "server_defaults_retained",
        }
    ]


def test_crossview_cartoon_lane_is_optional_and_consumes_shape_artifact() -> None:
    plan = _plan()
    shape_index = next(index for index, node in enumerate(plan["nodes"]) if node["id"] == "shape")
    plan["nodes"].insert(shape_index + 1, {
        "id": "crossview_cartoon",
        "tool": "image.cross_view_cartoon_five",
        "tool_version": "1.0.0",
        "depends_on": ["shape"],
        "inputs": {"input_glb": {"artifact": {"node_id": "shape", "output": "shape_mesh"}}},
        "parameters": {},
    })
    package = next(node for node in plan["nodes"] if node["id"] == "package")
    package["depends_on"].append("crossview_cartoon")
    package["inputs"]["artifacts"]["upstream_artifacts"]["node_ids"].append("crossview_cartoon")
    plan["deliverables"].append({"node_id": "crossview_cartoon", "output": "contact_sheet", "required": True})

    validated = validate_execution_plan(
        plan,
        expected_run_id="run_real1234",
        mode="text",
        permitted_tool_specs=_crossview_specs(),
    )
    node = next(item for item in validated["nodes"] if item["id"] == "crossview_cartoon")
    assert node["inputs"]["input_glb"]["artifact"]["node_id"] == "shape"


def test_selected_crossview_delivery_is_compiled_by_the_server_template() -> None:
    plan = manufacturing_route_plan_template(
        run_id="run_real1234",
        mode="text",
        permitted_tool_specs=_crossview_specs(),
        manufacturing_route="template",
        include_cross_view_cartoon=True,
    )
    plan["planning_reports"] = _plan()["planning_reports"]
    validated = validate_execution_plan(
        plan,
        expected_run_id="run_real1234",
        mode="text",
        permitted_tool_specs=_crossview_specs(),
        manufacturing_route="template",
    )
    crossview = next(node for node in validated["nodes"] if node["id"] == "crossview_cartoon")
    package = next(node for node in validated["nodes"] if node["id"] == "package")
    assert crossview["inputs"]["input_glb"] == {
        "artifact": {"node_id": "shape", "output": "shape_mesh"}
    }
    assert "crossview_cartoon" in package["depends_on"]
    assert {"node_id": "crossview_cartoon", "output": "contact_sheet", "required": True} in validated["deliverables"]


def test_crossview_delivery_rejects_house_and_missing_tool_permission() -> None:
    with pytest.raises(ExecutionPlanError, match="not supported for house_v22"):
        manufacturing_route_plan_template(
            run_id="run_real1234",
            mode="text",
            permitted_tool_specs=_house_specs("text"),
            manufacturing_route="house_v22",
            include_cross_view_cartoon=True,
        )
    with pytest.raises(ExecutionPlanError, match="tool is not permitted"):
        manufacturing_route_plan_template(
            run_id="run_real1234",
            mode="text",
            permitted_tool_specs=_specs(),
            manufacturing_route="template",
            include_cross_view_cartoon=True,
        )


def test_partfield_lane_is_optional_atomic_and_feeds_abstract_build() -> None:
    plan = _plan()
    nodes = plan["nodes"]
    abstract_index = next(index for index, node in enumerate(nodes) if node["id"] == "abstract_build")
    partfield_nodes = [
        {
            "id": "segment_partfield",
            "tool": "segment.partfield",
            "tool_version": "1.0.0",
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
            "tool_version": "1.0.0",
            "depends_on": ["shape", "segment_partfield"],
            "inputs": {
                "source_mesh": {"artifact": {"node_id": "shape", "output": "shape_mesh"}},
                "normalized_mesh": {"artifact": {"node_id": "segment_partfield", "output": "normalized_mesh"}},
                "labels": {"artifact": {"node_id": "segment_partfield", "output": "labels"}},
            },
            "parameters": {
                "clusters": 10, "fit_mode": "aabb", "grid_divisions": 32,
                "category": "generic", "face_resolution": 64,
                "surface_samples": 300000, "palette_size": 0,
                "up_axis": "y", "resolve_overlaps": False, "part_gap_ratio": 0.0,
            },
        },
    ]
    nodes[abstract_index:abstract_index] = partfield_nodes
    abstract = next(node for node in nodes if node["id"] == "abstract_build")
    abstract["depends_on"].append("abstract_partfield_mc")
    abstract["inputs"]["partfield_mesh"] = {
        "artifact": {"node_id": "abstract_partfield_mc", "output": "partfield_mesh"}
    }
    abstract["parameters"] = {"backend": "partfield_mc"}
    package = next(node for node in nodes if node["id"] == "package")
    package["depends_on"].extend(["segment_partfield", "abstract_partfield_mc"])
    package["inputs"]["artifacts"]["upstream_artifacts"]["node_ids"].extend(
        ["segment_partfield", "abstract_partfield_mc"]
    )

    validated = validate_execution_plan(
        plan,
        expected_run_id="run_real1234",
        mode="text",
        permitted_tool_specs=_partfield_specs(),
    )
    assert next(node for node in validated["nodes"] if node["id"] == "abstract_build")["parameters"] == {
        "backend": "partfield_mc"
    }

    incomplete = deepcopy(plan)
    incomplete["nodes"] = [node for node in incomplete["nodes"] if node["id"] != "abstract_partfield_mc"]
    incomplete_abstract = next(node for node in incomplete["nodes"] if node["id"] == "abstract_build")
    incomplete_abstract["depends_on"].remove("abstract_partfield_mc")
    incomplete_abstract["inputs"].pop("partfield_mesh")
    incomplete_abstract["parameters"] = {}
    incomplete_package = next(node for node in incomplete["nodes"] if node["id"] == "package")
    incomplete_package["depends_on"].remove("abstract_partfield_mc")
    incomplete_package["inputs"]["artifacts"]["upstream_artifacts"]["node_ids"].remove("abstract_partfield_mc")
    with pytest.raises(ExecutionPlanError, match="optional tool group is incomplete"):
        validate_execution_plan(
            incomplete,
            expected_run_id="run_real1234",
            mode="text",
            permitted_tool_specs=_partfield_specs(),
        )


def test_partfield_single_aabb_lane_skips_segmentation() -> None:
    plan = _plan()
    nodes = plan["nodes"]
    abstract_index = next(index for index, node in enumerate(nodes) if node["id"] == "abstract_build")
    single = {
        "id": "abstract_single_aabb",
        "tool": "abstract.partfield_mc",
        "tool_version": "1.0.0",
        "depends_on": ["shape"],
        "inputs": {"source_mesh": {"artifact": {"node_id": "shape", "output": "shape_mesh"}}},
        "parameters": {
            "clusters": 1, "fit_mode": "aabb", "grid_divisions": 32,
            "category": "generic", "face_resolution": 64, "surface_samples": 300000,
            "palette_size": 0, "up_axis": "y", "resolve_overlaps": False,
            "part_gap_ratio": 0.0,
        },
    }
    nodes.insert(abstract_index, single)
    abstract = next(node for node in nodes if node["id"] == "abstract_build")
    abstract["depends_on"].append("abstract_single_aabb")
    abstract["inputs"]["partfield_mesh"] = {
        "artifact": {"node_id": "abstract_single_aabb", "output": "partfield_mesh"}
    }
    abstract["parameters"] = {"backend": "partfield_mc"}
    package = next(node for node in nodes if node["id"] == "package")
    package["depends_on"].append("abstract_single_aabb")
    package["inputs"]["artifacts"]["upstream_artifacts"]["node_ids"].append("abstract_single_aabb")

    validated = validate_execution_plan(
        plan,
        expected_run_id="run_real1234",
        mode="text",
        permitted_tool_specs=_partfield_specs(),
    )
    assert "segment.partfield" not in {node["tool"] for node in validated["nodes"]}

    invalid = deepcopy(plan)
    single_node = next(node for node in invalid["nodes"] if node["id"] == "abstract_single_aabb")
    single_node["parameters"]["clusters"] = 2
    with pytest.raises(ExecutionPlanError, match="clusters=1"):
        validate_execution_plan(
            invalid,
            expected_run_id="run_real1234",
            mode="text",
            permitted_tool_specs=_partfield_specs(),
        )


@pytest.mark.parametrize("mode,expected_count", [("images", 4), ("text", 5)])
def test_house_v22_is_a_complete_alternative_tool_closure(mode: str, expected_count: int) -> None:
    plan = validate_execution_plan(
        _house_plan(mode),
        expected_run_id="run_real1234",
        mode=mode,
        permitted_tool_specs=_house_specs(mode),
    )
    assert len(plan["nodes"]) == expected_count
    assert {node["tool"] for node in plan["nodes"]} >= set(HOUSE_TOOLS)
    assert plan["quality_gates"] == [{"node_id": "house_quality", "required": True, "score_gte": 70.0}]


def test_house_v22_image_lane_uses_allowlisted_primary_source() -> None:
    plan = validate_execution_plan(
        _house_plan("images"),
        expected_run_id="run_real1234",
        mode="images",
        permitted_tool_specs=_house_specs("images"),
    )
    analyze = next(node for node in plan["nodes"] if node["id"] == "house_analyze")
    inputs = planned_node_inputs(
        analyze,
        plan=plan,
        run_id="run_real1234",
        prompt="house",
        source_paths=["/allowlisted/source.png"],
        artifacts=[],
    )
    assert inputs == {"image": "/allowlisted/source.png"}


def test_house_v22_text_lane_consumes_generated_front_artifact() -> None:
    plan = validate_execution_plan(
        _house_plan("text"),
        expected_run_id="run_real1234",
        mode="text",
        permitted_tool_specs=_house_specs("text"),
    )
    analyze = next(node for node in plan["nodes"] if node["id"] == "house_analyze")
    inputs = planned_node_inputs(
        analyze,
        plan=plan,
        run_id="run_real1234",
        prompt="a gable house",
        source_paths=[],
        artifacts=[{
            "name": "assets/run/front.png",
            "uri": "http://gateway/front",
            "producer": {"tool": "media.prepare_text_views"},
        }],
    )
    assert inputs == {"image": "http://gateway/front"}


def test_house_v22_rejects_mixed_standard_pipeline_tools() -> None:
    plan = _house_plan("images")
    standard = _plan("images")["nodes"][0]
    standard["id"] = "capture_standard"
    plan["nodes"].insert(0, standard)
    specs = [*_house_specs("images"), {"name": "media.prepare_views", "version": "1.0.0"}]
    with pytest.raises(ExecutionPlanError, match="house_v22 tool closure mismatch"):
        validate_execution_plan(
            plan,
            expected_run_id="run_real1234",
            mode="images",
            permitted_tool_specs=specs,
        )


@pytest.mark.parametrize(
    "route,specs,expected_backend,expected_tool",
    [
        ("template", _specs(), "template", None),
        ("vsa_layer_a", _specs(), "vsa_layer_a", None),
        ("partfield_mc", _partfield_specs(), "partfield_mc", "abstract.partfield_mc"),
    ],
)
def test_selected_standard_route_compiles_exact_backend(
    route: str, specs: list[dict], expected_backend: str, expected_tool: str | None
) -> None:
    plan = manufacturing_route_plan_template(
        run_id="run_real1234", mode="text", permitted_tool_specs=specs,
        manufacturing_route=route,
    )
    plan["planning_reports"] = _plan()["planning_reports"]
    validated = validate_execution_plan(
        plan, expected_run_id="run_real1234", mode="text", permitted_tool_specs=specs,
        manufacturing_route=route,
    )
    abstract = next(node for node in validated["nodes"] if node["tool"] == "abstract.build")
    assert abstract["parameters"]["backend"] == expected_backend
    if expected_tool:
        assert expected_tool in {node["tool"] for node in validated["nodes"]}


def test_selected_route_rejects_agent_route_substitution() -> None:
    vsa = manufacturing_route_plan_template(
        run_id="run_real1234", mode="text", permitted_tool_specs=_specs(),
        manufacturing_route="vsa_layer_a",
    )
    vsa["planning_reports"] = _plan()["planning_reports"]
    with pytest.raises(ExecutionPlanError, match="selected template route"):
        validate_execution_plan(
            vsa, expected_run_id="run_real1234", mode="text", permitted_tool_specs=_specs(),
            manufacturing_route="template",
        )

    house = _house_plan("text")
    with pytest.raises(ExecutionPlanError, match="selected vsa_layer_a route"):
        validate_execution_plan(
            house, expected_run_id="run_real1234", mode="text",
            permitted_tool_specs=[*_house_specs("text"), *_specs()],
            manufacturing_route="vsa_layer_a",
        )


def test_cross_view_selection_is_enforced_after_agent_planning() -> None:
    specs = [*_specs(), {"name": "image.cross_view_cartoon_five", "version": "1.0.0"}]
    selected = manufacturing_route_plan_template(
        run_id="run_real1234", mode="text", permitted_tool_specs=specs,
        manufacturing_route="template", include_cross_view_cartoon=True,
    )
    selected["planning_reports"] = _plan()["planning_reports"]
    validate_execution_plan(
        selected, expected_run_id="run_real1234", mode="text", permitted_tool_specs=specs,
        manufacturing_route="template", include_cross_view_cartoon=True,
    )

    removed = deepcopy(selected)
    removed["nodes"] = [node for node in removed["nodes"] if node["id"] != "crossview_cartoon"]
    package = next(node for node in removed["nodes"] if node["id"] == "package")
    package["depends_on"].remove("crossview_cartoon")
    package["inputs"]["artifacts"]["upstream_artifacts"]["node_ids"].remove("crossview_cartoon")
    removed["deliverables"] = [
        item for item in removed["deliverables"] if item["node_id"] != "crossview_cartoon"
    ]
    with pytest.raises(ExecutionPlanError, match="must be present"):
        validate_execution_plan(
            removed, expected_run_id="run_real1234", mode="text", permitted_tool_specs=specs,
            manufacturing_route="template", include_cross_view_cartoon=True,
        )

    with pytest.raises(ExecutionPlanError, match="must be absent"):
        validate_execution_plan(
            selected, expected_run_id="run_real1234", mode="text", permitted_tool_specs=specs,
            manufacturing_route="template", include_cross_view_cartoon=False,
        )
