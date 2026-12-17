from __future__ import annotations

from typing import Any

from .execution_plan import TOOL_OUTPUTS


CORE_TOOL_ORDER = (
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


class DomainDagInputError(ValueError):
    pass


def tool_order(mode: str) -> tuple[str, ...]:
    capture = "media.prepare_text_views" if mode == "text" else "media.prepare_views"
    return (capture, *CORE_TOOL_ORDER)


def artifact_uri(
    artifacts: list[dict[str, Any]],
    *,
    tool: str,
    suffixes: tuple[str, ...],
    required: bool = True,
) -> str | None:
    for artifact in reversed(artifacts):
        if artifact.get("superseded_by_job_id"):
            continue
        producer = artifact.get("producer") if isinstance(artifact.get("producer"), dict) else {}
        name = str(artifact.get("name") or "")
        if str(producer.get("tool") or "") == tool and any(name.endswith(suffix) for suffix in suffixes):
            uri = str(artifact.get("uri") or "")
            if uri:
                return uri
    if required:
        raise DomainDagInputError(f"{tool} did not publish required artifact: {', '.join(suffixes)}")
    return None


def node_inputs(
    tool: str,
    *,
    run_id: str,
    prompt: str,
    source_paths: list[str],
    artifacts: list[dict[str, Any]],
) -> dict[str, Any]:
    manifest = lambda: artifact_uri(
        artifacts,
        tool="media.prepare_text_views" if prompt and not source_paths else "media.prepare_views",
        suffixes=("hunyuan_mv_input_manifest.json",),
    )
    shape_mesh = lambda: artifact_uri(
        artifacts, tool="shape.hunyuan3d_2mv", suffixes=("hunyuan3d_2mv_shape.glb", ".glb")
    )
    part_segments = lambda: artifact_uri(
        artifacts, tool="segment.p3sam", suffixes=("part_segments.json",)
    )
    recipe = lambda: artifact_uri(artifacts, tool="abstract.plan", suffixes=("recipe.json",))
    primitive_graph = lambda: artifact_uri(
        artifacts, tool="abstract.plan", suffixes=("primitive_graph_assembled.json",)
    )
    abstract_mesh = lambda: artifact_uri(
        artifacts, tool="abstract.build", suffixes=("abstract_mesh.obj",)
    )
    abstract_mesh_glb = lambda: artifact_uri(
        artifacts, tool="abstract.build", suffixes=("abstract_mesh.glb",)
    )
    connector_plan = lambda: artifact_uri(
        artifacts, tool="connector.solve", suffixes=("connector_plan.json",)
    )
    cut_plan = lambda: artifact_uri(
        artifacts, tool="papercraft.cutplan", suffixes=("cut_plan.json",)
    )

    if tool == "media.prepare_text_views":
        return {"object_id": run_id, "prompt": prompt}
    if tool == "media.prepare_views":
        if not source_paths:
            raise DomainDagInputError("media.prepare_views requires at least one allowlisted source path")
        return {"object_id": run_id, "paths": source_paths}
    if tool == "shape.hunyuan3d_2mv":
        return {"object_id": run_id, "manifest": manifest()}
    if tool == "segment.p3sam":
        return {"mesh": shape_mesh()}
    if tool == "abstract.plan":
        return {"source_mesh": shape_mesh(), "part_segments": part_segments()}
    if tool == "abstract.build":
        return {"source_mesh": shape_mesh(), "primitive_graph": primitive_graph()}
    if tool == "connector.solve":
        return {"recipe": recipe(), "primitive_graph": primitive_graph()}
    if tool == "papercraft.cutplan":
        return {"recipe": recipe(), "primitive_graph": primitive_graph(), "connector_plan": connector_plan()}
    if tool == "papercraft.unfold":
        return {"abstract_mesh": abstract_mesh()}
    if tool == "manual.compile":
        return {"recipe": recipe(), "connector_plan": connector_plan(), "cut_plan": cut_plan()}
    if tool == "texture.hunyuan3d_paint":
        return {"object_id": run_id, "manifest": manifest(), "input_glb": abstract_mesh_glb()}
    if tool == "quality.review":
        inputs: dict[str, Any] = {
            "abstract_mesh": abstract_mesh(),
            "recipe": recipe(),
            "part_segments": part_segments(),
            "primitive_graph": primitive_graph(),
            "connector_plan": connector_plan(),
        }
        semantic = artifact_uri(
            artifacts, tool="abstract.plan", suffixes=("semantic_parts.json",), required=False
        )
        if semantic:
            inputs["semantic_parts"] = semantic
        return inputs
    if tool == "product.package":
        included_tools = set(CORE_TOOL_ORDER) - {"product.package"}
        excluded_names = {"command.log", "tool_result.json"}
        uris: list[str] = []
        for artifact in artifacts:
            producer = artifact.get("producer") if isinstance(artifact.get("producer"), dict) else {}
            name = str(artifact.get("name") or "").rsplit("/", 1)[-1]
            uri = str(artifact.get("uri") or "")
            if artifact.get("superseded_by_job_id"):
                continue
            if artifact.get("kind") == "log" or name in excluded_names:
                continue
            if artifact.get("size_bytes") == 0:
                continue
            if str(producer.get("tool") or "") in included_tools and uri and uri not in uris:
                uris.append(uri)
        if not uris:
            raise DomainDagInputError("product.package has no upstream product artifacts")
        return {"object_id": run_id, "artifacts": uris[-64:]}
    raise DomainDagInputError(f"unsupported deterministic DAG tool: {tool}")


def node_parameters(tool: str, *, execution_profile: str) -> dict[str, Any]:
    device = "cuda" if execution_profile == "dgx_cuda" else "mps"
    if tool in {"media.prepare_text_views", "media.prepare_views", "texture.hunyuan3d_paint"}:
        return {"device": device}
    if tool == "shape.hunyuan3d_2mv":
        return {"device": device, "steps": 5, "octree_resolution": 256, "seed": 42}
    if tool == "segment.p3sam":
        return {"device": device, "seed": 42}
    if tool == "segment.partfield":
        return {
            "clusters": 10,
            "clustering": "agglo",
            "adjacency": "mst",
            "n_point_per_face": 200,
            "n_sample_each": 3000,
            "preprocess_mesh": False,
            "up_axis": "y",
            "force": False,
        }
    if tool == "abstract.partfield_mc":
        return {
            "clusters": 10,
            "fit_mode": "aabb",
            "grid_divisions": 32,
            "category": "generic",
            "face_resolution": 64,
            "surface_samples": 300000,
            "palette_size": 0,
            "up_axis": "y",
            "resolve_overlaps": False,
            "part_gap_ratio": 0.0,
        }
    if tool in {"papercraft.unfold", "quality.review"}:
        return {"paper": "A4", "tab_width_mm": 6.0}
    return {}


def planned_node_inputs(
    node: dict[str, Any],
    *,
    plan: dict[str, Any],
    run_id: str,
    prompt: str,
    source_paths: list[str],
    artifacts: list[dict[str, Any]],
) -> dict[str, Any]:
    node_by_id = {str(item["id"]): item for item in plan.get("nodes") or []}
    resolved: dict[str, Any] = {}
    for input_name, binding in (node.get("inputs") or {}).items():
        if "context" in binding:
            context = str(binding["context"])
            if context == "run_id":
                resolved[input_name] = run_id
            elif context == "prompt":
                resolved[input_name] = prompt
            elif context == "source_paths":
                if not source_paths:
                    raise DomainDagInputError("planned media.prepare_views requires at least one allowlisted source path")
                resolved[input_name] = source_paths
            elif context == "primary_source_path":
                if not source_paths:
                    raise DomainDagInputError("planned house_v22 node requires an allowlisted source image")
                resolved[input_name] = source_paths[0]
            else:
                raise DomainDagInputError(f"unsupported planned context binding: {context}")
            continue
        if "artifact" in binding:
            reference = binding["artifact"]
            source_node = node_by_id[str(reference["node_id"])]
            source_tool = str(source_node["tool"])
            output = str(reference["output"])
            resolved[input_name] = artifact_uri(
                artifacts,
                tool=source_tool,
                suffixes=TOOL_OUTPUTS[source_tool][output],
            )
            continue
        if "upstream_artifacts" in binding:
            selector = binding["upstream_artifacts"]
            selected_tools = {
                str(node_by_id[str(node_id)]["tool"])
                for node_id in selector["node_ids"]
            }
            maximum = int(selector["max_items"])
            uris: list[str] = []
            for artifact in artifacts:
                producer = artifact.get("producer") if isinstance(artifact.get("producer"), dict) else {}
                name = str(artifact.get("name") or "").rsplit("/", 1)[-1]
                uri = str(artifact.get("uri") or "")
                if artifact.get("superseded_by_job_id"):
                    continue
                if artifact.get("kind") == "log" or name in {"command.log", "tool_result.json"}:
                    continue
                if artifact.get("size_bytes") == 0:
                    continue
                if str(producer.get("tool") or "") in selected_tools and uri and uri not in uris:
                    uris.append(uri)
            if not uris:
                raise DomainDagInputError("planned product.package has no upstream product artifacts")
            resolved[input_name] = uris[-maximum:]
            continue
        raise DomainDagInputError(f"unsupported planned binding for {node.get('id')}.{input_name}")
    return resolved


def planned_node_parameters(node: dict[str, Any], *, execution_profile: str) -> dict[str, Any]:
    parameters = node_parameters(str(node["tool"]), execution_profile=execution_profile)
    parameters.update(dict(node.get("parameters") or {}))
    return parameters
