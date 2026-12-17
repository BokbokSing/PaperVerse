from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from src.lowpoly_paper.assembly_constraints import apply_assembly_constraints
from src.lowpoly_paper.assembly_manual import write_assembly_plan
from src.lowpoly_paper.connectors import write_connector_plan
from src.lowpoly_paper.cut_plan import write_cut_plan
from src.lowpoly_paper.mesh import parse_obj, read_obj, sample_lowpoly_house, write_obj
from src.lowpoly_paper.pattern_generators import build_pattern_graph
from src.lowpoly_paper.pattern_primitives import primitive_graph_from_pattern_graph, recipe_from_pattern_graph
from src.lowpoly_paper.primitives import write_abstract_mesh
from src.lowpoly_paper.quality import quality_report
from src.lowpoly_paper.unfold import unfold_mesh


DOMAIN_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = DOMAIN_ROOT / "scripts"


def test_six_granular_tools_match_existing_pipeline_stages(tmp_path: Path) -> None:
    inputs = tmp_path / "inputs"
    baseline = tmp_path / "baseline"
    outputs = tmp_path / "outputs"
    inputs.mkdir()
    baseline.mkdir()
    pattern = build_pattern_graph("gore_ellipsoid")
    recipe = recipe_from_pattern_graph(pattern)
    primitive = primitive_graph_from_pattern_graph(pattern, baseline)
    primitive = apply_assembly_constraints(recipe, primitive, baseline)
    source_mesh = inputs / "source.obj"
    write_obj(parse_obj(sample_lowpoly_house()), source_mesh)
    recipe_path = _write_json(inputs / "recipe.json", recipe)
    primitive_path = _write_json(inputs / "primitive_graph.json", primitive)

    baseline_connectors = write_connector_plan(recipe, baseline, primitive)
    baseline_cut = write_cut_plan(recipe, baseline_connectors, baseline, primitive)
    baseline_obj = baseline / "abstract_mesh.obj"
    write_abstract_mesh(source_mesh, baseline_obj, baseline, primitive)
    baseline_mesh = read_obj(baseline_obj)
    baseline_unfold = unfold_mesh(baseline_mesh, paper="A4", tab_width=6.0)
    baseline_manual = write_assembly_plan(recipe, baseline_connectors, baseline_cut, baseline)
    baseline_quality = quality_report(
        baseline_mesh,
        baseline_unfold,
        recipe=recipe,
        primitive_graph=primitive,
        connector_plan=baseline_connectors,
    )

    abstract_dir = outputs / "abstract"
    _run("run_abstract_mesh_tool.py", "--source-mesh", source_mesh, "--primitive-graph", primitive_path, "--output-dir", abstract_dir)
    generated_obj = abstract_dir / "model/abstract_mesh.obj"
    assert generated_obj.read_text(encoding="utf-8") == baseline_obj.read_text(encoding="utf-8")

    connector_dir = outputs / "connector"
    _run("run_connector_tool.py", "--recipe", recipe_path, "--primitive-graph", primitive_path, "--output-dir", connector_dir)
    generated_connectors = _read_json(connector_dir / "reports/connector_plan.json")
    assert generated_connectors == baseline_connectors

    connector_path = connector_dir / "reports/connector_plan.json"
    cut_dir = outputs / "cut"
    _run("run_cutplan_tool.py", "--recipe", recipe_path, "--primitive-graph", primitive_path, "--connector-plan", connector_path, "--output-dir", cut_dir)
    generated_cut = _read_json(cut_dir / "reports/cut_plan.json")
    assert generated_cut == baseline_cut

    unfold_dir = outputs / "unfold"
    _run("run_unfold_tool.py", "--abstract-mesh", generated_obj, "--output-dir", unfold_dir, "--paper", "A4", "--tab-width-mm", "6")
    assert _read_json(unfold_dir / "reports/unfold_report.json") == baseline_unfold.stats
    for relative in ("paper/layout.svg", "paper/layout.pdf", "paper/layout.dxf"):
        assert (unfold_dir / relative).stat().st_size > 0

    manual_dir = outputs / "manual"
    _run("run_manual_compiler_tool.py", "--recipe", recipe_path, "--connector-plan", connector_path, "--cut-plan", cut_dir / "reports/cut_plan.json", "--output-dir", manual_dir)
    assert _read_json(manual_dir / "reports/assembly_plan.json") == baseline_manual
    assembly_guide = manual_dir / "reports/assembly_guide.html"
    assert assembly_guide.stat().st_size > 0
    assert "Assembly guide" in assembly_guide.read_text(encoding="utf-8")
    assembly_guide_svg = manual_dir / "reports/assembly_guide.svg"
    assert assembly_guide_svg.stat().st_size > 0
    assert "Assembly guide" in assembly_guide_svg.read_text(encoding="utf-8")

    incomplete_dir = outputs / "manual-incomplete"
    incomplete_dir.mkdir()
    incomplete = write_assembly_plan(
        recipe,
        {"connectors": [{"id": "missing-labels", "from_part": "part_000", "to_part": "part_000"}]},
        {"folds": [], "tabs": [{}]},
        incomplete_dir,
    )
    assert incomplete["connector_labels"] == []
    assert incomplete["cut_labels"] == []
    assert incomplete["status"] == "needs_review"

    quality_dir = outputs / "quality"
    _run(
        "run_quality_review_tool.py",
        "--abstract-mesh", generated_obj,
        "--recipe", recipe_path,
        "--primitive-graph", primitive_path,
        "--connector-plan", connector_path,
        "--output-dir", quality_dir,
        "--paper", "A4",
        "--tab-width-mm", "6",
    )
    assert _read_json(quality_dir / "reports/quality_report.json") == baseline_quality
    for folder, tool in (
        (abstract_dir, "abstract.build"),
        (connector_dir, "connector.solve"),
        (cut_dir, "papercraft.cutplan"),
        (unfold_dir, "papercraft.unfold"),
        (manual_dir, "manual.compile"),
        (quality_dir, "quality.review"),
    ):
        result = _read_json(folder / "tool_result.json")
        assert result["tool"] == tool
        assert result["status"] == "succeeded"
        assert result["artifacts"]


def test_quality_uses_primitive_graph_segment_provenance_when_semantic_file_is_omitted() -> None:
    mesh = parse_obj(sample_lowpoly_house())
    unfold = unfold_mesh(mesh, paper="A4", tab_width=6.0)
    nodes = []
    for index in range(4):
        segment_id = f"partseg_{index:03d}"
        nodes.append({
            "part_id": f"part_{index:03d}",
            "label": "unknown",
            "primitive": "box",
            "source_segment_id": segment_id,
            "mesh_evidence": {"kind": "mesh_part_face_set", "segment_id": segment_id, "score": 0.92},
            "parameters": {"unfold_template": "box_net"},
        })
    report = quality_report(
        mesh,
        unfold,
        recipe={"category": "geometry_measured_unknown_object", "parts": [{"id": f"part_{i:03d}"} for i in range(4)]},
        part_segments={
            "parts": [{"part_id": f"part_{i:03d}", "face_ids": [i]} for i in range(4)],
            "quality": {"can_claim_part_aware_mesh_segments": True},
        },
        primitive_graph={
            "nodes": nodes,
            "mesh_to_abstract_evidence": {"can_claim_true_3d_abstraction": True},
        },
        connector_plan={
            "connectors": [{
                "status": "bound_to_primitives",
                "from_attach_point": [0, 0, 0],
                "to_attach_point": [0, 0, 0],
            }]
        },
    )

    product = report["product_readiness"]
    assert product["segment_count"] == 4
    assert product["unique_used_segments"] == 4
    assert "semantic_degraded_single_segment" not in report["hard_failures"]


def _run(script: str, *args: object) -> None:
    command = [sys.executable, str(SCRIPTS / script), *(str(value) for value in args)]
    subprocess.run(command, cwd=DOMAIN_ROOT, check=True, capture_output=True, text=True)


def _write_json(path: Path, payload: dict) -> Path:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
