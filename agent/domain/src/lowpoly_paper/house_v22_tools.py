"""Stable ToolJob adapters for the first-party house papercraft v22 compiler."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Any, Iterable


DOMAIN_ROOT = Path(__file__).resolve().parents[2]
HOUSE_ROOT = DOMAIN_ROOT / "house_v22"
UPSTREAM_SCRIPTS = HOUSE_ROOT / "upstream" / "scripts"
DEFAULT_KB = Path(os.environ.get("LOWPOLY_HOUSE_V22_KB", "/opt/house-v22/kb"))


class HouseV22Error(RuntimeError):
    """Raised when an upstream result violates the stable provider contract."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def report_progress(value: float, stage: str, message: str, *, completed: int, total: int) -> None:
    target = os.environ.get("LOWPOLY_PROGRESS_PATH")
    if not target:
        return
    write_json(
        Path(target),
        {
            "progress": min(0.99, max(0.01, float(value))),
            "progress_detail": {
                "stage": stage,
                "message": message,
                "completed": completed,
                "total": total,
            },
        },
    )


def analyze_image(image: Path, output_dir: Path, *, title: str = "", strategy_hint: str = "") -> dict[str, Any]:
    image = image.resolve()
    if not image.is_file():
        raise HouseV22Error(f"source image does not exist: {image}")
    output_dir.mkdir(parents=True, exist_ok=True)
    report_progress(0.15, "source_validation", "Source image validated", completed=1, total=3)

    sys.path.insert(0, str(UPSTREAM_SCRIPTS))
    try:
        from architecture_strategy_router import STRATEGIES, image_features, route_case
    finally:
        if sys.path[0] == str(UPSTREAM_SCRIPTS):
            sys.path.pop(0)

    row = {
        "case_id": "house",
        "title": title or image.stem,
        "image": str(image),
        "strategy_hint": strategy_hint,
    }
    features = image_features(image)
    report_progress(0.62, "architecture_features", "Architecture image features extracted", completed=2, total=3)
    strategy_id, reasons, confidence = route_case(row, features)
    strategy = STRATEGIES.get(strategy_id)
    analysis = {
        "schema_version": "1.0",
        "kind": "lowpoly.house_v22.analysis",
        "source": {
            "name": image.name,
            "sha256": sha256_file(image),
            "width": features.get("width"),
            "height": features.get("height"),
        },
        "route": {
            "strategy_id": strategy_id,
            "strategy_label": strategy.label if strategy else "Fallback Multi-Architecture v13",
            "method_family": strategy.method_family if strategy else "generic v13 batch agent",
            "confidence": confidence,
            "reasons": reasons,
            "new_type_discovery_required": strategy_id == "multi_architecture_v13" and confidence < 0.34,
        },
        "features": features,
    }
    write_json(output_dir / "house_analysis.json", analysis)
    write_tool_result(
        output_dir,
        "architecture.house_analyze",
        "succeeded",
        {"analysis": "house_analysis.json"},
        analysis,
    )
    report_progress(0.96, "strategy_route", f"Selected {strategy_id}", completed=3, total=3)
    return analysis


def build_router_manifest(image: Path, analysis: dict[str, Any], target: Path, *, title: str = "") -> Path:
    expected_hash = str(analysis.get("source", {}).get("sha256", ""))
    actual_hash = sha256_file(image)
    if expected_hash and expected_hash != actual_hash:
        raise HouseV22Error("analysis source hash does not match compile source image")
    route = analysis.get("route", {})
    return write_json(
        target,
        {
            "cases": [
                {
                    "case_id": "house",
                    "title": title or image.stem,
                    "image": str(image.resolve()),
                    "strategy_hint": route.get("strategy_id", ""),
                }
            ]
        },
    )


def stable_artifact_map(case_dir: Path) -> dict[str, Path]:
    patterns = {
        "printable_pdf": ("*printable*.pdf", "*print_sheet*.pdf"),
        "instructions_pdf": ("v13_unified_assembly_instructions.pdf", "*assembly*.pdf", "*instruction*.pdf"),
        "model_glb": ("*.glb",),
        "atomic_steps": ("v13_atomic_steps.json",),
        "sheet_to_step_manifest": ("v13_sheet_to_step_manifest.json",),
        "part_inventory": ("v13_part_inventory.json",),
        "interface_qa": ("v13_interface_qa.json",),
        "unified_contract": ("v13_unified_output_contract.json",),
        "reassembly_video": ("v13_simulated_reassembly_video.mp4", "v13_simulated_reassembly_video.avi", "*.mp4", "*.avi"),
        "strategy_decision": ("strategy_decision.json",),
    }
    result: dict[str, Path] = {}
    for name, candidates in patterns.items():
        matches: list[Path] = []
        for pattern in candidates:
            matches.extend(path for path in case_dir.rglob(pattern) if path.is_file())
        if matches:
            result[name] = sorted(set(matches), key=lambda path: (len(path.parts), path.as_posix()))[0]
    return result


def copy_stable_artifacts(artifacts: dict[str, Path], output_dir: Path) -> dict[str, str]:
    destinations = {
        "printable_pdf": "product/printable_net.pdf",
        "instructions_pdf": "product/assembly_instructions.pdf",
        "model_glb": "model/house_proxy.glb",
        "atomic_steps": "manual/atomic_steps.json",
        "sheet_to_step_manifest": "manual/sheet_to_step_manifest.json",
        "part_inventory": "reports/part_inventory.json",
        "interface_qa": "reports/interface_qa.json",
        "unified_contract": "reports/unified_output_contract.json",
        "reassembly_video": "media/simulated_reassembly_video.mp4",
        "strategy_decision": "reports/strategy_decision.json",
    }
    published: dict[str, str] = {}
    for name, source in artifacts.items():
        relative = destinations.get(name)
        if relative is None:
            continue
        target = output_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        published[name] = relative
    return published


def make_bundle(source_dir: Path, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(source_dir.rglob("*")):
            if path.is_symlink():
                raise HouseV22Error(f"refusing to bundle symlink: {path}")
            if path.is_file():
                archive.write(path, path.relative_to(source_dir).as_posix())
    return destination


def safe_extract_bundle(bundle: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(bundle) as archive:
        for member in archive.infolist():
            member_path = (destination / member.filename).resolve()
            if root not in member_path.parents and member_path != root:
                raise HouseV22Error(f"unsafe archive member: {member.filename}")
            if member.is_dir():
                member_path.mkdir(parents=True, exist_ok=True)
                continue
            member_path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, member_path.open("wb") as target:
                shutil.copyfileobj(source, target)


def evaluate_bundle(bundle: Path, source_image: Path, output_dir: Path) -> dict[str, Any]:
    if not bundle.is_file():
        raise HouseV22Error(f"bundle does not exist: {bundle}")
    if not source_image.is_file():
        raise HouseV22Error(f"source image does not exist: {source_image}")
    extracted = output_dir / "work" / "bundle"
    safe_extract_bundle(bundle, extracted)
    report_progress(0.35, "bundle_integrity", "Compiler bundle extracted safely", completed=1, total=3)
    artifacts = stable_artifact_map(extracted)
    required = ("instructions_pdf", "atomic_steps", "sheet_to_step_manifest", "part_inventory", "interface_qa")
    missing = [name for name in required if name not in artifacts]
    interface_qa: dict[str, Any] = {}
    if "interface_qa" in artifacts:
        raw = load_json(artifacts["interface_qa"])
        interface_qa = raw if isinstance(raw, dict) else {}
    report_progress(0.68, "contract_validation", "v13 delivery contract inspected", completed=2, total=3)
    upstream_failures = _collect_failures(interface_qa)
    passed = not missing and not upstream_failures
    completeness = (len(required) - len(missing)) / len(required)
    score = round(max(0.0, min(100.0, 100.0 * completeness - 10.0 * len(upstream_failures))), 2)
    report = {
        "schema_version": "1.0",
        "stage": "house_v22_quality_review",
        "status": "passed" if passed else "failed_quality_gate",
        "score": score,
        "passes_70_target": passed and score >= 70.0,
        "source_sha256": sha256_file(source_image),
        "bundle_sha256": sha256_file(bundle),
        "required_artifacts": list(required),
        "found_artifacts": sorted(artifacts),
        "missing_artifacts": missing,
        "upstream_failures": upstream_failures,
        "upstream_interface_qa": interface_qa,
    }
    write_json(output_dir / "quality_report.json", report)
    write_tool_result(
        output_dir,
        "quality.house_review",
        "succeeded" if passed else "succeeded_diagnostic",
        {"quality_report": "quality_report.json"},
        report,
    )
    report_progress(0.96, "quality_gate", "House v22 quality gate evaluated", completed=3, total=3)
    return report


def _collect_failures(payload: Any, prefix: str = "") -> list[str]:
    failures: list[str] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            lower = str(key).lower()
            if lower in {"status", "result"} and str(value).lower() in {"failed", "fail", "error", "invalid"}:
                failures.append(f"{name}={value}")
            elif lower.startswith(("has_", "passes_", "valid_", "all_")) and value is False:
                failures.append(f"{name}=false")
            elif isinstance(value, (dict, list)):
                failures.extend(_collect_failures(value, name))
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            failures.extend(_collect_failures(value, f"{prefix}[{index}]"))
    return failures


def write_tool_result(output_dir: Path, tool: str, status: str, artifacts: dict[str, str], report: dict[str, Any]) -> None:
    write_json(
        output_dir / "tool_result.json",
        {
            "schema_version": "1.0",
            "tool": tool,
            "status": status,
            "artifacts": artifacts,
            "report": report,
        },
    )


def require_artifacts(artifacts: dict[str, Path], names: Iterable[str]) -> None:
    missing = [name for name in names if name not in artifacts]
    if missing:
        raise HouseV22Error("compiler did not produce required v13 artifacts: " + ", ".join(missing))
