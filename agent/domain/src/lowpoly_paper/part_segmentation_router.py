from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from .p3sam_mac import run_p3sam_mac


def run_part_segmentation_provider(
    *,
    provider: str,
    input_mesh: Path,
    output_dir: Path,
    preferred_device: str,
    run_samesh: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    if provider not in {"auto", "p3sam_mps", "samesh_mps", "dual"}:
        raise ValueError(f"unsupported part segmentation provider: {provider}")
    output_dir.mkdir(parents=True, exist_ok=True)
    p3_dir = output_dir / "p3sam_mps"
    evidence: dict[str, Any] = {}

    if provider in {"p3sam_mps", "dual"}:
        evidence["p3sam_mps"] = run_p3sam_mac(
            input_mesh,
            output_dir=p3_dir,
            preferred_device=preferred_device,
            execute_full_automatic_masks=True,
        )
    elif provider == "auto":
        existing_report = p3_dir / "p3sam_mac_port_report.json"
        if existing_report.is_file():
            evidence["p3sam_mps"] = json.loads(existing_report.read_text(encoding="utf-8"))

    p3_segments = p3_dir / "part_segments_p3sam.json"
    p3_gate = p3_dir / "p3sam_mac_quality_gate.json"
    p3_passed = False
    if p3_segments.is_file() and p3_gate.is_file():
        gate = json.loads(p3_gate.read_text(encoding="utf-8"))
        p3_passed = bool(gate.get("claims", {}).get("can_claim_p3sam_mac_full_inference", False))

    if provider in {"samesh_mps", "dual"} or not p3_passed:
        evidence["samesh_mps"] = run_samesh()

    if p3_passed:
        selected_provider = "p3sam_mps"
        selected_path = p3_segments
    else:
        selected_provider = "samesh_mps"
        selected_path = output_dir / "part_segments.json"
    if not selected_path.is_file():
        raise RuntimeError(f"selected part-segmentation artifact is missing: {selected_path}")

    selected = json.loads(selected_path.read_text(encoding="utf-8"))
    if selected_provider == "p3sam_mps":
        selected["selection"] = {
            "provider": selected_provider,
            "reason": "strict_p3sam_mac_execution_gate_passed",
            "samesh_evidence_preserved": "samesh_mps" in evidence,
        }
        (output_dir / "part_segments.json").write_text(
            json.dumps(selected, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    router_report = {
        "schema_version": "v1.10",
        "stage": "part_segmentation_router",
        "requested_provider": provider,
        "selected_provider": selected_provider,
        "p3sam_strict_gate_passed": p3_passed,
        "providers_executed": sorted(evidence),
        "selected_part_segments": str((output_dir / "part_segments.json").resolve()),
        "claim_boundary": (
            "A failed P3-SAM attempt remains separate evidence and is never relabelled as a successful P3-SAM result."
        ),
    }
    (output_dir / "part_segmentation_router_report.json").write_text(
        json.dumps(router_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return router_report

