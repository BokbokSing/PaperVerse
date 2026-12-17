from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Settings
from .subject_mask_adapter import selected_subject_mask_candidate, write_subject_mask_adapter_report
from .subject_selection_agent import decide_subject_selection


class SegmentationError(RuntimeError):
    pass


@dataclass
class SubjectSegmenter:
    settings: Settings
    rembg_bin: Path = Path(".venv-sf3d/bin/rembg")

    def segment(self, image_path: Path, job_dir: Path, intended_subject: str = "") -> dict[str, Any]:
        reports = job_dir / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        cutout = reports / "source_subject_cutout.png"
        mask = reports / "source_subject_mask.png"
        full_cutout = reports / "source_foreground_cutout.png"
        full_mask = reports / "source_foreground_mask.png"
        component_report = reports / "subject_component_report.json"
        selection_report = reports / "subject_selection_agent_report.json"
        applied_report = reports / "subject_selection_applied_report.json"
        bbox_path = reports / "subject_bbox.json"
        if not self.rembg_bin.exists():
            raise SegmentationError(
                "rembg CLI is not installed. Run: .venv-sf3d/bin/pip install 'rembg[cli]'"
            )
        cutout_cmd = [str(self.rembg_bin), "i", str(image_path), str(cutout)]
        mask_cmd = [str(self.rembg_bin), "i", "-om", str(image_path), str(mask)]
        cutout_proc = subprocess.run(cutout_cmd, text=True, capture_output=True, timeout=300)
        if cutout_proc.returncode != 0:
            raise SegmentationError(_format_failure("rembg cutout failed", cutout_cmd, cutout_proc))
        mask_proc = subprocess.run(mask_cmd, text=True, capture_output=True, timeout=300)
        if mask_proc.returncode != 0:
            raise SegmentationError(_format_failure("rembg mask failed", mask_cmd, mask_proc))
        if not cutout.exists() or not mask.exists():
            raise SegmentationError("rembg did not create required cutout and mask files")
        shutil.copyfile(cutout, full_cutout)
        shutil.copyfile(mask, full_mask)
        selector = _component_selector_cmd(self.rembg_bin, image_path, mask, cutout, component_report, bbox_path)
        selector_proc = subprocess.run(selector, text=True, capture_output=True, timeout=300)
        if selector_proc.returncode != 0:
            raise SegmentationError(_format_failure("single-subject component selection failed", selector, selector_proc))
        component = _read_json(component_report)
        selection = decide_subject_selection(self.settings, image_path, component, intended_subject=intended_subject)
        selection_report.write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
        applied_selection: dict[str, Any] = {}
        adapter_applied_selection: dict[str, Any] = {}
        mask_adapter_report = write_subject_mask_adapter_report(
            self.settings,
            image_path,
            reports,
            component,
            intended_subject=intended_subject,
            selection=selection,
        )
        selected_mask_candidate = selected_subject_mask_candidate(mask_adapter_report)
        if selected_mask_candidate:
            selected_candidate_path = reports / "subject_mask_adapter_selected_candidate.json"
            selected_candidate_path.write_text(json.dumps(selected_mask_candidate, ensure_ascii=False, indent=2), encoding="utf-8")
            adapter_applied_report = reports / "subject_mask_adapter_applied_report.json"
            applier = _subject_mask_candidate_applier_cmd(
                self.rembg_bin,
                image_path,
                selected_candidate_path,
                mask,
                cutout,
                bbox_path,
                adapter_applied_report,
            )
            apply_proc = subprocess.run(applier, text=True, capture_output=True, timeout=300)
            if apply_proc.returncode != 0:
                raise SegmentationError(_format_failure("SAM2 subject mask application failed", applier, apply_proc))
            adapter_applied_selection = _read_json(adapter_applied_report)
            component = _read_json(component_report)
            selection = {
                **selection,
                "recommended_action": "use_sam2_mask",
                "needs_user_selection": False,
                "sam2_candidate_id": selected_mask_candidate.get("candidate_id"),
                "sam2_single_subject_score": selected_mask_candidate.get("single_subject_score"),
                "sam2_completeness_score": selected_mask_candidate.get("completeness_score"),
            }
        if selection.get("needs_user_selection") or selection.get("recommended_action") in {"manual_select", "reject"}:
            raise SegmentationError(
                "subject selection requires user action before image-to-3D\n"
                f"reason: {selection.get('reason')}\n"
                f"subject_count_type: {selection.get('subject_count_type')}\n"
                f"report: {selection_report}"
            )
        if not selected_mask_candidate and selection.get("recommended_action") in {"use_component", "use_bbox_crop"}:
            applier = _subject_selection_applier_cmd(self.rembg_bin, image_path, full_mask, mask, cutout, component_report, selection_report, bbox_path, applied_report)
            apply_proc = subprocess.run(applier, text=True, capture_output=True, timeout=300)
            if apply_proc.returncode != 0:
                raise SegmentationError(_format_failure("AI subject selection application failed", applier, apply_proc))
            applied_selection = _read_json(applied_report)
            component = _read_json(component_report)
        report = {
            "stage": "subject_segmentation",
            "method": "rembg_cli_u2net_then_ai_subject_selection",
            "status": "succeeded",
            "tools": {
                "rembg_bin": str(self.rembg_bin),
                "sam2_available": bool(self.settings.sam2_home and Path(self.settings.sam2_home).exists()),
                "grounded_sam2_available": False,
                "subject_selection_agent": selection.get("agent_model") or selection.get("decision_source"),
            },
            "outputs": {
                "foreground_cutout": "reports/source_foreground_cutout.png",
                "foreground_mask": "reports/source_foreground_mask.png",
                "cutout": "reports/source_subject_cutout.png",
                "mask": "reports/source_subject_mask.png",
                "component_report": "reports/subject_component_report.json",
                "selection_agent_report": "reports/subject_selection_agent_report.json",
                "selection_applied_report": "reports/subject_selection_applied_report.json" if applied_selection else "",
                "subject_mask_adapter_report": "reports/subject_mask_adapter_report.json",
                "subject_mask_adapter_output": "reports/subject_mask_adapter_output.json" if selected_mask_candidate else "",
                "subject_mask_adapter_applied_report": "reports/subject_mask_adapter_applied_report.json" if adapter_applied_selection else "",
            },
            "qa": {
                "single_subject_assumption": selection.get("subject_count_type") == "single_subject" or bool(selected_mask_candidate),
                "subject_count_type": selection.get("subject_count_type"),
                "single_subject_score": selection.get("single_subject_score"),
                "completeness_score": selection.get("completeness_score"),
                "sam2_selected_candidate": selected_mask_candidate.get("candidate_id") if selected_mask_candidate else "",
                "sam2_single_subject_score": selected_mask_candidate.get("single_subject_score") if selected_mask_candidate else 0.0,
                "sam2_completeness_score": selected_mask_candidate.get("completeness_score") if selected_mask_candidate else 0.0,
                "sam2_detail_preservation_risk": selected_mask_candidate.get("detail_preservation_risk") if selected_mask_candidate else 0.0,
                "subject_mask_adapter_status": mask_adapter_report.get("status"),
                "needs_user_selection": selection.get("needs_user_selection"),
                "recommended_action": selection.get("recommended_action"),
                "component_count": component.get("component_count"),
                "candidate_count": component.get("candidate_count"),
                "selected_component": component.get("selected_component"),
                "selected_subject_label": selection.get("selected_subject_label"),
                "risk_flags": selection.get("risk_flags", []),
                "notes": [
                    "V1 uses rembg mask candidates plus GPT-5.5 subject-selection QA and local SAM2 multi-call mask candidates when configured.",
                    "Grounded-SAM2 text grounding remains diagnostic until installed; local SAM2 box/point prompts are product evidence only when selected candidate scores pass the gate.",
                ],
            },
        }
        (reports / "subject_segmentation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report


def _component_selector_cmd(rembg_bin: Path, image_path: Path, mask: Path, cutout: Path, report: Path, bbox: Path) -> list[str]:
    python_bin = rembg_bin.parent / "python"
    if not python_bin.exists():
        raise SegmentationError(f"component selector requires Pillow in the rembg venv, but Python is missing: {python_bin}")
    root = Path(__file__).resolve().parents[2]
    script = root / "scripts" / "select_subject_component.py"
    if not script.exists():
        raise SegmentationError(f"component selector script is missing: {script}")
    return [
        str(python_bin),
        str(script),
        "--source",
        str(image_path),
        "--mask",
        str(mask),
        "--cutout",
        str(cutout),
        "--report",
        str(report),
        "--bbox",
        str(bbox),
    ]


def _subject_selection_applier_cmd(
    rembg_bin: Path,
    image_path: Path,
    input_mask: Path,
    output_mask: Path,
    cutout: Path,
    component_report: Path,
    selection_report: Path,
    bbox: Path,
    output_report: Path,
) -> list[str]:
    python_bin = rembg_bin.parent / "python"
    if not python_bin.exists():
        raise SegmentationError(f"subject selection applier requires Pillow in the rembg venv, but Python is missing: {python_bin}")
    root = Path(__file__).resolve().parents[2]
    script = root / "scripts" / "apply_subject_selection.py"
    if not script.exists():
        raise SegmentationError(f"subject selection applier script is missing: {script}")
    return [
        str(python_bin),
        str(script),
        "--source",
        str(image_path),
        "--mask",
        str(input_mask),
        "--output-mask",
        str(output_mask),
        "--cutout",
        str(cutout),
        "--component-report",
        str(component_report),
        "--selection-report",
        str(selection_report),
        "--bbox",
        str(bbox),
        "--output-report",
        str(output_report),
    ]


def _subject_mask_candidate_applier_cmd(
    rembg_bin: Path,
    image_path: Path,
    candidate_path: Path,
    output_mask: Path,
    cutout: Path,
    bbox: Path,
    output_report: Path,
) -> list[str]:
    python_bin = rembg_bin.parent / "python"
    if not python_bin.exists():
        raise SegmentationError(f"subject mask applier requires Pillow in the rembg venv, but Python is missing: {python_bin}")
    root = Path(__file__).resolve().parents[2]
    script = root / "scripts" / "apply_subject_mask_candidate.py"
    if not script.exists():
        raise SegmentationError(f"subject mask candidate applier script is missing: {script}")
    return [
        str(python_bin),
        str(script),
        "--source",
        str(image_path),
        "--candidate",
        str(candidate_path),
        "--output-mask",
        str(output_mask),
        "--cutout",
        str(cutout),
        "--bbox",
        str(bbox),
        "--output-report",
        str(output_report),
    ]


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _format_failure(message: str, cmd: list[str], proc: subprocess.CompletedProcess[str]) -> str:
    return (
        f"{message}\n"
        f"command: {' '.join(cmd)}\n"
        f"stdout:\n{proc.stdout}\n"
        f"stderr:\n{proc.stderr}"
    )
