from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import Settings


class BlenderError(RuntimeError):
    pass


@dataclass
class BlenderRunner:
    settings: Settings
    script_path: Path = Path("scripts/blender_pipeline.py")
    multiview_script_path: Path = Path("scripts/blender_multiview_face_id.py")

    def process_model(self, input_path: Path, output_obj: Path, report_path: Path, target_faces: int) -> dict:
        blender = self.settings.blender_path()
        if not blender:
            raise BlenderError(f"Blender CLI not found: {self.settings.blender_bin}")
        output_obj.parent.mkdir(parents=True, exist_ok=True)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            blender,
            "--background",
            "--factory-startup",
            "--python",
            str(self.script_path),
            "--",
            "--input",
            str(input_path),
            "--output",
            str(output_obj),
            "--report",
            str(report_path),
            "--target-faces",
            str(target_faces),
        ]
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=300)
        if proc.returncode != 0:
            raise BlenderError(
                "Blender pipeline failed\n"
                f"command: {' '.join(cmd)}\n"
                f"stdout:\n{proc.stdout}\n"
                f"stderr:\n{proc.stderr}"
            )
        if not output_obj.exists():
            raise BlenderError(f"Blender did not create output OBJ: {output_obj}")
        if report_path.exists():
            return json.loads(report_path.read_text(encoding="utf-8"))
        return {"stdout": proc.stdout, "stderr": proc.stderr}

    def render_multiview_face_id(
        self,
        input_obj: Path,
        output_dir: Path,
        report_path: Path,
        *,
        view_count: int = 8,
        resolution: int = 160,
    ) -> dict:
        blender = self.settings.blender_path()
        if not blender:
            raise BlenderError(f"Blender CLI not found: {self.settings.blender_bin}")
        if not input_obj.exists():
            raise BlenderError(f"processed OBJ is missing for multiview face-id render: {input_obj}")
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            blender,
            "--background",
            "--factory-startup",
            "--python",
            str(self.multiview_script_path),
            "--",
            "--input",
            str(input_obj),
            "--output-dir",
            str(output_dir),
            "--report",
            str(report_path),
            "--views",
            str(view_count),
            "--resolution",
            str(resolution),
        ]
        proc = subprocess.run(cmd, text=True, capture_output=True, timeout=300)
        if proc.returncode != 0:
            raise BlenderError(
                "Blender multiview face-id render failed\n"
                f"command: {' '.join(cmd)}\n"
                f"stdout:\n{proc.stdout}\n"
                f"stderr:\n{proc.stderr}"
            )
        if not report_path.exists():
            raise BlenderError(f"Blender did not create multiview face-id report: {report_path}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        render_report = {
            "stage": "multiview_face_id",
            "status": "succeeded",
            "tool": "blender_cli",
            "command": cmd,
            "stdout_tail": proc.stdout[-2000:],
            "stderr_tail": proc.stderr[-2000:],
            "report": "reports/multiview_face_id.json",
            "view_count": report.get("view_count", 0),
        }
        (report_path.parent / "multiview_render_report.json").write_text(json.dumps(render_report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
