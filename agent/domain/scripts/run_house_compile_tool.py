#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.lowpoly_paper.house_v22_tools import (  # noqa: E402
    DEFAULT_KB,
    UPSTREAM_SCRIPTS,
    build_router_manifest,
    copy_stable_artifacts,
    load_json,
    make_bundle,
    report_progress,
    require_artifacts,
    sha256_file,
    stable_artifact_map,
    write_json,
    write_tool_result,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile one routed architecture image into the v22 papercraft contract.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--kb-dir", type=Path, default=DEFAULT_KB)
    parser.add_argument("--title", default="")
    args = parser.parse_args()
    try:
        output = args.output_dir.resolve()
        work = output / "work"
        upstream = work / "upstream"
        work.mkdir(parents=True, exist_ok=True)
        analysis = load_json(args.analysis)
        manifest = build_router_manifest(args.image, analysis, work / "router_manifest.json", title=args.title)
        report_progress(0.06, "compile_prepare", "Router manifest prepared", completed=1, total=5)
        command = [
            sys.executable,
            str(UPSTREAM_SCRIPTS / "architecture_strategy_router.py"),
            "--manifest",
            str(manifest),
            "--output-dir",
            str(upstream),
            "--kb-dir",
            str(args.kb_dir),
        ]
        result = subprocess.run(command, cwd=UPSTREAM_SCRIPTS.parent, text=True, capture_output=True)
        write_json(work / "router_process.json", {"returncode": result.returncode, "command": command})
        (work / "router_stdout.log").write_text(result.stdout, encoding="utf-8")
        (work / "router_stderr.log").write_text(result.stderr, encoding="utf-8")
        if result.returncode != 0:
            raise RuntimeError(f"architecture router exited {result.returncode}: {result.stderr[-1000:]}")
        report_progress(0.72, "architecture_compile", "Architecture strategy compiler completed", completed=2, total=5)

        case_dir = upstream / "house"
        artifacts = stable_artifact_map(case_dir)
        require_artifacts(artifacts, ("instructions_pdf", "atomic_steps", "sheet_to_step_manifest", "part_inventory", "interface_qa"))
        published = copy_stable_artifacts(artifacts, output)
        report_progress(0.84, "contract_publish", "Stable v22 artifacts published", completed=3, total=5)
        bundle = make_bundle(upstream, output / "house_bundle.zip")
        published["bundle"] = "house_bundle.zip"
        report_progress(0.92, "bundle", "Portable compiler bundle created", completed=4, total=5)
        compile_report = {
            "schema_version": "1.0",
            "stage": "house_v22_compile",
            "status": "passed",
            "strategy_id": analysis.get("route", {}).get("strategy_id"),
            "source_sha256": sha256_file(args.image),
            "analysis_sha256": sha256_file(args.analysis),
            "bundle_sha256": sha256_file(bundle),
            "published_artifacts": published,
        }
        write_json(output / "house_compile_manifest.json", compile_report)
        published["compile_manifest"] = "house_compile_manifest.json"
        write_tool_result(output, "papercraft.house_compile", "succeeded", published, compile_report)
        report_progress(0.97, "compile_complete", "House papercraft v22 contract complete", completed=5, total=5)
    except Exception as exc:
        print(f"papercraft.house_compile failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
