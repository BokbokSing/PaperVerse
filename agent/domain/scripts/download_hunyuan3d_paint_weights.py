#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LOCAL_DIR = ROOT / "vendor" / "hunyuan3d_models" / "Hunyuan3D-2"
DEFAULT_REPORT = ROOT / "artifacts" / "hunyuan3d_paint" / "downloads" / "hunyuan3d_paint_weights_download_report.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Explicitly download Hunyuan3D-Paint model folders for hybrid texture experiments.")
    parser.add_argument("--repo-id", default="tencent/Hunyuan3D-2", help="Hugging Face repo id.")
    parser.add_argument("--paint-subfolder", default="hunyuan3d-paint-v2-0-turbo", help="Paint model subfolder.")
    parser.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_DIR, help="Local Hunyuan3D-2 model root.")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="Download report path.")
    parser.add_argument("--max-workers", type=int, default=4, help="Hugging Face download worker count.")
    parser.add_argument("--force-download", action="store_true", help="Force redownload even when cached.")
    parser.add_argument("--dry-run", action="store_true", help="Resolve files without downloading content.")
    args = parser.parse_args(argv)

    started = time.time()
    local_dir = args.local_dir.resolve()
    allow_patterns = ["hunyuan3d-delight-v2-0/*", f"{args.paint_subfolder}/*"]
    report: dict[str, Any] = {
        "schema_version": "v1",
        "stage": "hunyuan3d_paint_weights_download",
        "status": "started",
        "repo_id": args.repo_id,
        "paint_subfolder": args.paint_subfolder,
        "local_dir": _display_path(local_dir),
        "allow_patterns": allow_patterns,
        "token_visible_to_process": bool(_hf_token()),
        "dry_run": bool(args.dry_run),
        "force_download": bool(args.force_download),
    }
    _write_json(args.report, report)
    try:
        from huggingface_hub import snapshot_download

        local_dir.mkdir(parents=True, exist_ok=True)
        result = snapshot_download(
            repo_id=args.repo_id,
            allow_patterns=allow_patterns,
            local_dir=local_dir,
            token=_hf_token(),
            max_workers=args.max_workers,
            force_download=args.force_download,
            dry_run=args.dry_run,
        )
        files = _downloaded_files(local_dir)
        missing_required = []
        for relative in ["hunyuan3d-delight-v2-0", args.paint_subfolder]:
            if not (local_dir / relative).exists() and not args.dry_run:
                missing_required.append(relative)
        status = "dry_run_succeeded" if args.dry_run else "succeeded"
        if missing_required and not args.dry_run:
            status = "failed"
        report.update({
            "status": status,
            "elapsed_seconds": round(time.time() - started, 3),
            "snapshot_result": str(result),
            "file_count": len(files),
            "files": files,
            "missing_required": missing_required,
            "recommended_hybrid_command": (
                ".venv-sf3d/bin/python scripts/run_hunyuan_paint_hybrid_texture.py "
                "--object-id user_toy_pineapple_character "
                f"--paint-model-root {local_dir}"
            ),
        })
        if missing_required and not args.dry_run:
            report["error"] = f"download completed but required model folders are missing: {missing_required}"
            _write_json(args.report, report)
            print(json.dumps({"status": "failed", "missing_required": missing_required, "report": _display_path(args.report)}, ensure_ascii=False), file=sys.stderr)
            return 1
        _write_json(args.report, report)
        print(json.dumps({"status": status, "local_dir": _display_path(local_dir), "files": len(files), "report": _display_path(args.report)}, ensure_ascii=False))
        return 0
    except Exception as exc:
        report.update({
            "status": "failed",
            "elapsed_seconds": round(time.time() - started, 3),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        })
        _write_json(args.report, report)
        print(json.dumps({"status": "failed", "error": report["error"], "report": _display_path(args.report)}, ensure_ascii=False), file=sys.stderr)
        return 1


def _hf_token() -> str | None:
    for name in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(name)
        if value:
            return value
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.exists():
        value = token_file.read_text(encoding="utf-8").strip()
        return value or None
    return None


def _downloaded_files(root: Path) -> list[dict[str, Any]]:
    if not root.exists():
        return []
    return [
        {"path": _display_path(path), "bytes": int(path.stat().st_size)}
        for path in sorted(root.rglob("*"))
        if path.is_file() and ".cache" not in path.parts
    ]


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
