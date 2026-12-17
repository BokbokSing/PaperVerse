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
DEFAULT_LOCAL_DIR = ROOT / "vendor" / "hunyuan3d_models" / "Hunyuan3D-2mv"
DEFAULT_REPORT = ROOT / "artifacts" / "hunyuan3d_2mv" / "downloads" / "hunyuan3d_2mv_weights_download_report.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Explicitly download Hunyuan3D-2mv shape weights for local inference.")
    parser.add_argument("--repo-id", default="tencent/Hunyuan3D-2mv", help="Hugging Face repo id.")
    parser.add_argument("--subfolder", default="hunyuan3d-dit-v2-mv-turbo", help="Shape model subfolder to download.")
    parser.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_DIR, help="Local model root; subfolder is stored inside it.")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="JSON report path.")
    parser.add_argument("--method", choices=["snapshot", "direct"], default="snapshot", help="Download method. direct streams exact resolve URLs with byte progress.")
    parser.add_argument("--max-workers", type=int, default=4, help="Hugging Face download worker count.")
    parser.add_argument("--include-ckpt", action="store_true", help="Also download model.fp16.ckpt. Default keeps only files required by use_safetensors=True inference.")
    parser.add_argument("--force-download", action="store_true", help="Force redownload even when cached.")
    parser.add_argument("--dry-run", action="store_true", help="Only resolve downloadable files; do not download content.")
    args = parser.parse_args(argv)

    started = time.time()
    local_dir = args.local_dir.resolve()
    model_subdir = local_dir / args.subfolder
    token = _hf_token()
    allow_patterns = _allow_patterns(args.subfolder, args.include_ckpt)
    report: dict[str, Any] = {
        "schema_version": "v1",
        "stage": "hunyuan3d_2mv_weights_download",
        "status": "started",
        "repo_id": args.repo_id,
        "subfolder": args.subfolder,
        "local_dir": _display_path(local_dir),
        "model_subdir": _display_path(model_subdir),
        "report": _display_path(args.report),
        "token_visible_to_process": bool(token),
        "dry_run": bool(args.dry_run),
        "force_download": bool(args.force_download),
        "method": args.method,
        "allow_patterns": allow_patterns,
    }
    _write_json(args.report, report)

    try:
        local_dir.mkdir(parents=True, exist_ok=True)
        if args.method == "direct":
            result = _direct_download_files(args.repo_id, args.subfolder, local_dir, token, args.include_ckpt, args.force_download, args.dry_run)
        else:
            from huggingface_hub import snapshot_download

            result = snapshot_download(
                repo_id=args.repo_id,
                allow_patterns=allow_patterns,
                local_dir=local_dir,
                token=token,
                max_workers=args.max_workers,
                force_download=args.force_download,
                dry_run=args.dry_run,
            )
        files = _downloaded_files(model_subdir)
        required = {
            "config.yaml": model_subdir / "config.yaml",
            "model.fp16.safetensors": model_subdir / "model.fp16.safetensors",
        }
        missing_required = [name for name, path in required.items() if not path.exists()]
        status = "dry_run_succeeded" if args.dry_run else "succeeded"
        if missing_required and not args.dry_run:
            status = "failed"
        report.update({
            "status": status,
            "elapsed_seconds": round(time.time() - started, 3),
            "snapshot_result": _stringify_snapshot_result(result),
            "files": files,
            "file_count": len(files),
            "missing_required": missing_required,
            "local_model_argument": str(local_dir),
            "recommended_inference_command": (
                ".venv-sf3d/bin/python scripts/run_hunyuan3d_2mv_shape.py "
                "--object-id user_toy_pineapple_character "
                f"--model {local_dir} "
                f"--subfolder {args.subfolder}"
            ),
        })
        if missing_required and not args.dry_run:
            report["error"] = f"download completed but required model files are missing: {missing_required}"
            report["recommended_action"] = "Inspect Hugging Face repo structure or rerun with --force-download."
            _write_json(args.report, report)
            print(json.dumps({"status": "failed", "missing_required": missing_required, "report": _display_path(args.report)}, ensure_ascii=False), file=sys.stderr)
            return 1
        _write_json(args.report, report)
        print(json.dumps({"status": status, "model_subdir": _display_path(model_subdir), "files": len(files), "report": _display_path(args.report)}, ensure_ascii=False))
        return 0
    except Exception as exc:
        report.update({
            "status": "failed",
            "elapsed_seconds": round(time.time() - started, 3),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
            "recommended_action": _recommended_action(str(exc)),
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


def _allow_patterns(subfolder: str, include_ckpt: bool) -> list[str]:
    patterns = [
        f"{subfolder}/config.yaml",
        f"{subfolder}/model.fp16.safetensors",
    ]
    if include_ckpt:
        patterns.append(f"{subfolder}/model.fp16.ckpt")
    return patterns


def _direct_download_files(
    repo_id: str,
    subfolder: str,
    local_dir: Path,
    token: str | None,
    include_ckpt: bool,
    force_download: bool,
    dry_run: bool,
) -> list[dict[str, Any]]:
    files = ["config.yaml", "model.fp16.safetensors"]
    if include_ckpt:
        files.append("model.fp16.ckpt")
    results = []
    for filename in files:
        rel_path = f"{subfolder}/{filename}"
        target = local_dir / rel_path
        url = f"https://huggingface.co/{repo_id}/resolve/main/{rel_path}"
        if dry_run:
            results.append({"file": rel_path, "url": url, "status": "dry_run"})
            continue
        results.append(_stream_url(url, target, token, force_download))
    return results


def _stream_url(url: str, target: Path, token: str | None, force_download: bool) -> dict[str, Any]:
    import requests

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0 and not force_download:
        return {
            "file": _display_path(target),
            "url": url,
            "status": "already_exists",
            "bytes": int(target.stat().st_size),
        }
    part = target.with_suffix(target.suffix + ".part")
    if force_download and part.exists():
        part.unlink()
    resume_from = part.stat().st_size if part.exists() else 0
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if resume_from:
        headers["Range"] = f"bytes={resume_from}-"
    with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
        if response.status_code == 416 and part.exists():
            part.replace(target)
            return {
                "file": _display_path(target),
                "url": url,
                "status": "completed_from_partial",
                "bytes": int(target.stat().st_size),
            }
        response.raise_for_status()
        mode = "ab" if resume_from and response.status_code == 206 else "wb"
        if mode == "wb":
            resume_from = 0
        total_header = response.headers.get("content-length")
        expected_total = int(total_header) + resume_from if total_header and total_header.isdigit() else None
        downloaded = resume_from
        next_log = downloaded + 64 * 1024 * 1024
        with part.open(mode + "") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                downloaded += len(chunk)
                if downloaded >= next_log:
                    print(json.dumps({
                        "status": "downloading",
                        "file": _display_path(target),
                        "downloaded_mb": round(downloaded / 1024 / 1024, 1),
                        "expected_mb": round(expected_total / 1024 / 1024, 1) if expected_total else None,
                    }, ensure_ascii=False), flush=True)
                    next_log = downloaded + 64 * 1024 * 1024
    part.replace(target)
    return {
        "file": _display_path(target),
        "url": url,
        "status": "downloaded",
        "bytes": int(target.stat().st_size),
    }


def _downloaded_files(model_subdir: Path) -> list[dict[str, Any]]:
    if not model_subdir.exists():
        return []
    files = []
    for path in sorted(p for p in model_subdir.rglob("*") if p.is_file()):
        files.append({
            "path": _display_path(path),
            "bytes": int(path.stat().st_size),
        })
    return files


def _stringify_snapshot_result(value: Any) -> Any:
    if isinstance(value, list):
        return [str(item) for item in value]
    return str(value)


def _recommended_action(error: str) -> str:
    lower = error.lower()
    if "401" in lower or "403" in lower or "token" in lower or "gated" in lower:
        return "Expose a valid Hugging Face token to this process using HF_TOKEN or login with huggingface-cli, then rerun."
    if "connection" in lower or "timeout" in lower or "name resolution" in lower or "ssl" in lower:
        return "Check network access and rerun the explicit downloader; no inference can run until weights exist locally."
    return "Inspect the download traceback and verify the model repo/subfolder names."


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
