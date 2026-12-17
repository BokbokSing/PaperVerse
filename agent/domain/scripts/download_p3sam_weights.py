#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Download explicit P3-SAM and Sonata checkpoints for the Mac port.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "vendor" / "hunyuan3d_models" / "Hunyuan3D-Part",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=ROOT / "artifacts" / "hunyuan3d_part" / "downloads" / "p3sam_weights_download_report.json",
    )
    args = parser.parse_args()
    try:
        from huggingface_hub import HfApi, hf_hub_download, hf_hub_url
    except ImportError as exc:
        raise SystemExit("huggingface_hub is required; install the p3sam-mac optional dependency") from exc

    requests = [
        ("tencent/Hunyuan3D-Part", "p3sam/p3sam.safetensors", args.output_root),
        ("facebook/sonata", "sonata.pth", args.output_root / "sonata"),
    ]
    api = HfApi()
    revisions = {repo_id: str(api.model_info(repo_id).sha) for repo_id, _, _ in requests}
    files = []
    for repo_id, filename, local_dir in requests:
        local_dir.mkdir(parents=True, exist_ok=True)
        downloaded = Path(hf_hub_download(repo_id=repo_id, filename=filename, local_dir=local_dir))
        files.append({
            "repo_id": repo_id,
            "filename": filename,
            "revision": revisions[repo_id],
            "source_url": hf_hub_url(repo_id, filename, revision=revisions[repo_id]),
            "path": str(downloaded.resolve()),
            "bytes": downloaded.stat().st_size,
            "sha256": sha256(downloaded),
        })
    report = {
        "schema_version": "v1.10",
        "stage": "p3sam_weights_download",
        "status": "passed",
        "files": files,
        "hidden_downloads_allowed": False,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "passed", "report": str(args.report.resolve())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
