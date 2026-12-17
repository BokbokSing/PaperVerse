from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ArtifactStore:
    root: Path

    def __post_init__(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)

    def job_dir(self, job_id: str) -> Path:
        path = self.root / job_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def path(self, job_id: str, relative: str) -> Path:
        clean = Path(relative)
        if clean.is_absolute() or ".." in clean.parts:
            raise ValueError(f"unsafe artifact path: {relative}")
        path = self.job_dir(job_id) / clean
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def write_text(self, job_id: str, relative: str, content: str) -> Path:
        path = self.path(job_id, relative)
        path.write_text(content, encoding="utf-8")
        return path

    def write_bytes(self, job_id: str, relative: str, content: bytes) -> Path:
        path = self.path(job_id, relative)
        path.write_bytes(content)
        return path

    def write_json(self, job_id: str, relative: str, content: dict) -> Path:
        return self.write_text(job_id, relative, json.dumps(content, ensure_ascii=False, indent=2))

    def list_files(self, job_id: str) -> list[dict]:
        base = self.job_dir(job_id)
        files = []
        for path in sorted(base.rglob("*")):
            if path.is_file():
                rel = path.relative_to(base).as_posix()
                files.append({"path": rel, "bytes": path.stat().st_size})
        return files

