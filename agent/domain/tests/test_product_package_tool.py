from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run_product_package_tool.py"


def test_product_package_contains_exact_real_artifacts_without_host_paths(tmp_path: Path) -> None:
    source = tmp_path / "dog front.jpg"
    model = tmp_path / "abstract_mesh.glb"
    source.write_bytes(b"real-source-image-bytes")
    model.write_bytes(b"real-glb-bytes")
    output = tmp_path / "output"

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--object-id",
            "dog sample",
            "--artifact",
            str(source),
            str(model),
            "--output-dir",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(completed.stdout)
    package = Path(result["outputs"]["package"])
    manifest = json.loads(Path(result["outputs"]["manifest"]).read_text(encoding="utf-8"))

    assert package.is_file() and package.stat().st_size > 0
    assert result["claim_level"] == "diagnostic"
    assert result["claims"]["fabrication_ready"] is False
    assert manifest["artifact_count"] == 2
    assert [entry["sha256"] for entry in manifest["entries"]] == [
        hashlib.sha256(source.read_bytes()).hexdigest(),
        hashlib.sha256(model.read_bytes()).hexdigest(),
    ]
    with zipfile.ZipFile(package) as archive:
        names = archive.namelist()
        assert names[:2] == ["product_package_manifest.json", "README.txt"]
        assert archive.read(manifest["entries"][0]["member"]) == source.read_bytes()
        assert archive.read(manifest["entries"][1]["member"]) == model.read_bytes()
        assert all(not name.startswith("/") and ".." not in Path(name).parts for name in names)
        embedded = archive.read("product_package_manifest.json").decode("utf-8")
        assert str(tmp_path) not in embedded


def test_product_package_skips_empty_command_log_but_keeps_real_deliverables(tmp_path: Path) -> None:
    command_log = tmp_path / "command.log"
    deliverable = tmp_path / "layout.pdf"
    command_log.write_bytes(b"")
    deliverable.write_bytes(b"real-pdf-bytes")

    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--object-id",
            "apple",
            "--artifact",
            str(command_log),
            str(deliverable),
            "--output-dir",
            str(tmp_path / "output"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    result = json.loads(completed.stdout)
    manifest = json.loads(Path(result["outputs"]["manifest"]).read_text(encoding="utf-8"))

    assert result["artifact_count"] == 1
    assert manifest["entries"][0]["source_name"] == "layout.pdf"
    assert manifest["skipped_entries"] == [
        {"reason": "empty_diagnostic_log", "size_bytes": 0, "source_name": "command.log"}
    ]
