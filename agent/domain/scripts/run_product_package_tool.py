#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path


MAX_ARTIFACTS = 64
ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Package explicit real product artifacts into an auditable ZIP.")
    parser.add_argument("--object-id", required=True)
    parser.add_argument("--artifact", nargs="+", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--deliverable-profile", choices=("core", "full", "audit"), default="full")
    args = parser.parse_args()

    result = build_product_package(
        object_id=args.object_id,
        artifact_paths=[Path(value) for value in args.artifact],
        output_dir=Path(args.output_dir),
        deliverable_profile=args.deliverable_profile,
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0


def build_product_package(
    *,
    object_id: str,
    artifact_paths: list[Path],
    output_dir: Path,
    deliverable_profile: str = "full",
) -> dict[str, object]:
    if not artifact_paths:
        raise ValueError("at least one artifact is required")
    if len(artifact_paths) > MAX_ARTIFACTS:
        raise ValueError(f"artifact count exceeds {MAX_ARTIFACTS}")

    output_dir = output_dir.expanduser().resolve()
    package_dir = output_dir / "package"
    reports_dir = output_dir / "reports"
    package_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    safe_object_id = _safe_name(object_id, fallback="object")
    package_path = package_dir / f"{safe_object_id}_papercraft_product.zip"
    manifest_path = reports_dir / "product_package_manifest.json"
    tool_result_path = output_dir / "tool_result.json"

    entries: list[dict[str, object]] = []
    skipped_entries: list[dict[str, object]] = []
    seen_members: set[str] = set()
    resolved_paths: list[Path] = []
    for index, source in enumerate(artifact_paths, start=1):
        path = source.expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"artifact is not a readable file: {source}")
        size = path.stat().st_size
        if size <= 0:
            # Worker command logs are execution evidence, not product
            # deliverables.  Successful tools commonly emit an empty log, so
            # including one must not make an otherwise valid package fail.
            # Keep rejecting empty product artifacts: silently omitting a mesh,
            # layout, manual, or report would overstate package completeness.
            if path.name == "command.log":
                skipped_entries.append(
                    {"source_name": path.name, "size_bytes": size, "reason": "empty_diagnostic_log"}
                )
                continue
            raise ValueError(f"artifact is empty: {source}")
        if not _include_artifact(path.name, deliverable_profile):
            skipped_entries.append(
                {"source_name": path.name, "size_bytes": size, "reason": f"excluded_by_{deliverable_profile}_profile"}
            )
            continue
        member = _unique_member_name(index, path.name, seen_members)
        entries.append(
            {
                "member": member,
                "source_name": path.name,
                "size_bytes": size,
                "sha256": _sha256(path),
            }
        )
        resolved_paths.append(path)

    if not entries:
        raise ValueError("no non-empty product artifacts remain after filtering diagnostic logs")

    manifest = {
        "schema_version": "1.0",
        "stage": "product_package",
        "object_id": object_id,
        "status": "succeeded_diagnostic",
        "parameters": {"deliverable_profile": deliverable_profile},
        "artifact_count": len(entries),
        "deliverable_profile": deliverable_profile,
        "skipped_entries": skipped_entries,
        "entries": entries,
        "claims": {
            "package_content_verified": True,
            "fabrication_ready": False,
            "product_quality_passed": False,
        },
        "claim_boundary": (
            "The package proves byte-for-byte collection of explicitly selected real artifacts. "
            "It does not upgrade diagnostic geometry, texture, unfold, manual, or fabrication quality."
        ),
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    readme_bytes = (
        "Low-poly papercraft product package\n\n"
        "This archive contains only the explicitly selected real workflow artifacts.\n"
        "Read product_package_manifest.json for SHA-256 evidence and claim boundaries.\n"
    ).encode("utf-8")

    with zipfile.ZipFile(package_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        _write_bytes(archive, "product_package_manifest.json", manifest_bytes)
        _write_bytes(archive, "README.txt", readme_bytes)
        for path, entry in zip(resolved_paths, entries, strict=True):
            _write_bytes(archive, str(entry["member"]), path.read_bytes())

    manifest_path.write_bytes(manifest_bytes)
    result: dict[str, object] = {
        "schema_version": "1.0",
        "stage": "product_package",
        "status": "succeeded_diagnostic",
        "artifact_output_written": True,
        "product_output_written": False,
        "claim_level": "diagnostic",
        "outputs": {
            "package": package_path.as_posix(),
            "manifest": manifest_path.as_posix(),
        },
        "package_size_bytes": package_path.stat().st_size,
        "package_sha256": _sha256(package_path),
        "artifact_count": len(entries),
        "deliverable_profile": deliverable_profile,
        "claims": manifest["claims"],
        "claim_boundary": manifest["claim_boundary"],
    }
    tool_result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def _include_artifact(name: str, profile: str) -> bool:
    if profile == "audit":
        return True
    lowered = name.lower()
    if profile == "full":
        return lowered not in {"command.log", "tool_result.json"}
    core_markers = (
        "abstract_mesh", "layout", "assembly_guide", "hunyuan_official_paint_textured",
        "quality_report", "connector_plan", "cut_plan", "recipe", "part_segments",
    )
    return any(marker in lowered for marker in core_markers)


def _write_bytes(archive: zipfile.ZipFile, member: str, payload: bytes) -> None:
    info = zipfile.ZipInfo(member, date_time=ZIP_TIMESTAMP)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    archive.writestr(info, payload)


def _unique_member_name(index: int, name: str, seen: set[str]) -> str:
    stem = _safe_name(Path(name).stem, fallback="artifact")
    suffix = _safe_suffix(Path(name).suffix)
    candidate = f"artifacts/{index:02d}_{stem}{suffix}"
    serial = 2
    while candidate in seen:
        candidate = f"artifacts/{index:02d}_{stem}_{serial}{suffix}"
        serial += 1
    seen.add(candidate)
    return candidate


def _safe_name(value: str, *, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return cleaned[:96] or fallback


def _safe_suffix(value: str) -> str:
    return value.lower() if re.fullmatch(r"\.[A-Za-z0-9]{1,12}", value) else ""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
