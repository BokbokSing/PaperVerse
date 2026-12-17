from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from .registries import ROOT


DEFAULT_MANIFEST = ROOT / "data" / "multiview_manifest.json"
DEFAULT_OUTPUT_ROOT = ROOT / "assets" / "multiview"
STANDARD_VIEWS = ("front", "side", "back", "view_3q")
OPTIONAL_VIEWS = ("left", "right", "top", "bottom")
SUPPORTED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}

VIEW_ALIASES = {
    "front": "front",
    "f": "front",
    "side": "side",
    "left": "side",
    "right": "side",
    "profile": "side",
    "back": "back",
    "rear": "back",
    "3q": "view_3q",
    "3_q": "view_3q",
    "3-4": "view_3q",
    "3/4": "view_3q",
    "three_quarter": "view_3q",
    "view_3q": "view_3q",
    "quarter": "view_3q",
    "top": "top",
    "bottom": "bottom",
}


class MultiviewDatasetError(RuntimeError):
    pass


def load_multiview_manifest(path: Path | str = DEFAULT_MANIFEST) -> dict[str, Any]:
    manifest_path = Path(path)
    if not manifest_path.exists():
        return default_multiview_manifest()
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise MultiviewDatasetError(f"manifest must be a JSON object: {manifest_path}")
    return data


def default_multiview_manifest() -> dict[str, Any]:
    return {
        "version": "v1",
        "source_policy": (
            "Curated same-instance front/side/back/3q multi-view seeds only. "
            "Unknown or unconfirmed usage rights are blocked by default."
        ),
        "standard_views": list(STANDARD_VIEWS),
        "objects": [],
    }


def multiview_catalog(path: Path | str = DEFAULT_MANIFEST) -> list[dict[str, Any]]:
    manifest = load_multiview_manifest(path)
    return [summarize_entry(entry) for entry in manifest.get("objects", [])]


def summarize_entry(entry: dict[str, Any]) -> dict[str, Any]:
    object_id = required_text(entry, "object_id")
    views = normalize_view_sources(entry)
    missing = [view for view in STANDARD_VIEWS if view not in views]
    return {
        "object_id": object_id,
        "category": entry.get("category", ""),
        "source_type": entry.get("source_type", ""),
        "license": entry.get("license", ""),
        "same_instance": bool(entry.get("same_instance", False)),
        "camera_known": bool(entry.get("camera_known", False)),
        "product_usable": product_usable(entry),
        "complete": not missing,
        "missing_views": missing,
        "views": sorted(views),
        "output_dir": f"assets/multiview/{object_id}",
    }


def standardize_manifest(
    manifest_path: Path | str = DEFAULT_MANIFEST,
    *,
    output_root: Path | str = DEFAULT_OUTPUT_ROOT,
    object_ids: set[str] | None = None,
    dry_run: bool = False,
    allow_unknown_license: bool = False,
    force: bool = True,
) -> dict[str, Any]:
    manifest = load_multiview_manifest(manifest_path)
    results = []
    failures = []
    for entry in manifest.get("objects", []):
        object_id = str(entry.get("object_id", ""))
        if object_ids and object_id not in object_ids:
            continue
        try:
            results.append(standardize_object(
                entry,
                output_root=Path(output_root),
                dry_run=dry_run,
                allow_unknown_license=allow_unknown_license,
                force=force,
            ))
        except Exception as exc:
            failures.append({"object_id": object_id, "error": str(exc)})
    return {
        "stage": "multiview_seed_dataset",
        "status": "failed" if failures else "succeeded",
        "manifest": Path(manifest_path).as_posix(),
        "output_root": Path(output_root).as_posix(),
        "dry_run": dry_run,
        "processed": len(results),
        "failed": len(failures),
        "objects": results,
        "failures": failures,
    }


def standardize_object(
    entry: dict[str, Any],
    *,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    dry_run: bool = False,
    allow_unknown_license: bool = False,
    force: bool = True,
) -> dict[str, Any]:
    object_id = required_text(entry, "object_id")
    views = normalize_view_sources(entry)
    masks = normalize_mask_sources(entry)
    warnings = validate_entry_policy(entry, views, allow_unknown_license=allow_unknown_license)
    missing = [view for view in STANDARD_VIEWS if view not in views]
    if missing:
        raise MultiviewDatasetError(f"{object_id} missing required views: {', '.join(missing)}")

    object_dir = output_root / safe_segment(object_id)
    output_views = []
    output_masks = []
    for view in STANDARD_VIEWS:
        descriptor = views[view]
        suffix = source_suffix(descriptor)
        target = object_dir / f"{view}{suffix}"
        output_views.append(copy_or_download_source(
            descriptor,
            target,
            dry_run=dry_run,
            force=force,
            kind="view",
            label=view,
        ))
    for view, descriptor in sorted(masks.items()):
        suffix = source_suffix(descriptor, default=".png")
        target = object_dir / f"mask_{view}{suffix}"
        output_masks.append(copy_or_download_source(
            descriptor,
            target,
            dry_run=dry_run,
            force=force,
            kind="mask",
            label=view,
        ))

    metadata = {
        "schema_version": "v1",
        "object_id": object_id,
        "category": entry.get("category", ""),
        "source_type": entry.get("source_type", ""),
        "license": entry.get("license", ""),
        "license_url": entry.get("license_url", ""),
        "source_page": entry.get("source_page", ""),
        "same_instance": bool(entry.get("same_instance", False)),
        "camera_known": bool(entry.get("camera_known", False)),
        "product_usable": product_usable(entry),
        "standard_views": list(STANDARD_VIEWS),
        "views": output_views,
        "masks": output_masks,
        "warnings": warnings,
        "notes": entry.get("notes", ""),
    }
    if not dry_run:
        object_dir.mkdir(parents=True, exist_ok=True)
        (object_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "object_id": object_id,
        "status": "planned" if dry_run else "standardized",
        "output_dir": object_dir.relative_to(ROOT).as_posix() if is_relative_to(object_dir, ROOT) else object_dir.as_posix(),
        "views": output_views,
        "masks": output_masks,
        "warnings": warnings,
        "product_usable": metadata["product_usable"],
    }


def normalize_view_sources(entry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    source_type = entry.get("source_type", "")
    raw_views = entry.get("views")
    if source_type == "co3d_subset":
        raw_views = raw_views or (entry.get("co3d") or {}).get("views")
    return normalize_source_map(raw_views or {}, entry, source_key="views")


def normalize_mask_sources(entry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return normalize_source_map(entry.get("masks") or {}, entry, source_key="masks")


def normalize_source_map(raw: Any, entry: dict[str, Any], *, source_key: str) -> dict[str, dict[str, Any]]:
    items: list[tuple[str, Any]]
    if isinstance(raw, dict):
        items = list(raw.items())
    elif isinstance(raw, list):
        items = [(item.get("view") or item.get("label") or "", item) for item in raw if isinstance(item, dict)]
    else:
        raise MultiviewDatasetError(f"{source_key} must be a dict or list")

    normalized: dict[str, dict[str, Any]] = {}
    for label, descriptor in items:
        view = normalize_view_label(str(label))
        if not view:
            raise MultiviewDatasetError(f"unknown view label: {label}")
        normalized[view] = normalize_descriptor(descriptor, entry)
    return normalized


def normalize_view_label(label: str) -> str:
    return VIEW_ALIASES.get(label.strip().lower().replace(" ", "_"), "")


def normalize_descriptor(descriptor: Any, entry: dict[str, Any]) -> dict[str, Any]:
    if isinstance(descriptor, str):
        descriptor = {"url": descriptor} if is_url(descriptor) else {"path": descriptor}
    if not isinstance(descriptor, dict):
        raise MultiviewDatasetError(f"invalid view descriptor: {descriptor!r}")

    result = dict(descriptor)
    if result.get("path"):
        result["path"] = resolve_source_path(str(result["path"]), entry).as_posix()
    if result.get("url"):
        result["url"] = str(result["url"])
    if not result.get("url") and not result.get("path"):
        raise MultiviewDatasetError("view descriptor requires url or path")
    return result


def resolve_source_path(value: str, entry: dict[str, Any]) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    if entry.get("source_type") == "co3d_subset":
        co3d = entry.get("co3d") or {}
        root = Path(co3d.get("root") or entry.get("root") or "")
        if not root.is_absolute():
            root = ROOT / root
        parts = [part for part in [co3d.get("category"), co3d.get("sequence")] if part]
        return root.joinpath(*parts, value)
    return ROOT / value


def validate_entry_policy(
    entry: dict[str, Any],
    views: dict[str, dict[str, Any]],
    *,
    allow_unknown_license: bool = False,
) -> list[str]:
    object_id = required_text(entry, "object_id")
    source_type = required_text(entry, "source_type")
    if source_type not in {"co3d_subset", "authorized_url", "user_url"}:
        raise MultiviewDatasetError(f"{object_id} unsupported source_type: {source_type}")
    if not bool(entry.get("same_instance", False)):
        raise MultiviewDatasetError(f"{object_id} must declare same_instance=true")

    license_name = str(entry.get("license") or "").strip()
    warnings: list[str] = []
    if not license_name or license_name.lower() in {"unknown", "unverified"}:
        if not allow_unknown_license:
            raise MultiviewDatasetError(f"{object_id} has unknown license; pass --allow-unknown-license only for local experiments")
        warnings.append("license_unknown_not_product_usable")

    if source_type in {"authorized_url", "user_url"} and not bool(entry.get("usage_rights_confirmed", False)):
        raise MultiviewDatasetError(f"{object_id} requires usage_rights_confirmed=true for URL downloads")
    if source_type == "co3d_subset" and "nc" in license_name.lower():
        warnings.append("noncommercial_research_only")
    if not product_usable(entry):
        warnings.append("not_product_usable")

    for view, descriptor in views.items():
        if descriptor.get("url") and not is_url(str(descriptor["url"])):
            raise MultiviewDatasetError(f"{object_id} {view} url is invalid")
        if descriptor.get("path") and not Path(descriptor["path"]).exists():
            raise MultiviewDatasetError(f"{object_id} {view} source file missing: {descriptor['path']}")
    return sorted(set(warnings))


def product_usable(entry: dict[str, Any]) -> bool:
    if bool(entry.get("product_usable", False)) is False:
        return False
    license_name = str(entry.get("license") or "").lower()
    if not license_name or "unknown" in license_name or "unverified" in license_name:
        return False
    if "nc" in license_name:
        return False
    return bool(entry.get("usage_rights_confirmed", entry.get("source_type") == "co3d_subset"))


def copy_or_download_source(
    descriptor: dict[str, Any],
    target: Path,
    *,
    dry_run: bool,
    force: bool,
    kind: str,
    label: str,
) -> dict[str, Any]:
    source = descriptor.get("url") or descriptor.get("path")
    target_rel = target.relative_to(ROOT).as_posix() if is_relative_to(target, ROOT) else target.as_posix()
    item = {
        "label": label,
        "kind": kind,
        "source": source,
        "path": target_rel,
        "source_page": descriptor.get("source_page", ""),
        "license": descriptor.get("license", ""),
    }
    if dry_run:
        item["status"] = "planned"
        return item

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not force:
        item["status"] = "reused_existing"
        item["bytes"] = target.stat().st_size
        item["sha256"] = sha256_file(target)
        return item

    if descriptor.get("url"):
        content = fetch_url_bytes(str(descriptor["url"]))
        validate_image_bytes(content, str(descriptor["url"]))
        target.write_bytes(content)
    else:
        source_path = Path(str(descriptor["path"]))
        if source_path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
            raise MultiviewDatasetError(f"unsupported image suffix: {source_path}")
        shutil.copyfile(source_path, target)

    item["status"] = "downloaded" if descriptor.get("url") else "copied"
    item["bytes"] = target.stat().st_size
    item["sha256"] = sha256_file(target)
    return item


def fetch_url_bytes(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "lowpoly-paper-multiview-seed-downloader/1.0"})
    with urlopen(request, timeout=60) as response:
        content_type = response.headers.get_content_type()
        content = response.read()
    if content_type and not content_type.startswith("image/"):
        raise MultiviewDatasetError(f"URL did not return an image content type: {content_type}")
    return content


def validate_image_bytes(content: bytes, source: str) -> None:
    if len(content) < 64:
        raise MultiviewDatasetError(f"image response too small: {source}")
    if content.startswith(b"\xff\xd8\xff") or content.startswith(b"\x89PNG\r\n\x1a\n"):
        return
    if content.startswith(b"RIFF") and content[8:12] == b"WEBP":
        return
    raise MultiviewDatasetError(f"unsupported or invalid image bytes: {source}")


def source_suffix(descriptor: dict[str, Any], default: str = ".jpg") -> str:
    source = str(descriptor.get("path") or descriptor.get("url") or "")
    suffix = Path(urlparse(source).path).suffix.lower()
    if suffix == ".jpeg":
        return ".jpg"
    if suffix in SUPPORTED_IMAGE_SUFFIXES:
        return suffix
    return default


def required_text(data: dict[str, Any], key: str) -> str:
    value = str(data.get(key) or "").strip()
    if not value:
        raise MultiviewDatasetError(f"missing required field: {key}")
    return value


def safe_segment(value: str) -> str:
    cleaned = "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value.strip())
    if not cleaned:
        raise MultiviewDatasetError("empty path segment")
    return cleaned


def is_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"}


def is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
