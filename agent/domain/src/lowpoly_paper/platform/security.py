from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable


SECRET_KEY = re.compile(r"(token|secret|password|authorization|api[_-]?key)", re.IGNORECASE)


def ensure_allowed_path(value: str | Path, roots: Iterable[Path], *, must_exist: bool = True) -> Path:
    path = Path(value).expanduser().resolve()
    allowed = [root.resolve() for root in roots]
    if not any(path == root or root in path.parents for root in allowed):
        raise ValueError(f"path is outside allowed roots: {path}")
    if must_exist and not path.exists():
        raise ValueError(f"path does not exist: {path}")
    return path


def redact(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: ("<redacted>" if SECRET_KEY.search(str(key)) else redact(item)) for key, item in value.items()}
    if isinstance(value, list):
        return [redact(item) for item in value]
    if isinstance(value, tuple):
        return [redact(item) for item in value]
    return value
