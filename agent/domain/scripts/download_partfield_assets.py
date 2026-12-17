#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import os
import time
import urllib.request
from pathlib import Path


DEFAULT_REVISION = "90b9b1e08b6a12fdcb6ee26b4854a26235e1765f"
DEFAULT_SHA256 = "463efc8a3afd3913142aa025e0125c00f16ef452b8de6a132ebe32bbe7877ee4"
DEFAULT_URL = (
    "https://huggingface.co/mikaelaangel/partfield-ckpt/resolve/"
    f"{DEFAULT_REVISION}/model_objaverse.ckpt?download=true"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download the official NVIDIA PartField Objaverse checkpoint."
    )
    parser.add_argument("--partfield-root", type=Path, required=True)
    parser.add_argument("--url", default=os.environ.get("LOWPOLY_PARTFIELD_CHECKPOINT_URL", DEFAULT_URL))
    parser.add_argument(
        "--sha256",
        default=os.environ.get("LOWPOLY_PARTFIELD_CHECKPOINT_SHA256", DEFAULT_SHA256),
    )
    args = parser.parse_args()

    license_path = args.partfield_root / "LICENSE"
    if not license_path.is_file():
        raise FileNotFoundError(f"PartField LICENSE is missing: {license_path}")

    target = args.partfield_root / "model" / "model_objaverse.ckpt"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and sha256(target) == args.sha256:
        print(f"PartField checkpoint verified: {target}")
        return 0

    temporary = target.with_suffix(target.suffix + ".part")
    temporary.unlink(missing_ok=True)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(args.url, headers={"User-Agent": "LowPoly-asset-fetch/1.0"})
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            with opener.open(request, timeout=120) as response, temporary.open("wb") as output:
                while chunk := response.read(8 * 1024 * 1024):
                    output.write(chunk)
            actual = sha256(temporary)
            if actual != args.sha256:
                raise ValueError(
                    f"PartField checkpoint SHA-256 mismatch: expected {args.sha256}, got {actual}"
                )
            os.replace(temporary, target)
            print(f"PartField checkpoint downloaded and verified: {target}")
            return 0
        except Exception as error:  # network failures are retried with a bounded delay
            last_error = error
            temporary.unlink(missing_ok=True)
            if attempt < 3:
                time.sleep(attempt * 2)
    raise RuntimeError("PartField checkpoint download failed after 3 attempts") from last_error


if __name__ == "__main__":
    raise SystemExit(main())
