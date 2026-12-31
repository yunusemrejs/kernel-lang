"""Target local-model integration package (M0 contract pin)."""

from __future__ import annotations

import json
from pathlib import Path

CONTRACT_VERSION = "0.1"
_CONTRACT_PATH = Path(__file__).resolve().parent.parent / "lang" / "contract" / f"v{CONTRACT_VERSION}.json"


def load_and_validate_contract(path: Path | None = None) -> dict:
    """Load lang/contract/v0.1.json and assert version matches CONTRACT_VERSION."""
    target = path if path is not None else _CONTRACT_PATH
    with target.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    version = data.get("version")
    if version != CONTRACT_VERSION:
        raise ValueError(f"Contract version mismatch: expected {CONTRACT_VERSION!r}, got {version!r}")
    return data
