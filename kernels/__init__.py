"""kernel-lang native Apple Silicon MLX baselines package.

Pins ``CONTRACT_VERSION = "0.2"`` and validates ``lang/contract/v0.2.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kernels.baselines import (
    AllcloseResult,
    BASELINE_REGISTRY,
    BaselineSpec,
    check_allclose,
    ensure_metal_device,
    gelu,
    gemm,
    make_inputs,
    resolve_dtype,
    row_max,
    row_sum,
    row_sum_fp32_acc,
    silu_mul,
    softmax_last_axis,
)

CONTRACT_VERSION: str = "0.2"
DEFAULT_CONTRACT_PATH: Path = (
    Path(__file__).resolve().parent.parent / "lang" / "contract" / f"v{CONTRACT_VERSION}.json"
)


def load_and_validate_contract(path: str | Path | None = None) -> dict[str, Any]:
    """Load ``lang/contract/v0.2.json`` (or ``path``) and assert contract version parity."""
    contract_path = Path(path) if path is not None else DEFAULT_CONTRACT_PATH
    if not contract_path.is_file():
        raise FileNotFoundError(f"Contract file not found: {contract_path}")

    with contract_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    if not isinstance(data, dict):
        raise ValueError(f"Contract root must be a JSON object, got {type(data).__name__}")

    version = data.get("version")
    if version != CONTRACT_VERSION:
        raise ValueError(
            f"Contract version mismatch in {contract_path}: "
            f"expected {CONTRACT_VERSION!r}, got {version!r}"
        )

    contract_version = data.get("contract_version")
    if contract_version is not None and contract_version != CONTRACT_VERSION:
        raise ValueError(
            f"Contract contract_version mismatch in {contract_path}: "
            f"expected {CONTRACT_VERSION!r}, got {contract_version!r}"
        )

    correctness = data.get("correctness")
    if not isinstance(correctness, dict) or "tolerances" not in correctness or "test_shapes" not in correctness:
        raise ValueError(
            f"Contract {contract_path} is missing required correctness.tolerances / correctness.test_shapes"
        )

    return data


__all__ = [
    "AllcloseResult",
    "BASELINE_REGISTRY",
    "BaselineSpec",
    "CONTRACT_VERSION",
    "DEFAULT_CONTRACT_PATH",
    "check_allclose",
    "ensure_metal_device",
    "gelu",
    "gemm",
    "load_and_validate_contract",
    "make_inputs",
    "resolve_dtype",
    "row_max",
    "row_sum",
    "row_sum_fp32_acc",
    "silu_mul",
    "softmax_last_axis",
]
