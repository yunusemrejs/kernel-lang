"""Thermal state probing and gating helpers for kernel-lang benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
from typing import Sequence

THERMAL_DISCLOSURE = (
    "Thermal gating: ProcessInfo.thermalState only; "
    "GPU-frequency gating via powermetrics is unavailable (no passwordless sudo)."
)

THERMAL_ORDER: dict[str, int] = {
    "nominal": 0,
    "fair": 1,
    "serious": 2,
    "critical": 3,
}

DEFAULT_THERMAL_PROBE_BIN = Path(__file__).resolve().parent / "bin" / "thermal_probe"


@dataclass(frozen=True)
class ThermalReading:
    """Single point-in-time thermal probe reading."""

    thermal_state: str
    raw_value: int
    gpu_freq_gating: str
    timestamp_utc: str


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def probe_thermal(binary_path: Path | None = None) -> ThermalReading:
    """Invoke the compiled Swift thermal_probe binary and parse its JSON reading."""
    probe_bin = Path(binary_path) if binary_path is not None else DEFAULT_THERMAL_PROBE_BIN

    if not probe_bin.exists():
        raise FileNotFoundError(
            f"thermal_probe binary not found at {probe_bin}. "
            "Build it with: mkdir -p harness/bin && "
            "swiftc -O harness/thermal_probe.swift -o harness/bin/thermal_probe"
        )
    if not probe_bin.is_file():
        raise RuntimeError(f"thermal_probe path is not a regular file: {probe_bin}")
    if not os.access(probe_bin, os.X_OK):
        raise RuntimeError(f"thermal_probe binary is not executable: {probe_bin}")

    try:
        proc = subprocess.run(
            [str(probe_bin)],
            capture_output=True,
            text=True,
            check=False,
            timeout=5.0,
        )
    except OSError as exc:
        raise RuntimeError(f"Failed to execute thermal_probe at {probe_bin}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"thermal_probe timed out after 5s: {probe_bin}") from exc

    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        raise RuntimeError(
            f"thermal_probe exited with code {proc.returncode}: {stderr or '<no stderr>'}"
        )

    raw_output = (proc.stdout or "").strip()
    if not raw_output:
        raise RuntimeError("thermal_probe produced empty stdout")

    try:
        payload = json.loads(raw_output)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"thermal_probe returned invalid JSON ({exc}): {raw_output!r}"
        ) from exc

    if not isinstance(payload, dict):
        raise RuntimeError(f"thermal_probe JSON must be an object, got {type(payload).__name__}")

    thermal_state = payload.get("thermal_state")
    raw_value = payload.get("raw_value")
    gpu_freq_gating = payload.get("gpu_freq_gating")

    if not isinstance(thermal_state, str) or thermal_state not in THERMAL_ORDER:
        raise RuntimeError(f"Invalid thermal_state from thermal_probe: {thermal_state!r}")
    if not isinstance(raw_value, int) or isinstance(raw_value, bool):
        raise RuntimeError(f"Invalid raw_value from thermal_probe: {raw_value!r}")
    if raw_value != THERMAL_ORDER[thermal_state]:
        raise RuntimeError(
            f"Mismatched raw_value={raw_value} for thermal_state={thermal_state!r} "
            f"(expected {THERMAL_ORDER[thermal_state]})"
        )
    if not isinstance(gpu_freq_gating, str) or not gpu_freq_gating:
        raise RuntimeError(f"Invalid gpu_freq_gating from thermal_probe: {gpu_freq_gating!r}")

    return ThermalReading(
        thermal_state=thermal_state,
        raw_value=raw_value,
        gpu_freq_gating=gpu_freq_gating,
        timestamp_utc=_utc_now_iso(),
    )


def is_throttled(reading: ThermalReading, max_allowed_state: str = "nominal") -> bool:
    """Return True if reading exceeds max_allowed_state."""
    if not isinstance(max_allowed_state, str) or max_allowed_state not in THERMAL_ORDER:
        raise ValueError(
            f"Invalid max_allowed_state={max_allowed_state!r}; "
            f"expected one of {tuple(THERMAL_ORDER)}"
        )
    if not isinstance(reading, ThermalReading):
        raise TypeError(f"reading must be a ThermalReading, got {type(reading).__name__}")
    if reading.thermal_state not in THERMAL_ORDER:
        raise ValueError(f"Invalid reading.thermal_state={reading.thermal_state!r}")

    return THERMAL_ORDER[reading.thermal_state] > THERMAL_ORDER[max_allowed_state]


def max_thermal_state(states: Sequence[str]) -> str:
    """Return the most severe thermal state from a non-empty sequence."""
    if not states:
        raise ValueError("states must be a non-empty sequence")
    best_state: str | None = None
    best_rank = -1
    for state in states:
        if not isinstance(state, str) or state not in THERMAL_ORDER:
            raise ValueError(
                f"Invalid thermal state {state!r}; expected one of {tuple(THERMAL_ORDER)}"
            )
        rank = THERMAL_ORDER[state]
        if rank > best_rank:
            best_rank = rank
            best_state = state
    assert best_state is not None
    return best_state
