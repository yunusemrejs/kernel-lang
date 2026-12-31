"""Shared system telemetry, roofline math, and import-hygiene utilities for model profiling."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent

M1_PRO_SPECS: dict[str, Any] = {
    "device": "Apple M1 Pro",
    "b_peak_gbs": 200.0,
    "f_peak_tflops_fp16": 5.3,
    "unified_memory_gb": 16.0,
}

SWAP_FLAG_THRESHOLD_MB: float = 64.0

# Exact Qwen3.5-9B projection shapes verified from GGUF tensor descriptors and MLX safetensors headers.
# 32 layers = 24 linear_attention (GatedDeltaNet) + 8 full_attention (GQA + output gate).
QWEN35_9B_PROJECTION_SHAPES: list[dict[str, Any]] = [
    {
        "name": "ffn_gate_up",
        "k": 4096,
        "n": 12288,
        "ops_per_model": 64,
        "role": "32L * (mlp.gate_proj + mlp.up_proj)",
    },
    {
        "name": "ffn_down",
        "k": 12288,
        "n": 4096,
        "ops_per_model": 32,
        "role": "32L * mlp.down_proj",
    },
    {
        "name": "qkv_and_q_proj",
        "k": 4096,
        "n": 8192,
        "ops_per_model": 32,
        "role": "24L linear_attn.in_proj_qkv + 8L full_attn.q_proj",
    },
    {
        "name": "hidden_square",
        "k": 4096,
        "n": 4096,
        "ops_per_model": 56,
        "role": "24L linear_attn.(in_proj_z + out_proj) + 8L full_attn.o_proj",
    },
    {
        "name": "full_attn_kv",
        "k": 4096,
        "n": 1024,
        "ops_per_model": 16,
        "role": "8L * (full_attn.k_proj + full_attn.v_proj)",
    },
    {
        "name": "linear_attn_ab",
        "k": 4096,
        "n": 32,
        "ops_per_model": 48,
        "role": "24L * (linear_attn.in_proj_a + linear_attn.in_proj_b)",
    },
]


def ensure_clean_site_packages_import(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    """Ensure site-packages takes precedence over repo root so local `kernels/` never shadows HF `kernels`.

    Preserves `model` package importability by keeping repo_root at the end of `sys.path`.
    """
    resolved_root = repo_root.resolve()
    kept: list[str] = []
    deferred: list[str] = []
    for entry in sys.path:
        try:
            p = Path(entry if entry else os.getcwd()).resolve()
        except OSError:
            kept.append(entry)
            continue
        if p == resolved_root:
            deferred.append(str(resolved_root))
        else:
            kept.append(entry)
    # Deduplicate deferred while appending after site-packages
    if str(resolved_root) not in kept:
        kept.append(str(resolved_root))
    sys.path[:] = kept

    # If repo-local `kernels` was already loaded into sys.modules, evict it so HF `kernels` loads cleanly.
    existing = sys.modules.get("kernels")
    if existing is not None:
        origin = getattr(existing, "__file__", "") or ""
        if origin and Path(origin).resolve().is_relative_to(resolved_root):
            for mod_name in [k for k in list(sys.modules) if k == "kernels" or k.startswith("kernels.")]:
                del sys.modules[mod_name]

    info: dict[str, str] = {"repo_root_position": "tail"}
    try:
        import kernels as hf_kernels  # type: ignore[import-not-found]
        info["kernels_resolved"] = str(getattr(hf_kernels, "__file__", "unknown"))
    except Exception as exc:  # pragma: no cover - defensive telemetry
        info["kernels_resolved"] = f"import_error:{exc!r}"
    return info


def _run_cmd(cmd: list[str], cwd: Path | None = None, timeout: int = 15) -> tuple[int, str, str]:
    proc = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def parse_memory_pressure(stdout: str) -> dict[str, Any]:
    out: dict[str, Any] = {"raw": stdout}
    m = re.search(r"free percentage:\s*(\d+)%", stdout)
    if m:
        out["free_pct"] = int(m.group(1))
    m_tot = re.search(r"The system has\s+(\d+)\s+\((\d+)\s+pages", stdout)
    if m_tot:
        out["total_bytes"] = int(m_tot.group(1))
        out["total_pages"] = int(m_tot.group(2))
    return out


def parse_swapusage(stdout: str) -> dict[str, Any]:
    out: dict[str, Any] = {"raw": stdout}
    for key in ("total", "used", "free"):
        m = re.search(rf"{key}\s*=\s*([0-9.]+)([MGK])", stdout)
        if m:
            val = float(m.group(1))
            unit = m.group(2)
            mb = val * 1024.0 if unit == "G" else (val / 1024.0 if unit == "K" else val)
            out[f"{key}_mb"] = round(mb, 2)
    return out


def parse_df_home(stdout: str) -> dict[str, Any]:
    out: dict[str, Any] = {"raw": stdout}
    lines = [ln for ln in stdout.splitlines() if ln.strip()]
    if len(lines) >= 2:
        parts = lines[1].split()
        if len(parts) >= 5:
            out["filesystem"] = parts[0]
            out["size"] = parts[1]
            out["used"] = parts[2]
            out["avail"] = parts[3]
            out["capacity"] = parts[4]
            m = re.match(r"^([0-9.]+)([GTMK])i?$", parts[3])
            if m:
                val = float(m.group(1))
                unit = m.group(2)
                mult = {"T": 1024.0, "G": 1.0, "M": 1.0 / 1024.0, "K": 1.0 / (1024.0**2)}[unit]
                out["avail_gib"] = round(val * mult, 2)
    return out


def parse_top_processes(stdout: str) -> list[dict[str, Any]]:
    procs: list[dict[str, Any]] = []
    for ln in stdout.splitlines()[1:]:
        parts = ln.strip().split(None, 2)
        if len(parts) == 3:
            try:
                pid = int(parts[0])
                rss_kb = int(parts[1])
                comm = parts[2]
                procs.append({"pid": pid, "rss_kb": rss_kb, "rss_mb": round(rss_kb / 1024.0, 1), "comm": comm})
            except ValueError:
                continue
    return procs


def capture_system_telemetry(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Capture thermal state, memory pressure, swap usage, disk free, and top 10 RSS processes."""
    thermal_bin = repo_root / "harness" / "bin" / "thermal_probe"
    rc_t, out_t, err_t = _run_cmd([str(thermal_bin)], cwd=repo_root)
    if rc_t == 0 and out_t:
        try:
            thermal = json.loads(out_t)
        except json.JSONDecodeError:
            thermal = {"raw": out_t, "parse_error": True}
    else:
        thermal = {"error": err_t or f"rc={rc_t}"}

    _, out_mp, _ = _run_cmd(["memory_pressure", "-Q"])
    _, out_sw, _ = _run_cmd(["sysctl", "vm.swapusage"])
    _, out_ps, _ = _run_cmd(["ps", "-amcwwwxo", "pid,rss,comm"])
    ps_top = "\n".join(out_ps.splitlines()[:10])
    _, out_df, _ = _run_cmd(["/bin/df", "-h", str(Path.home())])

    return {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "thermal": thermal,
        "gpu_freq_gating": "unavailable_no_sudo",
        "gpu_freq_gating_note": "GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).",
        "memory_pressure": parse_memory_pressure(out_mp),
        "swapusage": parse_swapusage(out_sw),
        "disk_home": parse_df_home(out_df),
        "top_processes_rss": parse_top_processes(ps_top),
        "top_processes_raw": ps_top,
    }


def summarize_telemetry_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Build a compact before/after telemetry summary including explicit swap_grew and delta MB."""
    sw_b = before.get("swapusage", {}).get("used_mb")
    sw_a = after.get("swapusage", {}).get("used_mb")
    if isinstance(sw_b, (int, float)) and isinstance(sw_a, (int, float)):
        swap_delta_mb = round(float(sw_a) - float(sw_b), 2)
        swap_grew = bool(float(sw_a) > float(sw_b))
    else:
        swap_delta_mb = None
        swap_grew = None
    return {
        "thermal_before": before.get("thermal", {}).get("thermal_state", "unknown"),
        "thermal_after": after.get("thermal", {}).get("thermal_state", "unknown"),
        "memory_pressure_free_pct_before": before.get("memory_pressure", {}).get("free_pct"),
        "memory_pressure_free_pct_after": after.get("memory_pressure", {}).get("free_pct"),
        "swap_used_mb_before": sw_b,
        "swap_used_mb_after": sw_a,
        "swap_delta_mb": swap_delta_mb,
        "swap_grew": swap_grew,
        "disk_home_avail_gib_after": after.get("disk_home", {}).get("avail_gib"),
        "gpu_freq_gating": "unavailable_no_sudo",
        "gpu_freq_gating_note": "GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).",
        "heavy_processes_before": before.get("top_processes_rss", [])[:5],
        "heavy_processes_after": after.get("top_processes_rss", [])[:5],
    }


def evaluate_run_flags(
    delta: dict[str, Any],
    swap_threshold_mb: float = SWAP_FLAG_THRESHOLD_MB,
) -> dict[str, Any]:
    """Flag a measurement run if swap grew by > swap_threshold_mb or thermalState left nominal."""
    reasons: list[str] = []
    swap_delta_mb = delta.get("swap_delta_mb")
    swap_flag = isinstance(swap_delta_mb, (int, float)) and float(swap_delta_mb) > swap_threshold_mb
    if swap_flag:
        reasons.append(f"swap_delta_mb={float(swap_delta_mb):.2f}>{swap_threshold_mb:.1f}")

    t_before = str(delta.get("thermal_before", "unknown"))
    t_after = str(delta.get("thermal_after", "unknown"))
    thermal_flag = (t_before != "nominal") or (t_after != "nominal")
    if thermal_flag:
        reasons.append(f"thermal={t_before}->{t_after}")

    return {
        "flagged": bool(swap_flag or thermal_flag),
        "swap_flag": bool(swap_flag),
        "thermal_flag": bool(thermal_flag),
        "swap_threshold_mb": swap_threshold_mb,
        "reasons": reasons,
    }


def wait_for_thermal_nominal(
    max_wait_s: float = 60.0,
    poll_s: float = 5.0,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Poll ProcessInfo.thermalState until nominal or max_wait_s elapses (no sudo)."""
    t0 = time.monotonic()
    waited_s = 0.0
    last = capture_system_telemetry(repo_root)
    state = str(last.get("thermal", {}).get("thermal_state", "unknown"))
    while state != "nominal" and (time.monotonic() - t0) < max_wait_s:
        time.sleep(min(poll_s, max(0.5, max_wait_s - (time.monotonic() - t0))))
        last = capture_system_telemetry(repo_root)
        state = str(last.get("thermal", {}).get("thermal_state", "unknown"))
        waited_s = time.monotonic() - t0
    return {
        "settled_nominal": state == "nominal",
        "thermal_state": state,
        "waited_s": round(waited_s, 2),
        "telemetry": last,
    }


def compute_roofline(
    m_min_bytes: float,
    f_min_flops: float,
    time_s: float,
    b_peak_gbs: float = M1_PRO_SPECS["b_peak_gbs"],
    f_peak_tflops: float = M1_PRO_SPECS["f_peak_tflops_fp16"],
) -> dict[str, Any]:
    """Compute achieved bandwidth, TFLOP/s, BFU (%), MFU (%), and hardware bottleneck regime."""
    if time_s <= 0.0:
        return {
            "m_min_bytes": m_min_bytes,
            "f_min_flops": f_min_flops,
            "achieved_gbs": 0.0,
            "achieved_tflops": 0.0,
            "bfu_pct": 0.0,
            "mfu_pct": 0.0,
            "arithmetic_intensity": 0.0,
            "ridge_point_flops_per_byte": round((f_peak_tflops * 1e12) / (b_peak_gbs * 1e9), 2),
            "bound": "unknown",
        }
    achieved_gbs = (m_min_bytes / time_s) / 1e9
    achieved_tflops = (f_min_flops / time_s) / 1e12
    bfu_pct = (achieved_gbs / b_peak_gbs) * 100.0
    mfu_pct = (achieved_tflops / f_peak_tflops) * 100.0
    ai = f_min_flops / m_min_bytes if m_min_bytes > 0 else 0.0
    ridge = (f_peak_tflops * 1e12) / (b_peak_gbs * 1e9)
    bound = "compute" if ai >= ridge else "memory"
    return {
        "m_min_bytes": round(m_min_bytes, 1),
        "f_min_flops": round(f_min_flops, 1),
        "achieved_gbs": round(achieved_gbs, 2),
        "achieved_tflops": round(achieved_tflops, 4),
        "bfu_pct": round(bfu_pct, 2),
        "mfu_pct": round(mfu_pct, 2),
        "arithmetic_intensity": round(ai, 2),
        "ridge_point_flops_per_byte": round(ridge, 2),
        "bound": bound,
    }
