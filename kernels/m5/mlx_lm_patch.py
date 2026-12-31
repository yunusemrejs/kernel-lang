"""Runtime-only monkeypatch for mlx-lm 0.32.2 routing M > 1 4-bit affine QMM to kernel-lang.

Never modifies site-packages. Patches `mlx.nn.QuantizedLinear.__call__` and
`mlx.core.quantized_matmul` in-process ONLY when:
  - bits == 4, group_size == 64, mode == "affine", transpose == True
  - biases is not None, K % 64 == 0, matching tensor dtypes
  - M = prod(x.shape[:-1]) > 1 (prefill / batched forward)

Decode (M == 1) ALWAYS stays on stock `mx.quantized_matmul`.
Supports per-layer threadgroup staging override (`tg_dtype="half"` by default,
or `tg_dtype="float"` for any layer whose activations exceed FP16 range or diverge).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Collection, Iterator

import mlx.core as mx
import mlx.nn as nn

from lang import DEFAULT_QMM_TUNE_CONFIG, QmmTuneConfig, compile_file

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
QMM_KERNEL_PATH = REPO_ROOT / "kernels" / "m5" / "qmm_4bit_affine.x"

# Audited layers that use FP32 threadgroup staging (`tg_dtype="float"`).
# Step 2 parity diagnosis: the 24 tiny (N=32, K=4096; 0.045% of prefill FLOPs) GatedDeltaNet
# recurrent update-gate projections (`linear_attn.in_proj_b`) feed sigmoid write gates across
# 1k-8k recurrent steps; FP32 staging on these 24 layers yields 64/64 exact greedy parity
# across short, 1k, and 8k prompts while keeping 99.95% of prefill FLOPs on the exact
# winning `64x64x32_sg2x2_sw4_vw2_pf1_half` kernel from commit edc5f6b.
_LINEAR_ATTN_LAYER_INDICES: tuple[int, ...] = tuple(i for i in range(32) if (i + 1) % 4 != 0)
DEFAULT_FP32_LAYERS: tuple[str, ...] = tuple(
    f"language_model.model.layers.{i}.linear_attn.in_proj_b"
    for i in _LINEAR_ATTN_LAYER_INDICES
)

# Winning M5 Apple7 tile config (64x64x32_sg2x2_sw4_vw2_pf1_half, 9,728 B TG SRAM).
HALF_QMM_CONFIG = DEFAULT_QMM_TUNE_CONFIG

# FP32-staged equivalent (64x64x32_sg2x2_sw4_vw2_pf1_float, 19,456 B TG SRAM <= 32,768 B).
FLOAT_QMM_CONFIG = QmmTuneConfig(
    bm=DEFAULT_QMM_TUNE_CONFIG.bm,
    bn=DEFAULT_QMM_TUNE_CONFIG.bn,
    bk=DEFAULT_QMM_TUNE_CONFIG.bk,
    wm=DEFAULT_QMM_TUNE_CONFIG.wm,
    wn=DEFAULT_QMM_TUNE_CONFIG.wn,
    pad_a=DEFAULT_QMM_TUNE_CONFIG.pad_a,
    pad_b=DEFAULT_QMM_TUNE_CONFIG.pad_b,
    swizzle=DEFAULT_QMM_TUNE_CONFIG.swizzle,
    vec_w=DEFAULT_QMM_TUNE_CONFIG.vec_w,
    prefetch=DEFAULT_QMM_TUNE_CONFIG.prefetch,
    tg_dtype="float",
)

_SUPPORTED_DTYPES = (mx.bfloat16, mx.float16, mx.float32)

# Capture original unpatched callables at import time.
_ORIG_QUANTIZED_MATMUL = mx.quantized_matmul
_ORIG_QUANTIZED_LINEAR_CALL = nn.QuantizedLinear.__call__


@dataclass
class _CompiledQmmEntry:
    cfg: QmmTuneConfig
    kernel: Any


_KERNEL_CACHE: dict[str, _CompiledQmmEntry] = {}


@dataclass
class _PatchState:
    installed: bool = False
    default_tg_dtype: str = "half"
    fp32_layers: frozenset[str] = frozenset()
    track_stats: bool = False
    patch_mx_qmm: bool = True
    patched_calls_half: int = 0
    patched_calls_float: int = 0
    stock_m1_calls: int = 0
    stock_other_calls: int = 0


_STATE = _PatchState()


def _get_compiled_qmm(tg_dtype: str) -> _CompiledQmmEntry:
    if tg_dtype not in ("half", "float"):
        raise ValueError(f"tg_dtype must be 'half' or 'float', got {tg_dtype!r}")
    entry = _KERNEL_CACHE.get(tg_dtype)
    if entry is None:
        cfg = HALF_QMM_CONFIG if tg_dtype == "half" else FLOAT_QMM_CONFIG
        res = compile_file(QMM_KERNEL_PATH, qmm_config=cfg)
        if not res.ok or res.artifact is None:
            raise RuntimeError(f"Failed to compile {QMM_KERNEL_PATH} ({tg_dtype}): {res.diagnostics_json()}")
        entry = _CompiledQmmEntry(cfg=cfg, kernel=res.artifact.build_mlx_kernel())
        _KERNEL_CACHE[tg_dtype] = entry
    return entry


def warm_qmm_kernels(tg_dtypes: Collection[str] = ("half", "float")) -> None:
    """Precompile and cache Metal kernel wrappers for requested tg_dtypes."""
    for dt in tg_dtypes:
        _get_compiled_qmm(dt)


def tag_model_layers(model: Any) -> int:
    """Attach `_kl_layer_name` to every `nn.QuantizedLinear` on `model` for per-layer routing."""
    count = 0
    for name, mod in model.named_modules():
        if isinstance(mod, nn.QuantizedLinear):
            setattr(mod, "_kl_layer_name", name)
            count += 1
    return count


def _is_eligible(
    x: Any,
    w: Any,
    scales: Any,
    biases: Any,
    transpose: bool,
    group_size: int | None,
    bits: int | None,
    mode: str,
) -> tuple[bool, int, int, int]:
    """Return (eligible, M, N, K). Decode (M == 1) is ALWAYS ineligible (stays on stock)."""
    if (
        bits != 4
        or group_size != 64
        or mode != "affine"
        or not transpose
        or biases is None
        or not isinstance(x, mx.array)
        or not isinstance(w, mx.array)
        or not isinstance(scales, mx.array)
        or not isinstance(biases, mx.array)
    ):
        return False, 0, 0, 0
    if x.ndim < 2 or w.ndim != 2:
        return False, 0, 0, 0
    m = math.prod(x.shape[:-1])
    if m <= 1:
        return False, m, 0, 0
    k = int(x.shape[-1])
    n = int(w.shape[0])
    if k <= 0 or (k % 64) != 0 or int(w.shape[1]) * 8 != k:
        return False, m, n, k
    if x.dtype not in _SUPPORTED_DTYPES:
        return False, m, n, k
    if scales.dtype != x.dtype or biases.dtype != x.dtype:
        return False, m, n, k
    if scales.shape != (n, k // 64) or biases.shape != (n, k // 64):
        return False, m, n, k
    return True, int(m), n, k


def call_kernel_lang_qmm(
    x: mx.array,
    w: mx.array,
    scales: mx.array,
    biases: mx.array,
    *,
    tg_dtype: str = "half",
) -> mx.array:
    """Invoke the compiled kernel-lang 4-bit affine QMM directly on arbitrary >=2D `x`."""
    leading = x.shape[:-1]
    m = int(math.prod(leading))
    k = int(x.shape[-1])
    n = int(w.shape[0])
    x2d = x if x.ndim == 2 else x.reshape(m, k)

    # For fp32 inputs, Metal traits automatically use float TG; select float entry for SRAM sizing.
    eff_tg = "float" if x2d.dtype == mx.float32 else tg_dtype
    entry = _get_compiled_qmm(eff_tg)
    cfg = entry.cfg
    tg_x = cfg.tg_size
    tiles_n = (n + cfg.bn - 1) // cfg.bn
    tiles_m = (m + cfg.bm - 1) // cfg.bm
    out2d = entry.kernel(
        inputs=[x2d, w, scales, biases],
        template=[("T", x2d.dtype)],
        grid=(tiles_n * tg_x, tiles_m, 1),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[(m, n)],
        output_dtypes=[x2d.dtype],
    )[0]
    if x.ndim == 2:
        return out2d
    return out2d.reshape(*leading, n)


def _select_tg_dtype(layer_name: str | None) -> str:
    if "*" in _STATE.fp32_layers:
        return "float"
    if layer_name is not None and layer_name in _STATE.fp32_layers:
        return "float"
    return _STATE.default_tg_dtype


def _patched_quantized_linear_call(self: nn.QuantizedLinear, x: mx.array) -> mx.array:
    w = self["weight"]
    scales = self["scales"]
    biases = self.get("biases")
    eligible, m, _n, _k = _is_eligible(
        x,
        w,
        scales,
        biases,
        transpose=True,
        group_size=self.group_size,
        bits=self.bits,
        mode=self.mode,
    )
    if eligible:
        layer_name = getattr(self, "_kl_layer_name", None)
        tg_dtype = _select_tg_dtype(layer_name)
        if _STATE.track_stats:
            if tg_dtype == "float" or x.dtype == mx.float32:
                _STATE.patched_calls_float += 1
            else:
                _STATE.patched_calls_half += 1
        out = call_kernel_lang_qmm(x, w, scales, biases, tg_dtype=tg_dtype)
    else:
        if _STATE.track_stats:
            if m == 1:
                _STATE.stock_m1_calls += 1
            else:
                _STATE.stock_other_calls += 1
        out = _ORIG_QUANTIZED_MATMUL(
            x,
            w,
            scales=scales,
            biases=biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )
    if "bias" in self:
        out = out + self["bias"]
    return out


def _patched_mx_quantized_matmul(
    x: mx.array,
    w: mx.array,
    /,
    scales: mx.array,
    biases: mx.array | None = None,
    transpose: bool = True,
    group_size: int | None = None,
    bits: int | None = None,
    mode: str = "affine",
    global_scale: mx.array | None = None,
    *,
    stream: Any = None,
) -> mx.array:
    if global_scale is None and stream is None:
        eligible, m, _n, _k = _is_eligible(
            x, w, scales, biases, transpose=transpose, group_size=group_size, bits=bits, mode=mode
        )
        if eligible:
            tg_dtype = _select_tg_dtype(None)
            if _STATE.track_stats:
                if tg_dtype == "float" or x.dtype == mx.float32:
                    _STATE.patched_calls_float += 1
                else:
                    _STATE.patched_calls_half += 1
            assert biases is not None
            return call_kernel_lang_qmm(x, w, scales, biases, tg_dtype=tg_dtype)
        if _STATE.track_stats:
            if m == 1:
                _STATE.stock_m1_calls += 1
            else:
                _STATE.stock_other_calls += 1
    elif _STATE.track_stats:
        _STATE.stock_other_calls += 1

    kwargs: dict[str, Any] = {
        "scales": scales,
        "biases": biases,
        "transpose": transpose,
        "group_size": group_size,
        "bits": bits,
        "mode": mode,
    }
    if global_scale is not None:
        kwargs["global_scale"] = global_scale
    if stream is not None:
        kwargs["stream"] = stream
    return _ORIG_QUANTIZED_MATMUL(x, w, **kwargs)


def reset_patch_stats() -> None:
    _STATE.patched_calls_half = 0
    _STATE.patched_calls_float = 0
    _STATE.stock_m1_calls = 0
    _STATE.stock_other_calls = 0


def get_patch_stats() -> dict[str, Any]:
    return {
        "installed": _STATE.installed,
        "default_tg_dtype": _STATE.default_tg_dtype,
        "fp32_layers": sorted(_STATE.fp32_layers),
        "patched_calls_half": _STATE.patched_calls_half,
        "patched_calls_float": _STATE.patched_calls_float,
        "stock_m1_calls": _STATE.stock_m1_calls,
        "stock_other_calls": _STATE.stock_other_calls,
    }


def install_patch(
    model: Any | None = None,
    *,
    fp32_layers: Collection[str] | None = None,
    default_tg_dtype: str = "half",
    track_stats: bool = False,
    patch_mx_quantized_matmul: bool = True,
) -> dict[str, Any]:
    """Install runtime monkeypatch for mlx-lm 0.32.2 (M > 1 4-bit affine QMM only)."""
    if default_tg_dtype not in ("half", "float"):
        raise ValueError(f"default_tg_dtype must be 'half' or 'float', got {default_tg_dtype!r}")
    layers = frozenset(DEFAULT_FP32_LAYERS if fp32_layers is None else fp32_layers)
    tagged = tag_model_layers(model) if model is not None else 0

    needed = {default_tg_dtype}
    if layers:
        needed.add("float")
    warm_qmm_kernels(needed)

    _STATE.default_tg_dtype = default_tg_dtype
    _STATE.fp32_layers = layers
    _STATE.track_stats = bool(track_stats)
    _STATE.patch_mx_qmm = bool(patch_mx_quantized_matmul)
    reset_patch_stats()

    nn.QuantizedLinear.__call__ = _patched_quantized_linear_call  # type: ignore[method-assign]
    if patch_mx_quantized_matmul:
        mx.quantized_matmul = _patched_mx_quantized_matmul  # type: ignore[assignment]
    _STATE.installed = True
    return {
        "installed": True,
        "tagged_quantized_linear_layers": tagged,
        "default_tg_dtype": default_tg_dtype,
        "fp32_layers": sorted(layers),
        "half_config": HALF_QMM_CONFIG.label(),
        "float_config": FLOAT_QMM_CONFIG.label(),
    }


def uninstall_patch() -> None:
    """Restore original stock `mlx.nn.QuantizedLinear.__call__` and `mlx.core.quantized_matmul`."""
    nn.QuantizedLinear.__call__ = _ORIG_QUANTIZED_LINEAR_CALL  # type: ignore[method-assign]
    mx.quantized_matmul = _ORIG_QUANTIZED_MATMUL  # type: ignore[assignment]
    _STATE.installed = False


@contextmanager
def patched_mlx_lm(
    model: Any | None = None,
    *,
    fp32_layers: Collection[str] | None = None,
    default_tg_dtype: str = "half",
    track_stats: bool = False,
    patch_mx_quantized_matmul: bool = True,
) -> Iterator[dict[str, Any]]:
    """Context manager installing and cleanly restoring the M5 runtime monkeypatch."""
    info = install_patch(
        model,
        fp32_layers=fp32_layers,
        default_tg_dtype=default_tg_dtype,
        track_stats=track_stats,
        patch_mx_quantized_matmul=patch_mx_quantized_matmul,
    )
    try:
        yield info
    finally:
        uninstall_patch()


__all__ = [
    "DEFAULT_FP32_LAYERS",
    "FLOAT_QMM_CONFIG",
    "HALF_QMM_CONFIG",
    "call_kernel_lang_qmm",
    "get_patch_stats",
    "install_patch",
    "patched_mlx_lm",
    "reset_patch_stats",
    "tag_model_layers",
    "uninstall_patch",
    "warm_qmm_kernels",
]
