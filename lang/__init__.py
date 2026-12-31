"""kernel-lang compiler front-end, Contract v0.2 IR, diagnostics, and MSL codegen."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lang.ast import KernelDecl
from lang.autotuner import (
    ConfigEval,
    KernelConfigEvaluator,
    TuneSpace,
    autotune_kernel,
    compare_autotuner_vs_grid,
    evaluate_exhaustive_grid,
)
from lang.autotuner_m4 import (
    GemmConfigEval,
    GemmConfigEvaluator,
    autotune_gemm,
    compare_gemm_autotuner_vs_grid,
    evaluate_gemm_exhaustive_grid,
)
from lang.codegen_m3 import DEFAULT_SOFTMAX_TUNE_CONFIG, TuneConfig
from lang.codegen_m4 import (
    DEFAULT_GEMM_TUNE_CONFIG,
    GemmTuneConfig,
    build_gemm_search_space,
)
from lang.codegen_m5 import (
    DEFAULT_QMM_TUNE_CONFIG,
    QmmTuneConfig,
    build_qmm_search_space,
)
from lang.codegen_msl import MlxMetalKernelArtifact, generate_mlx_metal_kernel
from lang.diagnostics import (
    COMPILE_DIAGNOSTICS_CONTRACT_VERSION,
    CONTRACT_VERSION,
    Diagnostic,
    DiagnosticBag,
    FixHint,
    Span,
    validate_compile_diagnostics,
)
from lang.ir import KernelIR, lower_to_ir, validate_kernel_ir
from lang.parser import parse_source


@dataclass(frozen=True)
class CompileResult:
    """Result of compiling a kernel-lang source file."""

    ok: bool
    ast: KernelDecl | None
    ir: KernelIR | None
    artifact: MlxMetalKernelArtifact | None
    diagnostics: DiagnosticBag

    def diagnostics_payload(self) -> dict[str, Any]:
        return self.diagnostics.to_payload()

    def diagnostics_json(self, indent: int = 2) -> str:
        return self.diagnostics.to_json(indent=indent)


def compile_source(
    source: str,
    *,
    filename: str = "<memory>",
    dtype_specialization: dict[str, str] | None = None,
    tune_config: TuneConfig | None = None,
    gemm_config: GemmTuneConfig | None = None,
    qmm_config: QmmTuneConfig | None = None,
) -> CompileResult:
    """Parse, validate, lower to Contract v0.2 IR, and generate mlx_metal_kernel MSL."""
    ast, diags = parse_source(source, filename=filename)
    if ast is None or diags.has_errors:
        return CompileResult(ok=False, ast=ast, ir=None, artifact=None, diagnostics=diags)

    ir = lower_to_ir(ast, diags, dtype_specialization=dtype_specialization)
    if ir is None or diags.has_errors:
        return CompileResult(ok=False, ast=ast, ir=None, artifact=None, diagnostics=diags)

    artifact = generate_mlx_metal_kernel(ir, tune_config=tune_config, gemm_config=gemm_config, qmm_config=qmm_config)
    return CompileResult(ok=True, ast=ast, ir=ir, artifact=artifact, diagnostics=diags)


def compile_file(
    path: str | Path,
    *,
    dtype_specialization: dict[str, str] | None = None,
    tune_config: TuneConfig | None = None,
    gemm_config: GemmTuneConfig | None = None,
    qmm_config: QmmTuneConfig | None = None,
) -> CompileResult:
    """Read and compile a .x kernel file from disk."""
    file_path = Path(path)
    source = file_path.read_text(encoding="utf-8")
    return compile_source(
        source,
        filename=str(file_path),
        dtype_specialization=dtype_specialization,
        tune_config=tune_config,
        gemm_config=gemm_config,
        qmm_config=qmm_config,
    )


__all__ = [
    "COMPILE_DIAGNOSTICS_CONTRACT_VERSION",
    "CONTRACT_VERSION",
    "CompileResult",
    "ConfigEval",
    "DEFAULT_GEMM_TUNE_CONFIG",
    "DEFAULT_QMM_TUNE_CONFIG",
    "DEFAULT_SOFTMAX_TUNE_CONFIG",
    "Diagnostic",
    "DiagnosticBag",
    "FixHint",
    "GemmConfigEval",
    "GemmConfigEvaluator",
    "GemmTuneConfig",
    "KernelConfigEvaluator",
    "KernelDecl",
    "KernelIR",
    "MlxMetalKernelArtifact",
    "QmmTuneConfig",
    "Span",
    "TuneConfig",
    "TuneSpace",
    "autotune_gemm",
    "autotune_kernel",
    "build_gemm_search_space",
    "build_qmm_search_space",
    "compare_autotuner_vs_grid",
    "compare_gemm_autotuner_vs_grid",
    "compile_file",
    "compile_source",
    "evaluate_exhaustive_grid",
    "evaluate_gemm_exhaustive_grid",
    "generate_mlx_metal_kernel",
    "lower_to_ir",
    "parse_source",
    "validate_compile_diagnostics",
    "validate_kernel_ir",
]
