"""kernel-lang compiler front-end, Contract v0.2 IR, diagnostics, and MSL codegen."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lang.ast import KernelDecl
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
) -> CompileResult:
    """Parse, validate, lower to Contract v0.2 IR, and generate mlx_metal_kernel MSL."""
    ast, diags = parse_source(source, filename=filename)
    if ast is None or diags.has_errors:
        return CompileResult(ok=False, ast=ast, ir=None, artifact=None, diagnostics=diags)

    ir = lower_to_ir(ast, diags, dtype_specialization=dtype_specialization)
    if ir is None or diags.has_errors:
        return CompileResult(ok=False, ast=ast, ir=None, artifact=None, diagnostics=diags)

    artifact = generate_mlx_metal_kernel(ir)
    return CompileResult(ok=True, ast=ast, ir=ir, artifact=artifact, diagnostics=diags)


def compile_file(
    path: str | Path,
    *,
    dtype_specialization: dict[str, str] | None = None,
) -> CompileResult:
    """Read and compile a .x kernel file from disk."""
    file_path = Path(path)
    source = file_path.read_text(encoding="utf-8")
    return compile_source(
        source,
        filename=str(file_path),
        dtype_specialization=dtype_specialization,
    )


__all__ = [
    "COMPILE_DIAGNOSTICS_CONTRACT_VERSION",
    "CONTRACT_VERSION",
    "CompileResult",
    "Diagnostic",
    "DiagnosticBag",
    "FixHint",
    "KernelDecl",
    "KernelIR",
    "MlxMetalKernelArtifact",
    "Span",
    "compile_file",
    "compile_source",
    "generate_mlx_metal_kernel",
    "lower_to_ir",
    "parse_source",
    "validate_compile_diagnostics",
    "validate_kernel_ir",
]
