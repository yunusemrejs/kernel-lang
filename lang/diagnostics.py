"""Structured JSON compiler diagnostics matching lang/contract/v0.2.json."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any

CONTRACT_VERSION = "0.2"
CONTRACT_PATH = Path(__file__).resolve().parent / "contract" / "v0.2.json"

_DIAG_CODE_RE = re.compile(r"^KL[EWN][0-9]{4}$")
_VALID_SEVERITIES = frozenset({"error", "warning", "note"})
_VALID_TARGETS = frozenset({"mlx_metal_kernel", "ggml_metal_shim"})


def _load_diag_contract_version() -> str:
    """Read compile_diagnostics.properties.contract_version.const from v0.2.json as written."""
    data = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    const_val = (
        data["cli_schema"]["compile_diagnostics"]["properties"]["contract_version"].get("const")
    )
    return str(const_val) if const_val is not None else CONTRACT_VERSION


COMPILE_DIAGNOSTICS_CONTRACT_VERSION: str = _load_diag_contract_version()


@dataclass(frozen=True)
class Span:
    """1-indexed inclusive-start, exclusive/inclusive-end source span."""

    file: str
    line: int
    col: int
    end_line: int
    end_col: int

    def __post_init__(self) -> None:
        if self.line < 1 or self.col < 1 or self.end_line < 1 or self.end_col < 1:
            raise ValueError(
                f"Span coordinates must be >= 1, got ({self.line}, {self.col})..({self.end_line}, {self.end_col})"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file,
            "line": self.line,
            "col": self.col,
            "end_line": self.end_line,
            "end_col": self.end_col,
        }

    def merge(self, other: Span) -> Span:
        """Return minimal span covering both self and other."""
        start_line, start_col = min((self.line, self.col), (other.line, other.col))
        end_line, end_col = max((self.end_line, self.end_col), (other.end_line, other.end_col))
        return Span(
            file=self.file,
            line=start_line,
            col=start_col,
            end_line=end_line,
            end_col=end_col,
        )


@dataclass(frozen=True)
class FixHint:
    """Actionable fix suggestion, optionally carrying an exact text replacement + span."""

    summary: str
    replacement: str | None = None
    span: Span | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"summary": self.summary}
        if self.replacement is not None:
            out["replacement"] = self.replacement
        if self.span is not None:
            out["span"] = self.span.to_dict()
        return out


@dataclass(frozen=True)
class Diagnostic:
    """Single structured compiler diagnostic conforming to cli_schema.compile_diagnostics."""

    severity: str
    code: str
    message: str
    span: Span
    fix_hints: tuple[FixHint | str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.severity not in _VALID_SEVERITIES:
            raise ValueError(f"Invalid diagnostic severity: {self.severity!r}")
        if not _DIAG_CODE_RE.match(self.code):
            raise ValueError(f"Invalid diagnostic code {self.code!r}; must match ^KL[EWN][0-9]{{4}}$")
        if not self.message:
            raise ValueError("Diagnostic message must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        serialized_hints: list[Any] = [
            h.to_dict() if isinstance(h, FixHint) else str(h) for h in self.fix_hints
        ]
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "span": self.span.to_dict(),
            "fix_hints": serialized_hints,
        }


class DiagnosticBag:
    """Mutable collector of compiler diagnostics with schema-valid JSON export."""

    def __init__(self, target: str = "mlx_metal_kernel") -> None:
        if target not in _VALID_TARGETS:
            raise ValueError(f"Invalid codegen target: {target!r}")
        self.target = target
        self._items: list[Diagnostic] = []

    def add(self, diag: Diagnostic) -> None:
        self._items.append(diag)

    def error(
        self,
        code: str,
        message: str,
        span: Span,
        fix_hints: list[FixHint | str] | tuple[FixHint | str, ...] = (),
    ) -> None:
        self._items.append(
            Diagnostic(
                severity="error",
                code=code,
                message=message,
                span=span,
                fix_hints=tuple(fix_hints),
            )
        )

    def warning(
        self,
        code: str,
        message: str,
        span: Span,
        fix_hints: list[FixHint | str] | tuple[FixHint | str, ...] = (),
    ) -> None:
        self._items.append(
            Diagnostic(
                severity="warning",
                code=code,
                message=message,
                span=span,
                fix_hints=tuple(fix_hints),
            )
        )

    def note(
        self,
        code: str,
        message: str,
        span: Span,
        fix_hints: list[FixHint | str] | tuple[FixHint | str, ...] = (),
    ) -> None:
        self._items.append(
            Diagnostic(
                severity="note",
                code=code,
                message=message,
                span=span,
                fix_hints=tuple(fix_hints),
            )
        )

    @property
    def items(self) -> tuple[Diagnostic, ...]:
        return tuple(self._items)

    @property
    def has_errors(self) -> bool:
        return any(d.severity == "error" for d in self._items)

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "contract_version": COMPILE_DIAGNOSTICS_CONTRACT_VERSION,
            "ok": not self.has_errors,
            "target": self.target,
            "diagnostics": [d.to_dict() for d in self._items],
        }
        validate_compile_diagnostics(payload)
        return payload

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_payload(), indent=indent)


def _validate_span_dict(span: Any, ctx: str) -> None:
    if not isinstance(span, dict):
        raise ValueError(f"{ctx} must be an object")
    for key in ("file", "line", "col", "end_line", "end_col"):
        if key not in span:
            raise ValueError(f"{ctx} missing required key {key!r}")
    if not isinstance(span["file"], str):
        raise ValueError(f"{ctx}.file must be a string")
    for key in ("line", "col", "end_line", "end_col"):
        val = span[key]
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"{ctx}.{key} must be an integer >= 1, got {val!r}")


def validate_compile_diagnostics(payload: dict[str, Any]) -> None:
    """Strictly validate a compile_diagnostics JSON object against lang/contract/v0.2.json."""
    if not isinstance(payload, dict):
        raise ValueError(f"compile_diagnostics must be an object, got {type(payload).__name__}")
    for key in ("contract_version", "ok", "diagnostics"):
        if key not in payload:
            raise ValueError(f"compile_diagnostics missing required key {key!r}")
    if payload["contract_version"] != COMPILE_DIAGNOSTICS_CONTRACT_VERSION:
        raise ValueError(
            f"compile_diagnostics.contract_version must be {COMPILE_DIAGNOSTICS_CONTRACT_VERSION!r}, "
            f"got {payload['contract_version']!r}"
        )
    if not isinstance(payload["ok"], bool):
        raise ValueError(f"compile_diagnostics.ok must be a bool, got {payload['ok']!r}")
    if "target" in payload and payload["target"] not in _VALID_TARGETS:
        raise ValueError(f"compile_diagnostics.target invalid: {payload['target']!r}")

    diags = payload["diagnostics"]
    if not isinstance(diags, list):
        raise ValueError("compile_diagnostics.diagnostics must be a list")

    for idx, item in enumerate(diags):
        ctx = f"diagnostics[{idx}]"
        if not isinstance(item, dict):
            raise ValueError(f"{ctx} must be an object")
        for key in ("severity", "code", "message", "span", "fix_hints"):
            if key not in item:
                raise ValueError(f"{ctx} missing required key {key!r}")
        if item["severity"] not in _VALID_SEVERITIES:
            raise ValueError(f"{ctx}.severity invalid: {item['severity']!r}")
        if not isinstance(item["code"], str) or not _DIAG_CODE_RE.match(item["code"]):
            raise ValueError(f"{ctx}.code invalid: {item['code']!r}")
        if not isinstance(item["message"], str) or not item["message"]:
            raise ValueError(f"{ctx}.message must be a non-empty string")
        _validate_span_dict(item["span"], f"{ctx}.span")

        hints = item["fix_hints"]
        if not isinstance(hints, list):
            raise ValueError(f"{ctx}.fix_hints must be a list")
        for hidx, hint in enumerate(hints):
            hctx = f"{ctx}.fix_hints[{hidx}]"
            if isinstance(hint, str):
                continue
            if not isinstance(hint, dict) or "summary" not in hint:
                raise ValueError(f"{hctx} must be a string or an object with 'summary'")
            if not isinstance(hint["summary"], str):
                raise ValueError(f"{hctx}.summary must be a string")
            if "replacement" in hint and not isinstance(hint["replacement"], str):
                raise ValueError(f"{hctx}.replacement must be a string")
            if "span" in hint:
                _validate_span_dict(hint["span"], f"{hctx}.span")
