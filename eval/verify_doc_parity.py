"""Verify +-5% word-count and token-count parity between the two eval arm docs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOC_A = REPO_ROOT / "eval" / "docs" / "kernel_lang_spec.md"
DEFAULT_DOC_B = REPO_ROOT / "eval" / "docs" / "mlx_metal_kernel_guide.md"
DEFAULT_PREREG = REPO_ROOT / "eval" / "preregistration.json"
DEFAULT_LOCAL_TOKENIZER = REPO_ROOT / "models" / "qwen3.5-9b-mlx-4bit" / "tokenizer.json"

# Deterministic cl100k-inspired regex tokenizer (works offline with zero external model files)
_REGEX_TOKEN_RE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d|[A-Za-z_][A-Za-z0-9_]*|[0-9]+(?:\.[0-9]+)?|[^\sA-Za-z0-9_]|\n+"""
)


def count_words(text: str) -> int:
    """Count whitespace-delimited words deterministically."""
    return len(text.split())


def count_regex_tokens(text: str) -> int:
    """Count deterministic regex subword/code tokens."""
    return len(_REGEX_TOKEN_RE.findall(text))


def count_hf_bpe_tokens(text: str, tokenizer_json: Path) -> int | None:
    """Count BPE tokens with HuggingFace `tokenizers` if local tokenizer.json is available."""
    if not tokenizer_json.exists():
        return None
    try:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]
    except ImportError:
        return None
    tok = Tokenizer.from_file(str(tokenizer_json))
    return len(tok.encode(text, add_special_tokens=False).ids)


def delta_pct(a: int, b: int) -> float:
    """Preregistration formula: abs(a - b) / max(a, b) * 100.0."""
    denom = max(a, b)
    if denom == 0:
        return 0.0
    return (abs(a - b) / float(denom)) * 100.0


def check_doc_parity(
    doc_a: Path = DEFAULT_DOC_A,
    doc_b: Path = DEFAULT_DOC_B,
    *,
    max_word_delta_pct: float = 5.0,
    max_token_delta_pct: float = 5.0,
    tokenizer_json: Path = DEFAULT_LOCAL_TOKENIZER,
) -> dict[str, Any]:
    """Compute word and token parity between doc_a and doc_b and evaluate +-5% gate."""
    text_a = doc_a.read_text(encoding="utf-8")
    text_b = doc_b.read_text(encoding="utf-8")

    words_a = count_words(text_a)
    words_b = count_words(text_b)
    word_delta = delta_pct(words_a, words_b)

    rx_a = count_regex_tokens(text_a)
    rx_b = count_regex_tokens(text_b)
    rx_delta = delta_pct(rx_a, rx_b)

    bpe_a = count_hf_bpe_tokens(text_a, tokenizer_json)
    bpe_b = count_hf_bpe_tokens(text_b, tokenizer_json)
    bpe_delta = delta_pct(bpe_a, bpe_b) if (bpe_a is not None and bpe_b is not None) else None

    word_ok = word_delta <= max_word_delta_pct
    rx_ok = rx_delta <= max_token_delta_pct
    bpe_ok = True if bpe_delta is None else (bpe_delta <= max_token_delta_pct)
    passed = word_ok and rx_ok and bpe_ok

    return {
        "passed": passed,
        "thresholds": {
            "max_word_count_delta_pct": max_word_delta_pct,
            "max_token_count_delta_pct": max_token_delta_pct,
        },
        "arms": {
            "kernel_lang": {
                "path": str(doc_a.relative_to(REPO_ROOT) if doc_a.is_relative_to(REPO_ROOT) else doc_a),
                "words": words_a,
                "regex_tokens": rx_a,
                "bpe_tokens": bpe_a,
                "chars": len(text_a),
            },
            "mlx_metal_kernel_raw_msl": {
                "path": str(doc_b.relative_to(REPO_ROOT) if doc_b.is_relative_to(REPO_ROOT) else doc_b),
                "words": words_b,
                "regex_tokens": rx_b,
                "bpe_tokens": bpe_b,
                "chars": len(text_b),
            },
        },
        "deltas": {
            "word_count_delta_pct": round(word_delta, 4),
            "regex_token_count_delta_pct": round(rx_delta, 4),
            "bpe_token_count_delta_pct": round(bpe_delta, 4) if bpe_delta is not None else None,
            "bpe_tokenizer": str(tokenizer_json.relative_to(REPO_ROOT)) if bpe_delta is not None else None,
        },
        "checks": {
            "word_count_within_5pct": word_ok,
            "regex_token_count_within_5pct": rx_ok,
            "bpe_token_count_within_5pct": bpe_ok,
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    a = report["arms"]["kernel_lang"]
    b = report["arms"]["mlx_metal_kernel_raw_msl"]
    d = report["deltas"]
    status = "PASS" if report["passed"] else "FAIL"
    lines = [
        f"# Equal-Length Documentation Parity Report ({status})",
        "",
        "Verifies `eval/preregistration.json#/protocol/equal_length_doc_protocol`: "
        "both arms must be within `±5.0%` word count AND `±5.0%` token count.",
        "",
        "| Metric | `kernel_lang` (`eval/docs/kernel_lang_spec.md`) | `mlx_metal_kernel_raw_msl` (`eval/docs/mlx_metal_kernel_guide.md`) | Delta (%) | Gate (`<= 5.0%`) |",
        "| --- | ---: | ---: | ---: | --- |",
        f"| Words | {a['words']} | {b['words']} | {d['word_count_delta_pct']:.4f}% | {'PASS' if report['checks']['word_count_within_5pct'] else 'FAIL'} |",
        f"| Deterministic Regex Tokens | {a['regex_tokens']} | {b['regex_tokens']} | {d['regex_token_count_delta_pct']:.4f}% | {'PASS' if report['checks']['regex_token_count_within_5pct'] else 'FAIL'} |",
    ]
    if d["bpe_token_count_delta_pct"] is not None:
        lines.append(
            f"| Local BPE Tokens (`{d['bpe_tokenizer']}`) | {a['bpe_tokens']} | {b['bpe_tokens']} | {d['bpe_token_count_delta_pct']:.4f}% | {'PASS' if report['checks']['bpe_token_count_within_5pct'] else 'FAIL'} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify +-5% word and token parity of eval docs.")
    parser.add_argument("--doc-a", type=Path, default=DEFAULT_DOC_A)
    parser.add_argument("--doc-b", type=Path, default=DEFAULT_DOC_B)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    args = parser.parse_args()

    prereg = json.loads(DEFAULT_PREREG.read_text(encoding="utf-8"))
    proto = prereg["protocol"]["equal_length_doc_protocol"]
    report = check_doc_parity(
        args.doc_a,
        args.doc_b,
        max_word_delta_pct=float(proto["max_word_count_delta_pct"]),
        max_token_delta_pct=float(proto["max_token_count_delta_pct"]),
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(render_markdown(report), encoding="utf-8")

    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
