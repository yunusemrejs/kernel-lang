"""Fixed deterministic prompts and prefill helpers shared across M5 audit, parity, and e2e timing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODEL_DIR = REPO_ROOT / "models" / "qwen3.5-9b-mlx-4bit"

SHORT_PROMPT_TEXT = (
    "Explain in clear technical detail how 4-bit affine group quantization with group size 64 "
    "stores packed weights, scales, and biases for matrix multiplication on Apple Silicon Metal GPUs, "
    "and why FP32 accumulation in simdgroup_matrix registers preserves numerical accuracy."
)

# Committed in-repo markdown sources used to build a deterministic 8192-token real-text perplexity slice.
PERPLEXITY_CORPUS_FILES: tuple[str, ...] = (
    "README.md",
    "results/m0/target.md",
    "results/m0/reprofile.md",
    "results/m1/summary.md",
    "results/m3/summary.md",
    "results/m4/summary.md",
    "results/m5/summary.md",
)


def load_model_vocab_and_layers(model_dir: Path = DEFAULT_MODEL_DIR) -> tuple[int, int]:
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text_cfg = cfg.get("text_config", cfg)
    vocab_size = int(text_cfg.get("vocab_size", 248320))
    n_layers = int(text_cfg.get("num_hidden_layers", 32))
    return vocab_size, n_layers


def make_profile_prompt_tokens(prompt_len: int, vocab_size: int) -> mx.array:
    """Exact deterministic prompt generator matching model/profile_mlxlm.py::_make_prompt_tokens."""
    low = min(1000, max(10, vocab_size // 10))
    span = min(20000, max(100, vocab_size - low - 100))
    ids = [low + ((i * 7919 + 104729) % span) for i in range(prompt_len)]
    return mx.array([ids], dtype=mx.int32)


def make_short_prompt_tokens(tokenizer: Any) -> tuple[mx.array, list[int]]:
    """Tokenize the fixed deterministic short prompt (~48 tokens)."""
    ids = list(tokenizer.encode(SHORT_PROMPT_TEXT))
    return mx.array([ids], dtype=mx.int32), ids


def make_perplexity_8k_tokens(tokenizer: Any, target_len: int = 8192) -> tuple[mx.array, dict[str, Any]]:
    """Build a deterministic 8192-token real-text slice strictly from committed in-repo docs."""
    chunks: list[str] = []
    used_files: list[str] = []
    for rel in PERPLEXITY_CORPUS_FILES:
        p = REPO_ROOT / rel
        if p.exists():
            chunks.append(p.read_text(encoding="utf-8"))
            used_files.append(rel)
    joined = "\n\n---\n\n".join(chunks)
    ids = list(tokenizer.encode(joined))
    if len(ids) < target_len:
        # Repeat deterministically only if corpus is shorter than target_len.
        reps = (target_len + len(ids) - 1) // len(ids)
        ids = (ids * reps)[:target_len]
    else:
        ids = ids[:target_len]
    return mx.array([ids], dtype=mx.int32), {
        "source_files": used_files,
        "corpus_chars": len(joined),
        "token_count": len(ids),
        "first_16_tokens": ids[:16],
        "last_16_tokens": ids[-16:],
    }


def build_parity_prompts(
    tokenizer: Any,
    model_dir: Path = DEFAULT_MODEL_DIR,
) -> dict[str, dict[str, Any]]:
    """Build the 3 fixed deterministic prompts: short (64), 1k (1024), and 8k (8192).

    Reuses model/profile_mlxlm.py::_make_prompt_tokens across all 3 lengths (matching
    profile_mlxlm.py's 64-token warmup, 1024-token 1k timing, and 8192-token 8k timing prompts).
    """
    vocab_size, _n_layers = load_model_vocab_and_layers(model_dir)
    p64_arr = make_profile_prompt_tokens(64, vocab_size)
    p1k_arr = make_profile_prompt_tokens(1024, vocab_size)
    p8k_arr = make_profile_prompt_tokens(8192, vocab_size)
    return {
        "short": {
            "name": "short",
            "tokens": p64_arr,
            "length": 64,
            "source": "model/profile_mlxlm.py::_make_prompt_tokens(64, vocab_size)",
            "first_8_tokens": [int(x) for x in p64_arr[0, :8].tolist()],
        },
        "1k": {
            "name": "1k",
            "tokens": p1k_arr,
            "length": 1024,
            "source": "model/profile_mlxlm.py::_make_prompt_tokens(1024, vocab_size)",
            "first_8_tokens": [int(x) for x in p1k_arr[0, :8].tolist()],
        },
        "8k": {
            "name": "8k",
            "tokens": p8k_arr,
            "length": 8192,
            "source": "model/profile_mlxlm.py::_make_prompt_tokens(8192, vocab_size)",
            "first_8_tokens": [int(x) for x in p8k_arr[0, :8].tolist()],
        },
    }


def prefill_prompt_chunked(
    model: Any,
    prompt_ids: mx.array,
    cache: Any,
    prefill_step_size: int = 512,
) -> mx.array:
    """Run prompt prefill matching model/profile_mlxlm.py::_prefill_prompt and mlx_lm.generate_step."""
    seq_len = int(prompt_ids.shape[1])
    pos = 0
    while seq_len - pos > 1:
        n_to_process = min(prefill_step_size, (seq_len - pos) - 1)
        chunk = prompt_ids[:, pos : pos + n_to_process]
        model(chunk, cache=cache)
        mx.eval([c.state for c in cache])
        mx.clear_cache()
        pos += n_to_process
    last_tok = prompt_ids[:, -1:]
    logits = model(last_tok, cache=cache)
    return logits
