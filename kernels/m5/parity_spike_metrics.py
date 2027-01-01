"""Pure numerical/cache-comparison helpers for the M5 8k step-45 spike investigation."""

from __future__ import annotations

import math
from typing import Any

import mlx.core as mx
import numpy as np

from kernels.m5.run_m5_parity_steps import compare_step_logits, top2_metrics

DETAIL_STEPS: tuple[int, ...] = (43, 44, 45, 46, 47)
SPIKE_STEP = 45

ENTROPY_DEFINITION = (
    "Shannon entropy of the full-vocabulary softmax distribution p_i = exp(z_i - logsumexp(z)) "
    "over all V vocabulary logits in float64: H_nats = -sum_{i=0}^{V-1} p_i * ln(p_i) (units: nats, "
    "natural logarithm, with 0*ln(0) = 0) and H_bits = H_nats / ln(2) (units: bits, base-2 logarithm); "
    "effective vocabulary size / perplexity is exp(H_nats)."
)

CACHE_REL_DIFF_DEFINITION = (
    "For each active post-prefill cache tensor (for KVCache: keys[..., :offset, :] and "
    "values[..., :offset, :] strictly excluding unused pre-allocated capacity beyond offset; "
    "for ArraysCache: each non-None slot [conv_state, recurrent_state]), let S be the stock tensor "
    "and P be the patched tensor converted to float64. "
    "max_abs = max(|P - S|); "
    "rel_l2 = ||P - S||_2 / max(||S||_2, 1e-12); "
    "rel_max_abs = max(|P - S|) / max(max(|S|), 1e-12)."
)


def softmax_distribution_stats(logits: np.ndarray) -> dict[str, Any]:
    """Compute float64 softmax probabilities, Shannon entropy (nats & bits), and logit stats."""
    z = np.asarray(logits, dtype=np.float64).reshape(-1)
    if z.size < 2:
        raise ValueError(f"Expected logit vector of length >= 2, got {z.size}")

    z_max = float(np.max(z))
    shifted = z - z_max
    log_sum_exp = z_max + float(np.log(np.sum(np.exp(shifted))))
    log_p = z - log_sum_exp
    p = np.exp(log_p)

    mask = p > 0.0
    entropy_nats = float(-np.sum(p[mask] * log_p[mask]))
    if entropy_nats < 0.0 and entropy_nats > -1e-12:
        entropy_nats = 0.0
    entropy_bits = float(entropy_nats / math.log(2.0))

    t2 = top2_metrics(logits)
    top1_idx = t2["top1"]
    top2_idx = t2["top2"]

    return {
        "vocab_size": int(z.size),
        "top1": top1_idx,
        "top2": top2_idx,
        "top1_logit": t2["top1_logit"],
        "top2_logit": t2["top2_logit"],
        "margin": t2["margin"],
        "bf16_ulp": t2["bf16_ulp"],
        "margin_in_ulps": t2["margin_in_ulps"],
        "low_margin_flagged": t2["low_margin_flagged"],
        "top1_prob": float(p[top1_idx]),
        "top2_prob": float(p[top2_idx]),
        "entropy_nats": entropy_nats,
        "entropy_bits": entropy_bits,
        "effective_vocab_size": float(math.exp(entropy_nats)),
        "max_possible_entropy_nats": float(math.log(z.size)),
        "max_possible_entropy_bits": float(math.log2(z.size)),
        "logit_min": float(np.min(z)),
        "logit_max": z_max,
        "logit_mean": float(np.mean(z)),
        "logit_std": float(np.std(z)),
        "logit_l2_norm": float(np.linalg.norm(z)),
        "_probs": p,
        "_log_probs": log_p,
    }


def _strip_private(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def _decode_token_safe(tokenizer: Any | None, token_id: int) -> str | None:
    if tokenizer is None:
        return None
    try:
        return repr(tokenizer.decode([int(token_id)]))
    except Exception:
        return None


def compare_logit_pair_detailed(
    step_idx: int,
    ref_logits: np.ndarray,
    cand_logits: np.ndarray,
    *,
    ref_input_token: int | None,
    cand_input_token: int | None,
    tokenizer: Any | None = None,
    top_k_diffs: int = 5,
    include_distribution_stats: bool = False,
) -> dict[str, Any]:
    """Compare two logit vectors (ref vs cand), capturing bit-identity, max-diff vocab idx, and optional entropy."""
    base = compare_step_logits(
        step_idx,
        ref_logits,
        cand_logits,
        stock_input_token=ref_input_token,
        patched_input_token=cand_input_token,
    )
    r32 = np.asarray(ref_logits, dtype=np.float32).reshape(-1)
    c32 = np.asarray(cand_logits, dtype=np.float32).reshape(-1)
    bit_identical = bool(np.array_equal(r32, c32))

    r64 = r32.astype(np.float64)
    c64 = c32.astype(np.float64)
    signed_diff = c64 - r64
    abs_diff = np.abs(signed_diff)
    max_idx = int(np.argmax(abs_diff))

    base["bit_identical"] = bit_identical
    base["max_abs_vocab_idx"] = max_idx
    base["max_abs_ref_logit"] = float(r64[max_idx])
    base["max_abs_cand_logit"] = float(c64[max_idx])
    base["max_abs_signed_diff"] = float(signed_diff[max_idx])
    base["signed_diff_mean"] = float(np.mean(signed_diff))
    base["signed_diff_std"] = float(np.std(signed_diff))

    rc = r64 - float(np.mean(r64))
    cc = c64 - float(np.mean(c64))
    c_denom = float(np.linalg.norm(rc)) * float(np.linalg.norm(cc))
    base["centered_cosine_similarity"] = float(np.dot(rc, cc) / max(c_denom, 1e-12))

    if include_distribution_stats:
        r_dist = softmax_distribution_stats(r32)
        c_dist = softmax_distribution_stats(c32)
        rp = r_dist["_probs"]
        cp = c_dist["_probs"]
        rlogp = r_dist["_log_probs"]
        clogp = c_dist["_log_probs"]

        mask_r = rp > 0.0
        kl_ref_to_cand = float(np.sum(rp[mask_r] * (rlogp[mask_r] - clogp[mask_r])))
        tv_dist = float(0.5 * np.sum(np.abs(cp - rp)))
        max_prob_diff_idx = int(np.argmax(np.abs(cp - rp)))

        k = min(top_k_diffs, abs_diff.size)
        if k > 0:
            part = np.argpartition(abs_diff, -k)[-k:]
            top_indices = sorted(
                (int(i) for i in part),
                key=lambda i: (-float(abs_diff[i]), i),
            )
        else:
            top_indices = []

        top_diff_entries: list[dict[str, Any]] = []
        for idx in top_indices:
            ref_rank = int(np.sum(r64 > r64[idx]))
            cand_rank = int(np.sum(c64 > c64[idx]))
            top_diff_entries.append(
                {
                    "vocab_idx": idx,
                    "token_text": _decode_token_safe(tokenizer, idx),
                    "ref_logit": float(r64[idx]),
                    "cand_logit": float(c64[idx]),
                    "signed_diff": float(signed_diff[idx]),
                    "abs_diff": float(abs_diff[idx]),
                    "ref_rank": ref_rank,
                    "cand_rank": cand_rank,
                    "ref_prob": float(rp[idx]),
                    "cand_prob": float(cp[idx]),
                }
            )

        base["max_abs_token_text"] = _decode_token_safe(tokenizer, max_idx)
        base["ref_top1_token_text"] = _decode_token_safe(tokenizer, r_dist["top1"])
        base["ref_top2_token_text"] = _decode_token_safe(tokenizer, r_dist["top2"])
        base["cand_top1_token_text"] = _decode_token_safe(tokenizer, c_dist["top1"])
        base["cand_top2_token_text"] = _decode_token_safe(tokenizer, c_dist["top2"])
        base["ref_distribution"] = _strip_private(r_dist)
        base["cand_distribution"] = _strip_private(c_dist)
        base["prob_tv_distance"] = tv_dist
        base["prob_max_abs_diff"] = float(np.abs(cp[max_prob_diff_idx] - rp[max_prob_diff_idx]))
        base["prob_max_abs_diff_vocab_idx"] = max_prob_diff_idx
        base["kl_ref_to_cand_nats"] = kl_ref_to_cand
        base["top_abs_diff_tokens"] = top_diff_entries

    return base


def extract_active_cache_tensors(cache_obj: Any) -> list[dict[str, Any]]:
    """Extract active post-prefill tensors from a layer cache, excluding unused capacity beyond offset."""
    cls_name = type(cache_obj).__name__
    tensors: list[dict[str, Any]] = []

    if hasattr(cache_obj, "keys") and hasattr(cache_obj, "values") and hasattr(cache_obj, "offset"):
        offset = int(cache_obj.offset)
        for name in ("keys", "values"):
            arr = getattr(cache_obj, name)
            if arr is None:
                continue
            alloc_shape = tuple(int(s) for s in arr.shape)
            allocated_cap = int(arr.shape[2]) if arr.ndim >= 3 else None
            active = arr[..., :offset, :] if (arr.ndim >= 3 and offset < arr.shape[2]) else arr
            tensors.append(
                {
                    "cache_type": cls_name,
                    "tensor_name": name,
                    "offset": offset,
                    "allocated_capacity": allocated_cap,
                    "allocated_shape": list(alloc_shape),
                    "active_shape": list(int(s) for s in active.shape),
                    "excluded_unused_tokens": (allocated_cap - offset) if allocated_cap is not None else 0,
                    "dtype": str(active.dtype),
                    "array": active,
                }
            )
    elif hasattr(cache_obj, "cache") and isinstance(cache_obj.cache, list):
        slot_names = {0: "conv_state", 1: "recurrent_state"}
        for slot_idx, arr in enumerate(cache_obj.cache):
            if arr is None:
                continue
            shape = list(int(s) for s in arr.shape)
            tensors.append(
                {
                    "cache_type": cls_name,
                    "tensor_name": slot_names.get(slot_idx, f"slot_{slot_idx}"),
                    "offset": None,
                    "allocated_capacity": None,
                    "allocated_shape": shape,
                    "active_shape": shape,
                    "excluded_unused_tokens": 0,
                    "dtype": str(arr.dtype),
                    "array": arr,
                }
            )
    else:
        raise TypeError(f"Unsupported cache object type: {cls_name}")

    return tensors


def compare_tensor_pair_f64(ref_arr: np.ndarray, cand_arr: np.ndarray, *, eps: float = 1e-12) -> dict[str, Any]:
    """Compare two active tensors in float64 using max_abs, rel_l2, and rel_max_abs."""
    r = np.asarray(ref_arr, dtype=np.float64)
    c = np.asarray(cand_arr, dtype=np.float64)
    if r.shape != c.shape:
        raise ValueError(f"Tensor shape mismatch: ref={r.shape} vs cand={c.shape}")

    bit_identical = bool(np.array_equal(np.asarray(ref_arr), np.asarray(cand_arr)))
    diff = c - r
    abs_diff = np.abs(diff)
    max_abs = float(np.max(abs_diff)) if abs_diff.size else 0.0
    mean_abs = float(np.mean(abs_diff)) if abs_diff.size else 0.0
    diff_l2 = float(np.linalg.norm(diff))
    ref_l2 = float(np.linalg.norm(r))
    ref_max_abs = float(np.max(np.abs(r))) if r.size else 0.0
    rel_l2 = float(diff_l2 / max(ref_l2, eps))
    rel_max_abs = float(max_abs / max(ref_max_abs, eps))

    return {
        "bit_identical": bit_identical,
        "numel": int(r.size),
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "diff_l2": diff_l2,
        "ref_l2": ref_l2,
        "ref_max_abs": ref_max_abs,
        "rel_l2": rel_l2,
        "rel_max_abs": rel_max_abs,
    }


def compare_prefill_caches(ref_cache: list[Any], cand_cache: list[Any]) -> dict[str, Any]:
    """Compare all layers' active post-prefill KV/recurrent state tensors (ref vs cand)."""
    if len(ref_cache) != len(cand_cache):
        raise ValueError(f"Cache length mismatch: {len(ref_cache)} vs {len(cand_cache)}")

    layers_out: list[dict[str, Any]] = []
    worst_overall: dict[str, Any] | None = None
    worst_by_type: dict[str, dict[str, Any]] = {}
    all_bit_identical = True

    for layer_idx, (rc, cc) in enumerate(zip(ref_cache, cand_cache)):
        r_tensors = extract_active_cache_tensors(rc)
        c_tensors = extract_active_cache_tensors(cc)
        if len(r_tensors) != len(c_tensors):
            raise ValueError(f"Layer {layer_idx} tensor count mismatch: {len(r_tensors)} vs {len(c_tensors)}")

        layer_type = r_tensors[0]["cache_type"] if r_tensors else type(rc).__name__
        tensor_records: list[dict[str, Any]] = []

        for rt, ct in zip(r_tensors, c_tensors):
            if rt["tensor_name"] != ct["tensor_name"] or rt["active_shape"] != ct["active_shape"]:
                raise ValueError(
                    f"Layer {layer_idx} mismatch: {rt['tensor_name']}/{rt['active_shape']} vs "
                    f"{ct['tensor_name']}/{ct['active_shape']}"
                )
            r_np = np.asarray(rt["array"].astype(mx.float32), dtype=np.float32)
            c_np = np.asarray(ct["array"].astype(mx.float32), dtype=np.float32)
            stats = compare_tensor_pair_f64(r_np, c_np)
            del r_np, c_np

            all_bit_identical = all_bit_identical and stats["bit_identical"]
            rec = {
                "layer": layer_idx,
                "cache_type": rt["cache_type"],
                "tensor_name": rt["tensor_name"],
                "dtype": rt["dtype"],
                "offset": rt["offset"],
                "allocated_capacity": rt["allocated_capacity"],
                "allocated_shape": rt["allocated_shape"],
                "active_shape": rt["active_shape"],
                "excluded_unused_tokens": rt["excluded_unused_tokens"],
                **stats,
            }
            tensor_records.append(rec)

            if worst_overall is None or rec["max_abs"] > worst_overall["max_abs"]:
                worst_overall = rec
            tkey = f"{rec['cache_type']}.{rec['tensor_name']}"
            if tkey not in worst_by_type or rec["rel_l2"] > worst_by_type[tkey]["rel_l2"]:
                worst_by_type[tkey] = rec

        layers_out.append({"layer": layer_idx, "cache_type": layer_type, "tensors": tensor_records})

    return {
        "num_layers": len(layers_out),
        "all_bit_identical": all_bit_identical,
        "worst_by_max_abs": worst_overall,
        "worst_by_tensor_type_rel_l2": worst_by_type,
        "layers": layers_out,
    }
