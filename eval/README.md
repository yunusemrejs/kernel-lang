# kernel-lang Evaluation Preregistration (`v1.1`)

`eval/preregistration.json` locks the 20-task evaluation suite and measurement protocol on **Day 1 — before any `lang/` compiler code exists** — to prevent benchmark cherry-picking or post-hoc task tuning.

## Amendments

- **`v1.1` (`2027-01-01`, from `v1.0`):**
  - **Reason:** No paid API key.
  - **Model & runner re-pin:** `protocol.authoring_model.primary_model` re-pinned from `claude-sonnet-4-20250514` to `claude-sonnet-5-5-medium`, run through `agy` headless, using the same model for both arms.
  - **Agentic authoring & tool restriction:** Authoring is agentic via `agy`, with tools restricted to `compile` and `run`, the same for both arms.
  - **Run logging:** Log tokens and attempts per run as `agy` reports them.
  - **Unchanged:** Identical 20-task set, task definitions, shapes, tolerances, metrics, 3-attempt budget, and `±5%` equal-length documentation parity rules.

## Thermal Gating Disclosure

- **Active method:** `ProcessInfo.thermalState` only.
- **Unavailable:** GPU-frequency gating via `powermetrics` is unavailable on this host (no passwordless `sudo`).
- **Mitigation:** All performance runs use ABBA interleaving; any trial exceeding `max_allowed_thermal_state` is discarded and recorded in `thermal_report.discarded_throttled_runs`.

## Authoring & Logging Protocol

- **Authoring model:** Re-pinned in `v1.1` (`2027-01-01`, reason: no paid API key) from `claude-sonnet-4-20250514` to `claude-sonnet-5-5-medium`, run through `agy` headless — same model for both arms. Authoring is agentic via `agy` with tools restricted to `compile` and `run` (same for both arms), logging tokens and attempts per run as `agy` reports them (`temperature=0.0`, `top_p=1.0`, zero web/human edits).
- **Attempt budget:** Maximum **3 attempts** per task (`attempt_1`: zero-shot; `attempt_2..3`: repair from verbatim diagnostics and test receipts only).
- **Metrics:** `pass@1` and `pass@3` across `compile`, `correctness`, and `perf`; `input_tokens`/`output_tokens`/`total_tokens`; `iterations_to_pass`; paired ABBA median diff + 95% CI + M1 Pro roofline BFU/MFU.
- **Verbatim logging:** Mandatory append-only logging of every prompt, model response, compiler diagnostic JSON, correctness report, and benchmark trace with zero redaction or truncation.
- **Equal-length documentation parity:** Reference docs for `kernel_lang` and `mlx_metal_kernel_raw_msl` MUST be matched within **`±5%` word count AND `±5%` token count**, verified by script before running evaluations.
- **M0 scope note:** Running the raw-MSL authoring arm (or paid LLM API authoring trials) is explicitly skipped in M0; M0 preregisters the benchmark and validates the local measurement harness only.

## 20 Preregistered Kernel Tasks

| ID | Name | Category | Dtypes | Regime |
|---|---|---|---|---|
| T01 | `vec_add` | elementwise | fp32, fp16 | Memory-bound |
| T02 | `fused_silu_mul` | elementwise | fp32, fp16, bf16 | Memory-bound (fused) |
| T03 | `gelu_tanh_approx` | elementwise | fp32, fp16, bf16 | Memory-bound |
| T04 | `row_sum` | reduction | fp32, fp16 | Memory-bound |
| T05 | `row_max` | reduction | fp32, fp16 | Memory-bound |
| T06 | `row_l2_norm` | reduction | fp32, fp16 | Memory-bound (fused) |
| T07 | `softmax_last_axis` | softmax | fp32, fp16, bf16 | Memory-bound |
| T08 | `masked_causal_softmax` | softmax | fp32, fp16 | Memory-bound (fused) |
| T09 | `rmsnorm` | norm | fp32, fp16, bf16 | Memory-bound |
| T10 | `layernorm` | norm | fp32, fp16 | Memory-bound |
| T11 | `fused_residual_rmsnorm` | norm | fp32, fp16, bf16 | Memory-bound (fused) |
| T12 | `rope_neox` | rope | fp32, fp16 | Memory-bound |
| T13 | `rope_interleaved` | rope | fp32, fp16 | Memory-bound |
| T14 | `q4_group_dequant` | quantized | fp16, fp32 (u32 packed) | Memory-bound |
| T15 | `q4_group_matvec` | quantized | fp16, fp32 | Memory-bound (decode) |
| T16 | `flash_attn_decode_gqa` | attention | fp16, fp32 | Memory-bound (KV) |
| T17 | `flash_attn_prefill_causal` | attention | fp16, fp32 | Compute-bound (tiled) |
| T18 | `gemm_fp16_nt` | gemm | fp16 | Compute-bound (MMA) |
| T19 | `gemm_fp32_nn` | gemm | fp32 | Compute-bound (MMA) |
| T20 | `moe_topk_gather_weighted` | moe | fp32, fp16 | Memory-bound (fused) |
