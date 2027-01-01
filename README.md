# kernel-lang (Apple Silicon Metal)

An agent-first GPU kernel language targeting Apple Silicon Metal, built around versioned contracts, statistically gated ABBA benchmarking, and roofline-driven target selection on real local LLMs.

> **Thermal & Memory Gating Disclosure:** Thermal gating: `ProcessInfo.thermalState` only; GPU-frequency gating via `powermetrics` is unavailable (no passwordless sudo). On 16 GB unified memory, active OS/app swap churn is monitored per trial via `memory_pressure -Q` and `sysctl vm.swapusage`; trials exceeding the documented `64.0 MB` swap-growth threshold or hitting `critical` memory pressure are discarded and logged in `discarded_swap_runs`, with raw before/after swap recorded on every trial.

---

## Hardware & Environment ([`machine.json`](./machine.json))

- **Machine:** MacBook Pro (`MacBookPro18,1`), **Apple M1 Pro**
- **CPU / GPU:** 10 CPU cores (`8P + 2E`), 16-core Apple7 GPU (`Metal 4`, `B_peak = 200 GB/s`, `F_peak = 5.3 TFLOP/s` FP16/BF16)
- **Memory & OS:** 16 GB unified RAM, macOS `27.3.1` (build `26C91`), Python `3.13.13`, `mlx==0.33.0`, `mlx-lm==0.32.2`, `numpy==2.6.0`, `pytest==9.2.0`
- **Disk:** `460 GiB` total (`~65–67 GiB` free after downloading both `Qwen3.5-9B` artifacts into gitignored `models/`)
- **Caveats:**
  - `powermetrics` GPU-frequency gating is unavailable (no passwordless sudo); thermal gating uses compiled Swift `harness/bin/thermal_probe` (`ProcessInfo.thermalState`) only.
  - PyTorch/MPS was skipped during setup because the `torch-2.16.0` macOS arm64 wheel alone (`125.01 MB` compressed) exceeded the `< 400 MB` unpacked budget on initial disk headroom; MLX `0.33.0` native Metal is used.

---

## Versioned Contracts & Day-1 Eval Pre-Registration

- **Active Contract (`v0.2`):** [`lang/contract/v0.2.json`](./lang/contract/v0.2.json) (summary in [`lang/contract/README.md`](./lang/contract/README.md)) — adds mandatory `memory_report` / swap-growth gating fields to `benchmark_result` and freezes `codegen_abi.frozen_target` to **`mlx_metal_kernel`** (`mx.fast.metal_kernel` body-only MSL) targeting `quantized_matmul_4bit_affine_prefill_gemm`. Pinned as `CONTRACT_VERSION = "0.2"` in `harness/`, `kernels/`, and `model/`.
- **Frozen Historical Contract (`v0.1`):** [`lang/contract/v0.1.json`](./lang/contract/v0.1.json) — preserved untouched from M0 Run 1.
- **Day-1 Eval Pre-Registration:** [`eval/preregistration.json`](./eval/preregistration.json) & [`eval/README.md`](./eval/README.md) — committed prior to any compiler implementation at commit **`b6d58d4`** (`20` concrete kernel tasks, `3`-attempt budget, `pass@1`/`pass@3`, verbatim logging, `±5%` equal-length doc parity protocol).

---

## M0 Harness Checkpoints (`results/m0/`)

All stats use paired ABBA interleaving, analytic Student-$t$ 95% CIs (`student_t_95_mean`), and exact truncation (`fmt_trunc`, 4 decimals, never rounding up).

| Checkpoint | Contract | Verdict | Valid / Disc. Thermal / Disc. Swap | Arm A Med (ms) | Arm B Med (ms) | Paired Diff (%) | 95% CI (%) | Report |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **(a) Run-1 A/A Softmax** `(1024, 4096) fp32` | `0.1` | **PASS** | `30 / 0 / n/a` | `0.2097` | `0.2071` | `-0.5936%` | `[-1.9970%, 0.8096%]` (hw `1.4033%`) | [`aa_softmax.md`](./results/m0/aa_softmax.md) |
| **(b) Run-1 Injected ~5% Slowdown** (`+51` rows) | `0.1` | **PASS** | `30 / 0 / n/a` | `0.2121` | `0.2220` | `5.0554%` | `[3.5967%, 6.5141%]` | [`injected_slowdown.md`](./results/m0/injected_slowdown.md) |
| **(c) Run-1 Live Thermal Throttling** (10C+16G burn) | `0.1` | **PASS** | `0 / 5 / n/a` (`fair`, `65.5s`) | `0.0000` | `0.0000` | `0.0000%` | `[0.0000%, 0.0000%]` | [`thermal_throttle.md`](./results/m0/thermal_throttle.md) |
| **(a') Memory-Gated A/A Softmax** (`64.0 MB` swap gate) | `0.2` | **PASS** | `30 / 0 / 2` | `0.2101` | `0.2076` | `-1.1122%` | `[-2.3450%, 0.1205%]` (hw `1.2328%`) | [`aa_softmax_memgate.md`](./results/m0/aa_softmax_memgate.md) |
| **(b') Memory-Gated Injected ~5% Slowdown** (`+51` rows) | `0.2` | **PASS** | `30 / 0 / 2` | `0.2228` | `0.2377` | `6.6051%` | `[4.6201%, 8.5902%]` | [`injected_slowdown_memgate.md`](./results/m0/injected_slowdown_memgate.md) |

---

## M0 Target Model & Profiling Summary ([`results/m0/target.md`](./results/m0/target.md))

- **Chosen Target Model:** **`Qwen3.5-9B`** (32-layer hybrid: `24` GatedDeltaNet linear-attention + `8` full GQA layers; fits 16 GB RAM at `5.52–5.94 GiB` MLX peak; shortlisted against `Ornith-1.5-9B`, `gemma-4-12b-it`, and rejected `Inkling-2-Mini`).
- **Runtime Comparison (`llama.cpp` Metal source build `6ea86e8` `Q4_K_M` `5.0656 bpw` `5.6805 GB` vs `mlx-lm` `0.32.2` `4-bit affine g=64` `4.5014 bpw` text `5.9502 GB` safetensors, each tool's native timing):**
  - **Prefill:** `llama.cpp` leads `mlx-lm` by **`1.51x` at 1k** (`237.37` vs `157.27 tok/s`) and **`1.36x` median / `1.66x` mean at 8k** (`194.91`/`200.91` vs `142.90`/`120.70 tok/s`).
  - **Decode:** `mlx-lm` leads `llama.cpp` by **`1.56x` at 1k** (`29.21` vs `18.73 tok/s`) and **`1.53x` median at 8k** (`25.77` vs `16.85 tok/s`).
- **Per-Op Bottleneck & Frozen Target:** On Apple M1 Pro, `mlx-lm` 4-bit affine **`quantized_matmul`** accounts for **`94.12%` of 1k prefill** and **`90.93%` of 8k prefill** while reaching only **`49.46%`–`52.03%` MFU** (`2.62–2.76 TFLOP/s`), whereas `linear_attention_recurrence` is only `4.00%`–`4.37%`. Accordingly, Contract `v0.2` freezes `codegen_abi` to **`mlx_metal_kernel`** targeting 4-bit affine `quantized_matmul` prefill GEMM. Full tables, swap/thermal flags, and raw data are in [`results/m0/target.md`](./results/m0/target.md) and [`results/m0/target_profile.json`](./results/m0/target_profile.json).

---

## M1 Compiler, CLI & Checkpoints (`lang/`, `kernels/m1/`, `results/m1/`)

M1 implements the `.x` kernel language core (lexer, parser, semantic checker, Contract `v0.2` IR, structured JSON diagnostics with spans and fix hints), body-only MSL codegen targeting the frozen `mlx_metal_kernel` ABI (`mx.fast.metal_kernel`), and the `run` CLI.

### Running M1

```bash
# Compile a kernel and inspect body-only MSL or JSON diagnostics
.venv/bin/python -m lang compile kernels/m1/vec_add.x --emit-msl
.venv/bin/python -m lang compile kernels/m1/row_sum.x --json --emit-ir

# Compile, check correctness across Contract v0.2 shapes (1, 7, 15, 31, 33, ...) and dtypes, and run ABBA benchmarks
.venv/bin/python -m lang run kernels/m1/vec_add.x --ref kernels/m1/vec_add_ref.py --dtype fp32 --dtype fp16
.venv/bin/python -m lang run kernels/m1/row_sum.x --ref kernels/m1/row_sum_ref.py --dtype fp32 --dtype fp16

# Verify equal-length eval documentation parity (+-5% word count and token count)
.venv/bin/python eval/verify_doc_parity.py --json-out results/m1/doc_parity.json --md-out results/m1/doc_parity.md
```

- **M1 Benchmark & Correctness Summary:** [`results/m1/summary.md`](./results/m1/summary.md) (`vec_add` T01 & `row_sum` T04 both `30/30` PASS across `fp32`, `fp16`, `bf16`; ABBA 25-trial Student-$t$ 95% CIs; `0.00 MB` swap growth; `ProcessInfo.thermalState = nominal`).
- **Eval Prep (no eval executed):** `eval/preregistration.json` (amendment `v1.1`, dated `2027-01-01`, reason: no paid API key) pins `protocol.authoring_model.primary_model = "claude-sonnet-5-5-medium"` via `agy` headless; equal-length arm docs [`eval/docs/kernel_lang_spec.md`](./eval/docs/kernel_lang_spec.md) and [`eval/docs/mlx_metal_kernel_guide.md`](./eval/docs/mlx_metal_kernel_guide.md) pass `±5%` word/token parity ([`results/m1/doc_parity.md`](./results/m1/doc_parity.md)).
- **Odd-Shape Terminal Capture:** [`results/m1/run_odd_shape.gif`](./results/m1/run_odd_shape.gif) & [`results/m1/run_odd_shape_transcript.txt`](./results/m1/run_odd_shape_transcript.txt).

---

## M4 Dense GEMM Checkpoints (`results/m4/`)

- **Performance Label:** **dense GEMM is 14-21% slower than MLX** across Qwen3.5-9B prefill shapes (`M=512, 2048` in `fp16`/`bf16`, `+14.07%` to `+20.75%` paired ABBA diff vs `mx.matmul`; `3.70–3.96 TFLOP/s` / `69.9%–74.8%` MFU in `fp16` and `3.04–3.31 TFLOP/s` / `57.4%–62.5%` MFU in `bf16`; `0.00 MB` swap growth; `ProcessInfo.thermalState = nominal`, with `powermetrics` GPU-frequency gating unavailable due to no passwordless sudo).
- **Explicit Scope Disclosure:** M4 benchmarks **dense `fp16` and `bf16` GEMMs** (2D blocked threadgroup tiles + `simdgroup_matrix` 8x8 MMA vs native MLX `mx.matmul`), **not** the 4-bit quantized `quantized_matmul` op.
- **Correctness & Autotuner:** `48/48` odd/small Contract `v0.2` shapes and `18/18` Qwen3.5-9B dense projections pass (`FP32` accumulation); the GEMM autotuner reaches `98.67%` (`fp16`, `17/32` evals) and `100.00%` (`bf16`, `15/27` evals) of the exhaustive grid optimum. Full tables, `llama.cpp` reference notes, and Apple7 hardware findings are in [`results/m4/summary.md`](./results/m4/summary.md).

---

## M5 4-Bit Affine QMM & End-to-End `mlx-lm` Prefill Checkpoints (`results/m5/`)

- **Per-Op 4-Bit Affine QMM ([`results/m5/summary.md`](./results/m5/summary.md), commit `edc5f6b`):** Across all 12 Qwen3.5-9B prefill projections (`ffn_gate_up`, `qkv`, `4096x4096`, `ffn_down` × `M=512, 2048, 8192`), `kernel-lang`'s `kernels/m5/qmm_4bit_affine.x` (`64x64x32_sg2x2_sw4_vw2_pf1_half`, FP32 accumulation) beats stock MLX `0.33.0` `mx.quantized_matmul` by **`1.354x–1.387x`** (`-26.05%` to `-27.92%` paired ABBA latency, every 95% CI strictly >10% faster), peaking at **`3.950 TFLOP/s` (`74.5%` MFU)** on `ffn_down` at `M=8192` (`44/44` correctness PASS: `28/28` odd/small + `16/16` real Qwen3.5-9B weights).
- **Activation Absmax Audit & Full-Model Parity ([`results/m5/activation_range.md`](./results/m5/activation_range.md), [`results/m5/parity.md`](./results/m5/parity.md), commit `59fd9ea`):**
  - All `249/249` `QuantizedLinear` layers audited across `short`/`1k`/`8k` prompts: global max input absmax = **`302.0000`** (`layers.26.mlp.down_proj`, vs FP16 limit `65504`), `0` non-finite outputs.
  - Runtime monkeypatch (`kernels/m5/mlx_lm_patch.py`, zero `site-packages` edits; `225/249` layers = `99.95%` FLOPs on `half` TG, `24` GatedDeltaNet `linear_attn.in_proj_b` layers = `0.045%` FLOPs on `float` TG) passes **`64/64` exact greedy token parity** (`temp=0.0`) on `short` (`64`), `1k` (`1024`), and `8k` (`8192`) prompts (first-step `max_abs = 0.093750`, cosine sim `>= 0.999976`) and achieves **`4.2994` vs `4.3166`** (`-0.3975%`) exact 8k (`8191`-token) cross-entropy perplexity.
- **End-to-End Prefill ABBA Benchmark ([`results/m5/e2e_prefill.md`](./results/m5/e2e_prefill.md)):** Prompt caching OFF, `prefill_step_size=512`, exact Student-$t$ 95% CIs, `ProcessInfo.thermalState = nominal` (with `powermetrics` GPU-frequency gating unavailable due to no passwordless sudo), `swap_growth_flagged = False`. `llama.cpp Q4_0` rows from `results/m0/reprofile.json` (`12fa8dc`) are explicitly **not same-run**:

| Stack | Context | Clean / Thermal / Swap | Median `tok/s` | 95% CI (`tok/s`) | Speedup vs Stock | Latency Diff (95% CI) | Notes |
| --- | :---: | :---: | ---: | :---: | ---: | :---: | --- |
| Stock `mlx-lm 0.32.2` | `1k` (`1024`) | `5 / 0 / 1` | `188.52` | `[184.59, 196.51]` | `1.000x` | `0.00%` | same-run ABBA arm A |
| **Patched `kernel-lang` QMM** | `1k` (`1024`) | `5 / 0 / 1` | **`215.48`** | `[211.41, 223.51]` | **`1.143x`** | **`-12.25%`** `[-13.91%, -10.59%]` | same-run ABBA arm B |
| `llama.cpp Q4_0` (`12fa8dc`) | `1k` (`1024`) | `5 / 0 / 0` | `275.74` | `[275.61, 275.89]` | — | — | **not same-run** (reference) |
| Stock `mlx-lm 0.32.2` | `8k` (`8192`) | `5 / 0 / 0` | `190.86` | `[190.54, 191.02]` | `1.000x` | `0.00%` | same-run ABBA arm A |
| **Patched `kernel-lang` QMM** | `8k` (`8192`) | `5 / 0 / 0` | **`241.27`** | `[240.95, 241.64]` | **`1.264x`** | **`-20.94%`** `[-21.03%, -20.84%]` | same-run ABBA arm B |
| `llama.cpp Q4_0` (`12fa8dc`) | `8k` (`8192`) | `5 / 0 / 0` | `261.32` | `[261.09, 261.67]` | — | — | **not same-run** (reference) |

- **Decode (`M == 1`) Sanity:** `34.59` vs `34.59 tok/s` (`+0.00%`, `3` paired runs × `64` tokens at depth `1024`), with `m1_100pct_stock_routed = True` (`0` kernel-lang calls, `15,936` stock `mx.quantized_matmul` calls).

---

## Repository Layout & Running Tests

- `lang/` — Compiler core (`lexer`, `parser`, `ast`, `ir`, `diagnostics`, `codegen_msl`, `cli`) and versioned contracts (`lang/contract/v0.1.json`, `v0.2.json`)
- `eval/` — Day-1 pre-registered 20-task benchmark (amendment `v1.1`, `2027-01-01`, reason: no paid API key — primary model `claude-sonnet-5-5-medium` via `agy` headless), equal-length arm docs (`eval/docs/`), and `verify_doc_parity.py`
- `harness/` — ABBA benchmark runner, Swift `ProcessInfo.thermalState` probe, memory/swap gating, exact Student-$t$ stats, Markdown/JSON reporter, and unit tests
- `kernels/` — Native MLX Metal baselines (`kernels/baselines.py`) and M1–M5 `.x` kernels, references, runtime monkeypatch, and benchmarks (`kernels/m1/`, `kernels/m3/`, `kernels/m4/`, `kernels/m5/`)
- `model/` — `Qwen3.5-9B` download & sequential `llama.cpp` / `mlx-lm` / per-op profiling scripts
- `results/m0/`, `results/m1/`, `results/m2/`, `results/m3/`, `results/m4/`, `results/m5/` — Raw JSON, Markdown reports, doc parity output, figures, and terminal captures

```bash
# Default deterministic test suite (excludes live_gpu timing benchmarks)
.venv/bin/pytest -v

# Opt-in live Apple Silicon GPU timing tests
.venv/bin/pytest -v -m live_gpu
```
