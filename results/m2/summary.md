# M2 Evaluation Report — **PARTIAL** (M1-Expressible Subset T01–T06)

- **Status:** **`PARTIAL`** (only the 6 pre-registered elementwise & reduction tasks `T01`–`T06` were evaluated against the committed M1 `kernel-lang` compiler on `main`; `T07`–`T20` are deferred until after M3)
- **Preregistration:** `eval/preregistration.json` v`1.1` (amendment v1.1)
- **Authoring Model / Runner:** `claude-sonnet-5-5-medium` via `agy headless` (same model and same restricted compile/run tooling for both arms)
- **Git Commit (M1 compiler under test):** `ec962915739344500ab8f0630b26f93416039b2a`
- **Doc Parity Gate (`±5.0%`):** **PASS** (words delta `1.4939%`, regex tokens `2.2231%`, BPE tokens `0.9848%`) — see [`doc_parity.md`](./doc_parity.md)
- **Raw Append-Only Verbatim Log:** [`eval_log.jsonl`](./eval_log.jsonl) (zero redaction/truncation; all 13 preregistered fields per attempt)

## Thermal & Memory Gating Disclosure

> Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).

- **Thermal Gating:** `ProcessInfo.thermalState` only (`powermetrics` GPU-frequency gating unavailable — no passwordless sudo). Observed max states: `['nominal']`; total discarded throttled trials: `0`.
- **Memory / Swap Gating:** `memory_pressure -Q` and `sysctl vm.swapusage` recorded before and after every benchmark (plus per ABBA trial). Threshold: `> 64.0 MB` swap growth flagged. Any swap growth `> 64 MB` flagged: **`False`** (discarded swap trials: `0`).

## Tool Restriction Enforcement

- `agy` headless does not expose a native CLI flag restricting its built-in tools solely to `compile` and `run`.
- Enforcement is guaranteed at two layers identically for both arms: (1) an isolated workspace `PreToolUse` hook (`matcher: "*"`) denies every tool call during `agy` generation (`read_file`, `write_file`, `edit_file`, `grep_search`, `search_web`, `run_command`, etc.) so the model has zero repo/web/edit/shell access; (2) the harness extracts the candidate code and executes ONLY the arm's standardized `compile` and `run` commands (`eval/m2_eval_tools.py`), recording every observed `agy` tool call (`agy_tool_calls_observed`) and every harness command (`harness_commands_invoked`) in `eval_log.jsonl`.
- Total `agy` tool calls attempted across runs: `kernel_lang = 0`, `mlx_metal_kernel_raw_msl = 0`.
- Token counts (`input_tokens`, `output_tokens`, `total_tokens`) are logged verbatim from `agy --output-format stream-json` `result.usage` (note that `agy` includes its CLI system/tool preamble in `input_tokens` identically for both arms).

## Per-Arm Summary Table (PARTIAL: T01–T06)

| Metric | `kernel_lang` | `mlx_metal_kernel_raw_msl` |
| --- | ---: | ---: |
| Tasks Evaluated | `6` (`T01`–`T06`) | `6` (`T01`–`T06`) |
| First-Try Compile Rate (`compile pass@1`) | `6/6` (`100.00%`) | `6/6` (`100.00%`) |
| Compile `pass@3` | `6/6` (`100.00%`) | `6/6` (`100.00%`) |
| Correctness `pass@1` | `5/6` (`83.33%`) | `6/6` (`100.00%`) |
| Correctness `pass@3` | `5/6` (`83.33%`) | `6/6` (`100.00%`) |
| Perf `pass@1` (compile+corr+perf) | `5/6` (`83.33%`) | `6/6` (`100.00%`) |
| Perf `pass@3` (compile+corr+perf) | `5/6` (`83.33%`) | `6/6` (`100.00%`) |
| Mean Attempts to Pass (passing tasks) | `1.00` | `1.00` |
| Total Attempts Executed | `8` | `6` |
| Total `input_tokens` (agy reported) | `330,839` | `243,143` |
| Total `output_tokens` (agy reported) | `1,636` | `4,413` |
| Total `total_tokens` (agy reported) | `332,475` | `247,556` |

## Per-Task Outcomes (T01–T06)

| Task | Arm | Attempts | Compile@1 | Corr@1 | Corr@3 | Perf@3 | Iterations to Pass | Input Tok | Output Tok | Total Tok | Notes / Failure Reason |
| --- | --- | ---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | ---: | --- |
| `T01 vec_add` | `kernel_lang` | `1` | `True` | `True` | `True` | `True` | `1` | `40,238` | `103` | `40,341` | PASS |
| `T02 fused_silu_mul` | `kernel_lang` | `1` | `True` | `True` | `True` | `True` | `1` | `40,344` | `170` | `40,514` | PASS |
| `T03 gelu_tanh_approx` | `kernel_lang` | `3` | `True` | `False` | `False` | `False` | `null` | `129,425` | `928` | `130,353` | correctness fail (fp32 [17, 257] standard): runtime_error: ValueError: Input 'x' expects rank 1, got shape (17, 257) |
| `T04 row_sum` | `kernel_lang` | `1` | `True` | `True` | `True` | `True` | `1` | `40,276` | `132` | `40,408` | PASS |
| `T05 row_max` | `kernel_lang` | `1` | `True` | `True` | `True` | `True` | `1` | `40,234` | `130` | `40,364` | PASS |
| `T06 row_l2_norm` | `kernel_lang` | `1` | `True` | `True` | `True` | `True` | `1` | `40,322` | `173` | `40,495` | PASS |
| `T01 vec_add` | `mlx_metal_kernel_raw_msl` | `1` | `True` | `True` | `True` | `True` | `1` | `40,470` | `547` | `41,017` | PASS |
| `T02 fused_silu_mul` | `mlx_metal_kernel_raw_msl` | `1` | `True` | `True` | `True` | `True` | `1` | `40,589` | `688` | `41,277` | PASS |
| `T03 gelu_tanh_approx` | `mlx_metal_kernel_raw_msl` | `1` | `True` | `True` | `True` | `True` | `1` | `40,523` | `689` | `41,212` | PASS |
| `T04 row_sum` | `mlx_metal_kernel_raw_msl` | `1` | `True` | `True` | `True` | `True` | `1` | `40,521` | `796` | `41,317` | PASS |
| `T05 row_max` | `mlx_metal_kernel_raw_msl` | `1` | `True` | `True` | `True` | `True` | `1` | `40,480` | `824` | `41,304` | PASS |
| `T06 row_l2_norm` | `mlx_metal_kernel_raw_msl` | `1` | `True` | `True` | `True` | `True` | `1` | `40,560` | `869` | `41,429` | PASS |

## M1 Expressibility Finding: `T03 gelu_tanh_approx`

- `eval/preregistration.json` specifies `T03 gelu_tanh_approx` with rank-polymorphic input/output `x: [...]`, `out: [...]` and mixed-rank test shapes `[[1], [15], [33], [255], [17, 257], [512, 4096]]` plus 2D benchmark shapes `[[2048, 4096], [4096, 4096]]`.
- The committed M1 `kernel-lang` compiler (`lang/ir.py`, `lang/codegen_msl.py`) requires every tensor parameter to declare a single static rank `1..4` (`tensor<T>[N]` or `tensor<T>[M, N]`), and `MlxMetalKernelArtifact.resolve_launch` enforces `len(shape) == buf_meta['rank']`.
- Per protocol, `T03` was **not** dropped and no silent flatten shim was inserted for `kernel_lang`; it was attempted for the full 3-attempt budget on `kernel_lang` and recorded verbatim alongside `mlx_metal_kernel_raw_msl` (which can handle arbitrary ranks in Python/MSL).

## Performance Stage Results (ABBA, 25 Trials, Student-t & Paired Bootstrap 95% CIs)

| Task | Arm | Dtype | Shape | Arm A Ref Med (ms) | Cand Med (ms) | Paired Diff Mean (%) | Student-t 95% CI (%) | Bootstrap 95% CI (%) | Cand GB/s (BFU %) | Mem Free % (B→A) | Swap Δ (MB) | Flagged (>64MB) |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | ---: | :---: | ---: | :---: |
| `T01 vec_add` | `kernel_lang` | `fp32` | `[4194304]` | `0.3090` | `0.2952` | `-8.1360%` | `[-13.8660%, -2.4060%]` | `[-14.2683%, -3.7678%]` | `170.46` (`85.23%`) | `75.0%→71.0%` | `0.00` | `False` |
| `T01 vec_add` | `kernel_lang` | `fp32` | `[16777216]` | `1.1452` | `1.1123` | `-15.9226%` | `[-42.0937%, 10.2485%]` | `[-42.6085%, -1.5114%]` | `180.98` (`90.49%`) | `70.0%→54.0%` | `0.00` | `False` |
| `T01 vec_add` | `kernel_lang` | `fp16` | `[4194304]` | `0.1610` | `0.1508` | `-16.3788%` | `[-31.2760%, -1.4815%]` | `[-32.6977%, -5.8729%]` | `166.86` (`83.43%`) | `54.0%→53.0%` | `0.00` | `False` |
| `T01 vec_add` | `kernel_lang` | `fp16` | `[16777216]` | `0.5986` | `0.5622` | `-24.3115%` | `[-60.3009%, 11.6778%]` | `[-60.8052%, -4.9096%]` | `179.04` (`89.52%`) | `52.0%→43.0%` | `0.00` | `False` |
| `T02 fused_silu_mul` | `kernel_lang` | `fp32` | `[1024, 4096]` | `0.4665` | `0.2949` | `-38.7472%` | `[-41.8550%, -35.6395%]` | `[-42.1492%, -36.4099%]` | `170.63` (`85.31%`) | `66.0%→63.0%` | `0.00` | `False` |
| `T02 fused_silu_mul` | `kernel_lang` | `fp32` | `[2048, 11008]` | `2.5038` | `1.4624` | `-44.9811%` | `[-49.2772%, -40.6849%]` | `[-49.6750%, -41.7574%]` | `184.98` (`92.49%`) | `61.0%→47.0%` | `-16.00` | `False` |
| `T02 fused_silu_mul` | `kernel_lang` | `fp16` | `[1024, 4096]` | `0.3154` | `0.1564` | `-60.4893%` | `[-71.0450%, -49.9337%]` | `[-71.9601%, -52.6088%]` | `160.87` (`80.43%`) | `48.0%→45.0%` | `0.00` | `False` |
| `T02 fused_silu_mul` | `kernel_lang` | `fp16` | `[2048, 11008]` | `1.4217` | `0.7717` | `-60.3304%` | `[-88.1956%, -32.4651%]` | `[-88.0429%, -46.0078%]` | `175.26` (`87.63%`) | `41.0%→29.0%` | `0.00` | `False` |
| `T02 fused_silu_mul` | `kernel_lang` | `bf16` | `[1024, 4096]` | `0.3639` | `0.1269` | `-67.7879%` | `[-70.7423%, -64.8335%]` | `[-70.8299%, -65.2820%]` | `198.18` (`99.09%`) | `29.0%→29.0%` | `0.00` | `False` |
| `T02 fused_silu_mul` | `kernel_lang` | `bf16` | `[2048, 11008]` | `1.8604` | `0.7681` | `-58.8534%` | `[-59.4299%, -58.2769%]` | `[-59.4018%, -58.3249%]` | `176.10` (`88.05%`) | `31.0%→32.0%` | `0.00` | `False` |
| `T04 row_sum` | `kernel_lang` | `fp32` | `[1024, 4096]` | `0.1749` | `0.0861` | `-44.2423%` | `[-54.6861%, -33.7984%]` | `[-55.4611%, -36.5308%]` | `194.84` (`97.42%`) | `67.0%→66.0%` | `0.00` | `False` |
| `T04 row_sum` | `kernel_lang` | `fp32` | `[4096, 4096]` | `0.4525` | `0.4289` | `-5.1391%` | `[-6.1144%, -4.1638%]` | `[-6.1827%, -4.3609%]` | `156.48` (`78.24%`) | `65.0%→65.0%` | `0.00` | `False` |
| `T04 row_sum` | `kernel_lang` | `fp16` | `[1024, 4096]` | `0.1838` | `0.0826` | `-57.9674%` | `[-62.4451%, -53.4898%]` | `[-61.9851%, -53.6456%]` | `101.54` (`50.77%`) | `65.0%→65.0%` | `0.00` | `False` |
| `T04 row_sum` | `kernel_lang` | `fp16` | `[4096, 4096]` | `0.2862` | `0.2104` | `-32.3312%` | `[-41.1510%, -23.5115%]` | `[-41.5455%, -25.1784%]` | `159.45` (`79.72%`) | `65.0%→65.0%` | `0.00` | `False` |
| `T05 row_max` | `kernel_lang` | `fp32` | `[1024, 4096]` | `0.2012` | `0.1049` | `-48.1272%` | `[-53.3854%, -42.8689%]` | `[-53.1853%, -43.2703%]` | `159.93` (`79.96%`) | `67.0%→67.0%` | `0.00` | `False` |
| `T05 row_max` | `kernel_lang` | `fp32` | `[4096, 4096]` | `0.4574` | `0.4235` | `-7.9656%` | `[-10.4348%, -5.4965%]` | `[-10.6136%, -6.3737%]` | `158.46` (`79.23%`) | `67.0%→67.0%` | `0.00` | `False` |
| `T05 row_max` | `kernel_lang` | `fp16` | `[1024, 4096]` | `0.2199` | `0.0884` | `-58.1912%` | `[-62.8749%, -53.5075%]` | `[-62.3049%, -53.6066%]` | `94.90` (`47.45%`) | `67.0%→67.0%` | `0.00` | `False` |
| `T05 row_max` | `kernel_lang` | `fp16` | `[4096, 4096]` | `0.3025` | `0.2056` | `-38.2554%` | `[-45.4581%, -31.0528%]` | `[-45.8914%, -32.4306%]` | `163.16` (`81.58%`) | `67.0%→66.0%` | `0.00` | `False` |
| `T06 row_l2_norm` | `kernel_lang` | `fp32` | `[1024, 4096]` | `0.2962` | `0.0881` | `-82.1399%` | `[-94.8250%, -69.4548%]` | `[-96.0376%, -73.3734%]` | `190.34` (`95.17%`) | `67.0%→64.0%` | `0.00` | `False` |
| `T06 row_l2_norm` | `kernel_lang` | `fp32` | `[4096, 4096]` | `1.1784` | `0.4269` | `-65.3565%` | `[-70.8940%, -59.8190%]` | `[-71.1448%, -62.0272%]` | `157.20` (`78.60%`) | `63.0%→56.0%` | `0.00` | `False` |
| `T06 row_l2_norm` | `kernel_lang` | `fp16` | `[1024, 4096]` | `0.2403` | `0.0644` | `-73.4127%` | `[-81.3462%, -65.4792%]` | `[-81.3055%, -66.5808%]` | `130.27` (`65.13%`) | `56.0%→55.0%` | `0.00` | `False` |
| `T06 row_l2_norm` | `kernel_lang` | `fp16` | `[4096, 4096]` | `0.6203` | `0.2071` | `-69.7958%` | `[-76.8527%, -62.7389%]` | `[-76.9482%, -65.9365%]` | `162.00` (`81.00%`) | `55.0%→52.0%` | `0.00` | `False` |
| `T01 vec_add` | `mlx_metal_kernel_raw_msl` | `fp32` | `[4194304]` | `0.3010` | `0.2845` | `-8.3011%` | `[-14.1321%, -2.4701%]` | `[-14.5569%, -4.2803%]` | `176.85` (`88.42%`) | `68.0%→65.0%` | `0.00` | `False` |
| `T01 vec_add` | `mlx_metal_kernel_raw_msl` | `fp32` | `[16777216]` | `1.1439` | `1.1075` | `-5.7793%` | `[-9.6716%, -1.8871%]` | `[-10.0342%, -2.8810%]` | `181.77` (`90.88%`) | `63.0%→53.0%` | `0.00` | `False` |
| `T01 vec_add` | `mlx_metal_kernel_raw_msl` | `fp16` | `[4194304]` | `0.1569` | `0.1434` | `-10.8990%` | `[-16.0756%, -5.7225%]` | `[-16.3183%, -6.7451%]` | `175.46` (`87.73%`) | `53.0%→51.0%` | `0.00` | `False` |
| `T01 vec_add` | `mlx_metal_kernel_raw_msl` | `fp16` | `[16777216]` | `0.6034` | `0.5660` | `-15.6127%` | `[-29.8782%, -1.3472%]` | `[-31.0665%, -5.5368%]` | `177.81` (`88.90%`) | `51.0%→41.0%` | `0.00` | `False` |
| `T02 fused_silu_mul` | `mlx_metal_kernel_raw_msl` | `fp32` | `[1024, 4096]` | `0.4556` | `0.2757` | `-41.3153%` | `[-46.7707%, -35.8598%]` | `[-47.1984%, -37.6694%]` | `182.55` (`91.27%`) | `67.0%→64.0%` | `0.00` | `False` |
| `T02 fused_silu_mul` | `mlx_metal_kernel_raw_msl` | `fp32` | `[2048, 11008]` | `2.4930` | `1.4662` | `-44.3249%` | `[-47.7378%, -40.9120%]` | `[-47.9340%, -41.6809%]` | `184.50` (`92.25%`) | `61.0%→47.0%` | `0.00` | `False` |
| `T02 fused_silu_mul` | `mlx_metal_kernel_raw_msl` | `fp16` | `[1024, 4096]` | `0.3293` | `0.1502` | `-57.0515%` | `[-59.9890%, -54.1141%]` | `[-59.9158%, -54.3766%]` | `167.53` (`83.76%`) | `47.0%→46.0%` | `0.00` | `False` |
| `T02 fused_silu_mul` | `mlx_metal_kernel_raw_msl` | `fp16` | `[2048, 11008]` | `1.4166` | `0.7615` | `-60.7782%` | `[-82.5834%, -38.9730%]` | `[-84.4051%, -45.9645%]` | `177.62` (`88.81%`) | `44.0%→29.0%` | `0.00` | `False` |
| `T02 fused_silu_mul` | `mlx_metal_kernel_raw_msl` | `bf16` | `[1024, 4096]` | `0.3947` | `0.1410` | `-66.7024%` | `[-71.8419%, -61.5629%]` | `[-72.0867%, -62.5821%]` | `178.44` (`89.22%`) | `29.0%→29.0%` | `0.00` | `False` |
| `T02 fused_silu_mul` | `mlx_metal_kernel_raw_msl` | `bf16` | `[2048, 11008]` | `1.8446` | `0.7664` | `-61.1810%` | `[-65.6494%, -56.7125%]` | `[-65.7137%, -58.6683%]` | `176.49` (`88.24%`) | `31.0%→28.0%` | `0.00` | `False` |
| `T03 gelu_tanh_approx` | `mlx_metal_kernel_raw_msl` | `fp32` | `[2048, 4096]` | `1.4904` | `0.5087` | `-67.3555%` | `[-70.6835%, -64.0274%]` | `[-70.8614%, -65.3462%]` | `131.89` (`65.94%`) | `60.0%→53.0%` | `0.00` | `False` |
| `T03 gelu_tanh_approx` | `mlx_metal_kernel_raw_msl` | `fp32` | `[4096, 4096]` | `2.9159` | `1.0014` | `-67.2276%` | `[-70.4182%, -64.0370%]` | `[-70.5704%, -65.3623%]` | `134.02` (`67.01%`) | `51.0%→39.0%` | `0.00` | `False` |
| `T03 gelu_tanh_approx` | `mlx_metal_kernel_raw_msl` | `fp16` | `[2048, 4096]` | `0.7827` | `0.2379` | `-72.3835%` | `[-77.9350%, -66.8321%]` | `[-78.0066%, -69.3822%]` | `141.02` (`70.51%`) | `39.0%→36.0%` | `0.00` | `False` |
| `T03 gelu_tanh_approx` | `mlx_metal_kernel_raw_msl` | `fp16` | `[4096, 4096]` | `1.5565` | `0.4482` | `-71.1588%` | `[-71.6288%, -70.6887%]` | `[-71.6056%, -70.7243%]` | `149.70` (`74.85%`) | `36.0%→36.0%` | `0.00` | `False` |
| `T03 gelu_tanh_approx` | `mlx_metal_kernel_raw_msl` | `bf16` | `[2048, 4096]` | `1.0457` | `0.2435` | `-77.0475%` | `[-78.0234%, -76.0717%]` | `[-78.0863%, -76.4239%]` | `137.79` (`68.89%`) | `36.0%→36.0%` | `0.00` | `False` |
| `T03 gelu_tanh_approx` | `mlx_metal_kernel_raw_msl` | `bf16` | `[4096, 4096]` | `2.0692` | `0.4667` | `-77.6497%` | `[-77.9556%, -77.3438%]` | `[-77.9428%, -77.3791%]` | `143.78` (`71.89%`) | `36.0%→36.0%` | `0.00` | `False` |
| `T04 row_sum` | `mlx_metal_kernel_raw_msl` | `fp32` | `[1024, 4096]` | `0.1726` | `0.1050` | `-38.5947%` | `[-41.9565%, -35.2329%]` | `[-41.7455%, -35.3948%]` | `159.77` (`79.88%`) | `63.0%→63.0%` | `0.00` | `False` |
| `T04 row_sum` | `mlx_metal_kernel_raw_msl` | `fp32` | `[4096, 4096]` | `0.4495` | `0.4170` | `-7.8950%` | `[-10.8003%, -4.9898%]` | `[-10.9971%, -5.9996%]` | `160.94` (`80.47%`) | `63.0%→63.0%` | `0.00` | `False` |
| `T04 row_sum` | `mlx_metal_kernel_raw_msl` | `fp16` | `[1024, 4096]` | `0.1614` | `0.0669` | `-54.4407%` | `[-59.8032%, -49.0781%]` | `[-59.5236%, -49.4948%]` | `125.38` (`62.69%`) | `63.0%→63.0%` | `0.00` | `False` |
| `T04 row_sum` | `mlx_metal_kernel_raw_msl` | `fp16` | `[4096, 4096]` | `0.2672` | `0.1968` | `-30.5855%` | `[-34.6097%, -26.5612%]` | `[-34.7376%, -27.2282%]` | `170.51` (`85.25%`) | `63.0%→63.0%` | `0.00` | `False` |
| `T05 row_max` | `mlx_metal_kernel_raw_msl` | `fp32` | `[1024, 4096]` | `0.1956` | `0.0942` | `-51.5713%` | `[-57.5864%, -45.5561%]` | `[-57.3197%, -46.0381%]` | `178.12` (`89.06%`) | `65.0%→65.0%` | `0.00` | `False` |
| `T05 row_max` | `mlx_metal_kernel_raw_msl` | `fp32` | `[4096, 4096]` | `0.4513` | `0.4124` | `-10.2087%` | `[-13.5717%, -6.8457%]` | `[-13.7953%, -8.0354%]` | `162.73` (`81.36%`) | `64.0%→63.0%` | `0.00` | `False` |
| `T05 row_max` | `mlx_metal_kernel_raw_msl` | `fp16` | `[1024, 4096]` | `0.1913` | `0.0820` | `-56.4354%` | `[-62.2039%, -50.6670%]` | `[-61.7799%, -51.0255%]` | `102.20` (`51.10%`) | `63.0%→63.0%` | `0.00` | `False` |
| `T05 row_max` | `mlx_metal_kernel_raw_msl` | `fp16` | `[4096, 4096]` | `0.2908` | `0.1989` | `-37.3322%` | `[-45.3295%, -29.3350%]` | `[-46.1677%, -31.9091%]` | `168.67` (`84.33%`) | `63.0%→63.0%` | `0.00` | `False` |
| `T06 row_l2_norm` | `mlx_metal_kernel_raw_msl` | `fp32` | `[1024, 4096]` | `0.2800` | `0.0788` | `-76.0674%` | `[-81.7679%, -70.3669%]` | `[-82.1636%, -71.8107%]` | `212.82` (`106.41%`) | `64.0%→62.0%` | `0.00` | `False` |
| `T06 row_l2_norm` | `mlx_metal_kernel_raw_msl` | `fp32` | `[4096, 4096]` | `1.1772` | `0.4186` | `-66.6137%` | `[-73.0533%, -60.1741%]` | `[-73.3111%, -62.8695%]` | `160.33` (`80.16%`) | `61.0%→54.0%` | `0.00` | `False` |
| `T06 row_l2_norm` | `mlx_metal_kernel_raw_msl` | `fp16` | `[1024, 4096]` | `0.2168` | `0.0693` | `-74.8625%` | `[-81.9145%, -67.8105%]` | `[-81.6495%, -68.4308%]` | `120.94` (`60.47%`) | `54.0%→53.0%` | `0.00` | `False` |
| `T06 row_l2_norm` | `mlx_metal_kernel_raw_msl` | `fp16` | `[4096, 4096]` | `0.6277` | `0.2081` | `-68.9026%` | `[-75.8890%, -61.9162%]` | `[-76.1022%, -64.8333%]` | `161.24` (`80.62%`) | `53.0%→50.0%` | `0.00` | `False` |

## Deferred Tasks (T07–T20 — Deferred Until After M3)

| ID | Name | Category | Dtypes | Status |
| --- | --- | --- | --- | --- |
| `T07` | `softmax_last_axis` | `softmax` | `fp32, fp16, bf16` | Deferred (post-M3) |
| `T08` | `masked_causal_softmax` | `softmax` | `fp32, fp16` | Deferred (post-M3) |
| `T09` | `rmsnorm` | `norm` | `fp32, fp16, bf16` | Deferred (post-M3) |
| `T10` | `layernorm` | `norm` | `fp32, fp16` | Deferred (post-M3) |
| `T11` | `fused_residual_rmsnorm` | `norm` | `fp32, fp16, bf16` | Deferred (post-M3) |
| `T12` | `rope_neox` | `rope` | `fp32, fp16` | Deferred (post-M3) |
| `T13` | `rope_interleaved` | `rope` | `fp32, fp16` | Deferred (post-M3) |
| `T14` | `q4_group_dequant` | `quantized` | `fp16, fp32` | Deferred (post-M3) |
| `T15` | `q4_group_matvec` | `quantized` | `fp16, fp32` | Deferred (post-M3) |
| `T16` | `flash_attn_decode_gqa` | `attention` | `fp16, fp32` | Deferred (post-M3) |
| `T17` | `flash_attn_prefill_causal` | `attention` | `fp16, fp32` | Deferred (post-M3) |
| `T18` | `gemm_fp16_nt` | `gemm` | `fp16` | Deferred (post-M3) |
| `T19` | `gemm_fp32_nn` | `gemm` | `fp32` | Deferred (post-M3) |
| `T20` | `moe_topk_gather_weighted` | `moe` | `fp32, fp16` | Deferred (post-M3) |

## Input Token Split Note (`agy` Preamble vs. Docs/Spec Prompt)

### Measurement Method

To split `agy`-reported `input_tokens` into `agy`'s built-in CLI/system/tool preamble versus the evaluation prompt (arm reference doc + protocol/task spec + repair receipts), three direct probe calls were run with the exact M2 invocation (`agy --model claude-sonnet-5-5-medium --output-format stream-json --disable-slash-commands -p <prompt>`) inside an isolated workspace with the identical `PreToolUse` (`matcher: "*"`) deny hook:

1. **Trivial baseline probe** (`"Reply with the single word OK."`): `input_tokens = 35,802` (`cache_read_tokens = 11,482`, identical to every M2 eval attempt; `output_tokens = 4`). Excluding the ~7-token probe sentence, `agy`'s fixed CLI/system/tool preamble is `~35,795` tokens per call (`35,802` used below as the measured per-call baseline).
2. **Baseline + `eval/docs/kernel_lang_spec.md`**: `input_tokens = 39,303` → delta **`+3,501` tokens** for the `kernel_lang` reference spec.
3. **Baseline + `eval/docs/mlx_metal_kernel_guide.md`**: `input_tokens = 39,329` → delta **`+3,527` tokens** for the raw-MSL reference guide (`0.74%` difference in live Claude tokens, consistent with the `±5%` equal-length doc gate).

### Per-Arm Input Token Split (PARTIAL Run: T01–T06)

| Component | `kernel_lang` (`8` attempts) | `mlx_metal_kernel_raw_msl` (`6` attempts) | Delta (`kernel_lang - raw_msl`) |
| --- | ---: | ---: | ---: |
| Total `input_tokens` (verbatim from `eval_log.jsonl`) | `330,839` (`100.00%`) | `243,143` (`100.00%`) | `+87,696` |
| `agy` CLI/system/tool preamble (`35,802` × attempts) | `286,416` (`86.57%`) | `214,812` (`88.35%`) | `+71,604` (`81.65%` of delta) |
| Prompt payload (docs + protocol + task JSON + repairs) | `44,423` (`13.43%`) | `28,331` (`11.65%`) | `+16,092` (`18.35%` of delta) |
| ↳ Arm reference doc (`3,501` × 8 vs. `3,527` × 6) | `28,008` (`8.47%`) | `21,162` (`8.70%`) | `+6,846` (`7.81%` of delta) |
| ↳ Protocol header + task JSON + `T03` repair receipts | `16,415` (`4.96%`) | `7,169` (`2.95%`) | `+9,246` (`10.54%` of delta) |

### What the Measurement Actually Shows

The direct measurement **does not** support attributing `kernel_lang`'s extra `~88k` input tokens (`+87,696`: `330,839` vs. `243,143`) primarily to the language reference doc:

- **Per attempt, both arms carry virtually identical reference-doc cost** under the equal-length doc protocol (`3,501` tokens for `kernel_lang_spec.md` vs. `3,527` tokens for `mlx_metal_kernel_guide.md`). Across the six Attempt-1 calls (`T01`–`T06`), `kernel_lang` actually used slightly **fewer** input tokens than raw MSL (`241,689` vs. `243,143`, `-1,454` tokens; mean `40,281.5` vs. `40,523.8` per task).
- **The `+87,696` gap came almost entirely from `T03`'s two diagnostic repair retries** (`attempt 2: 44,558` + `attempt 3: 44,592` = `89,150` input tokens; `89,150 - 1,454 = 87,696`), caused by M1 lacking rank polymorphism (`x: [...]`). Inside that `+87,696` retry cost, **`81.65%` (`+71,604` tokens) is `agy` re-sending its `~35.8k`-token CLI/system/tool preamble twice**, `10.54%` (`+9,246`) is the task/repair JSON payloads, and only **`7.81%` (`+6,846`)** is re-sending the language reference doc twice.
- **Honest tradeoff against output-token savings:** `kernel_lang` achieved a **`~2.70x` output-token reduction** across all 6 tasks (`1,636` vs. `4,413` output tokens; and **`~5.26x`**, `708` vs. `3,724`, on the 5 tasks both arms passed on Attempt 1). The real input-token costs to weigh against that output saving are: (1) **retry amplification** in `agy` headless (every failed attempt triggered by a language/expressibility gap adds `~44.6k` input tokens, mostly CLI preamble), and (2) in a standalone API deployment where raw MSL might omit a guide, shipping the `kernel-lang` reference spec costs `~3,501` input tokens per cold (uncached) call.

