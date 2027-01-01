# llama-bench: Qwen3.5-9B Q4_0 on Apple M1 Pro

- Date: 2027-01-01 04:53 +03
- Hardware: MacBook Pro (MacBookPro18,1), Apple M1 Pro, 10-core CPU (8P+2E), 16-core GPU, 16 GB unified memory
- OS: macOS 27.3.1 (26C91)
- Backend: Metal (MTL,BLAS), llama.cpp build 6ea86e8 built from source (tmp/llama.cpp/build_clt), same build as 12fa8dc
- Model: models/qwen3.5-9b-gguf/Qwen3.5-9B-Q4_0.gguf (same GGUF as 12fa8dc)
- Command: `llama-bench -m models/qwen3.5-9b-gguf/Qwen3.5-9B-Q4_0.gguf -r 5` (defaults: pp512, tg128)
- Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).

## Run 2 (clean: swap did not grow) — use this one

```
thermal_before: nominal
swap_before: total = 8192.00M  used = 7391.62M  free = 800.38M  (encrypted)
mem_before: System-wide memory free percentage: 56%

| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen35 9B Q4_0                 |   5.00 GiB |     8.95 B | MTL,BLAS   |       8 |           pp512 |        273.10 ± 0.22 |
| qwen35 9B Q4_0                 |   5.00 GiB |     8.95 B | MTL,BLAS   |       8 |           tg128 |         29.69 ± 0.18 |

build: 6ea86e8 (1)
exit: 0

thermal_after: nominal
swap_after: total = 8192.00M  used = 6911.50M  free = 1280.50M  (encrypted)
mem_after: System-wide memory free percentage: 74%
```

## Run 1 (flagged: swap grew ~2.8 GB during the run, other apps active)

```
thermal_before: nominal
swap_before: total = 6144.00M  used = 4849.50M  free = 1294.50M  (encrypted)
mem_before: System-wide memory free percentage: 73%

| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| qwen35 9B Q4_0                 |   5.00 GiB |     8.95 B | MTL,BLAS   |       8 |           pp512 |        275.34 ± 0.42 |
| qwen35 9B Q4_0                 |   5.00 GiB |     8.95 B | MTL,BLAS   |       8 |           tg128 |         29.36 ± 1.02 |

build: 6ea86e8 (1)
exit: 0

thermal_after: nominal
swap_after: total = 8192.00M  used = 7671.62M  free = 520.38M  (encrypted)
mem_after: System-wide memory free percentage: 52%
```
