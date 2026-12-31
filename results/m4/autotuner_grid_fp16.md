# M4 Dense GEMM Autotuner vs Exhaustive Grid (`fp16`, `qkv` `M=512, N=8192, K=4096`)

> Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).

> **Scope:** DENSE `fp16`/`bf16` GEMM (`kernels/m4/gemm.x`), NOT the quantized 4-bit op (`Q4_0` / MLX 4-bit affine `quantized_matmul`).

## Headline Metrics

- **Kernel:** `kernels/m4/gemm.x` (`fp16`, shape `M=512, N=8192, K=4096`)
- **Valid Apple7 Search Space (`<= 32 KB` TG SRAM):** `32` configs
- **Autotuner Algorithm:** `factorized_layout_anchor_coordinate_search_with_topk_confirmation`
- **Autotuner Evaluations:** `17 / 32` configs (`53.12%` of grid, `1.88x` fewer configs)
- **Default Config:** `32x32x16_sg2x2_sb_sw1_fp32tg` -> `10.7112 ms` (`3.20 TFLOP/s`, rank `#31/32`)
- **Autotuner Winner:** `128x64x32_sg4x2_sb_sw4_fp32tg` -> `8.6549 ms` (`3.96 TFLOP/s`, rank `#4/32`)
- **Grid Optimum:** `64x64x16_sg2x2_sb_sw4_fp32tg` -> `8.5406 ms` (`4.02 TFLOP/s`, exact match: `False`)
- **Autotuner % of Grid Optimum:** **`98.67%`**
- **Gain over Default (Grid Table):** **`19.19%`** latency reduction (**`1.2375x`** speedup)

## Memory Pressure, Swap Usage & Thermal Gating

- **Autotuner phase:** mem free `53.0%` (`normal`) -> `52.0%` (`normal`), swap `4993.00` -> `4993.00 MB` (delta `0.00 MB`, flagged `False`), thermal max `nominal`, discarded thermal trials `0`.
- **Exhaustive grid phase:** mem free `52.0%` (`normal`) -> `51.0%` (`normal`), swap `4993.00` -> `4993.00 MB` (delta `0.00 MB`, flagged `False`), thermal max `nominal`, discarded thermal trials `0`.

## Full Exhaustive Grid Ranking (Apple7 `<= 32 KB` SRAM)

| Rank | Config | SRAM (B) | Med (ms) | Std (ms) | TFLOP/s | MFU (%) | Correct | Tag |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `#1` | `64x64x16_sg2x2_sb_sw4_fp32tg` | `5376` | `8.5406` | `0.2246` | `4.02` | `75.90%` | `True` | `GRID_OPT` |
| `#2` | `64x128x32_sg2x4_sb_sw4_fp32tg` | `13824` | `8.5832` | `0.2474` | `4.00` | `75.53%` | `True` | `-` |
| `#3` | `64x64x32_sg2x2_sb_sw4_fp32tg` | `9728` | `8.6226` | `0.1545` | `3.98` | `75.18%` | `True` | `-` |
| `#4` | `128x64x32_sg4x2_sb_sw4_fp32tg` | `14848` | `8.6549` | `0.3486` | `3.96` | `74.90%` | `True` | `AUTOTUNER` |
| `#5` | `64x64x16_sg2x2_db_sw4_fp32tg` | `10752` | `8.7657` | `0.2449` | `3.91` | `73.95%` | `True` | `-` |
| `#6` | `128x64x16_sg4x2_db_sw4_fp32tg` | `16896` | `8.7874` | `0.0816` | `3.91` | `73.77%` | `True` | `-` |
| `#7` | `64x128x16_sg2x4_db_sw4_fp32tg` | `14848` | `8.8290` | `0.2588` | `3.89` | `73.42%` | `True` | `-` |
| `#8` | `64x64x32_sg4x2_db_sw4_fp32tg` | `19456` | `8.9020` | `0.1493` | `3.85` | `72.82%` | `True` | `-` |
| `#9` | `64x32x32_sg2x2_sb_sw4_fp32tg` | `7680` | `8.9496` | `0.1315` | `3.83` | `72.43%` | `True` | `-` |
| `#10` | `64x128x16_sg2x4_sb_sw4_fp32tg` | `7424` | `8.9588` | `0.2021` | `3.83` | `72.36%` | `True` | `-` |
| `#11` | `128x64x16_sg4x2_sb_sw4_fp32tg` | `8448` | `8.9604` | `0.2381` | `3.83` | `72.35%` | `True` | `-` |
| `#12` | `32x64x32_sg2x2_sb_sw4_fp32tg` | `7168` | `8.9618` | `0.2108` | `3.83` | `72.33%` | `True` | `-` |
| `#13` | `64x64x32_sg4x2_sb_sw4_fp32tg` | `9728` | `9.2223` | `0.1198` | `3.72` | `70.29%` | `True` | `-` |
| `#14` | `64x64x32_sg2x4_db_sw4_fp32tg` | `19456` | `9.2246` | `0.1706` | `3.72` | `70.27%` | `True` | `-` |
| `#15` | `32x64x16_sg2x2_sb_sw4_fp32tg` | `3840` | `9.2773` | `0.2101` | `3.70` | `69.87%` | `True` | `-` |
| `#16` | `32x64x16_sg2x2_db_sw4_fp32tg` | `7680` | `9.2964` | `0.1777` | `3.69` | `69.73%` | `True` | `-` |
| `#17` | `64x32x16_sg2x2_sb_sw4_fp32tg` | `4352` | `9.3562` | `0.1695` | `3.67` | `69.29%` | `True` | `-` |
| `#18` | `64x64x32_sg2x4_sb_sw4_fp32tg` | `9728` | `9.3908` | `0.1739` | `3.65` | `69.03%` | `True` | `-` |
| `#19` | `64x64x16_sg4x2_db_sw4_fp32tg` | `10752` | `9.4370` | `0.0955` | `3.64` | `68.69%` | `True` | `-` |
| `#20` | `64x128x32_sg2x4_db_sw4_fp32tg` | `27648` | `9.4660` | `0.2338` | `3.62` | `68.48%` | `True` | `-` |
| `#21` | `128x64x32_sg4x2_db_sw4_fp32tg` | `29696` | `9.4967` | `0.2098` | `3.61` | `68.26%` | `True` | `-` |
| `#22` | `64x64x16_sg4x2_sb_sw4_fp32tg` | `5376` | `9.5683` | `0.0767` | `3.59` | `67.75%` | `True` | `-` |
| `#23` | `64x64x16_sg2x4_sb_sw4_fp32tg` | `5376` | `9.5966` | `0.2311` | `3.58` | `67.55%` | `True` | `-` |
| `#24` | `64x32x32_sg2x2_db_sw4_fp32tg` | `15360` | `9.6927` | `0.0872` | `3.54` | `66.88%` | `True` | `-` |
| `#25` | `64x64x16_sg2x4_db_sw4_fp32tg` | `10752` | `9.7152` | `0.0234` | `3.53` | `66.72%` | `True` | `-` |
| `#26` | `32x32x32_sg2x2_sb_sw1_fp32tg` | `5120` | `9.7307` | `0.1665` | `3.53` | `66.62%` | `True` | `-` |
| `#27` | `32x64x32_sg2x2_db_sw4_fp32tg` | `14336` | `9.7450` | `0.1272` | `3.52` | `66.52%` | `True` | `-` |
| `#28` | `64x32x16_sg2x2_db_sw4_fp32tg` | `8704` | `9.9291` | `0.2424` | `3.46` | `65.29%` | `True` | `-` |
| `#29` | `64x64x32_sg2x2_db_sw4_fp32tg` | `19456` | `10.0092` | `0.2343` | `3.43` | `64.76%` | `True` | `-` |
| `#30` | `32x32x32_sg2x2_db_sw1_fp32tg` | `10240` | `10.1817` | `0.0541` | `3.37` | `63.67%` | `True` | `-` |
| `#31` | `32x32x16_sg2x2_sb_sw1_fp32tg` | `2816` | `10.7112` | `0.2700` | `3.20` | `60.52%` | `True` | `DEFAULT` |
| `#32` | `32x32x16_sg2x2_db_sw1_fp32tg` | `5632` | `10.9790` | `0.2764` | `3.12` | `59.04%` | `True` | `-` |
