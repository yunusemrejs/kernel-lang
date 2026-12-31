# M4 Dense GEMM Autotuner vs Exhaustive Grid (`bf16`, `qkv` `M=512, N=8192, K=4096`)

> Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).

> **Scope:** DENSE `fp16`/`bf16` GEMM (`kernels/m4/gemm.x`), NOT the quantized 4-bit op (`Q4_0` / MLX 4-bit affine `quantized_matmul`).

## Headline Metrics

- **Kernel:** `kernels/m4/gemm.x` (`bf16`, shape `M=512, N=8192, K=4096`)
- **Valid Apple7 Search Space (`<= 32 KB` TG SRAM):** `27` configs
- **Autotuner Algorithm:** `factorized_layout_anchor_coordinate_search_with_topk_confirmation`
- **Autotuner Evaluations:** `15 / 27` configs (`55.55%` of grid, `1.80x` fewer configs)
- **Default Config:** `32x32x16_sg2x2_sb_sw1_fp32tg` -> `12.1348 ms` (`2.83 TFLOP/s`, rank `#12/27`)
- **Autotuner Winner:** `64x128x32_sg4x4_sb_sw4_fp32tg` -> `10.3640 ms` (`3.31 TFLOP/s`, rank `#1/27`)
- **Grid Optimum:** `64x128x32_sg4x4_sb_sw4_fp32tg` -> `10.3640 ms` (`3.31 TFLOP/s`, exact match: `True`)
- **Autotuner % of Grid Optimum:** **`100.00%`**
- **Gain over Default (Grid Table):** **`14.59%`** latency reduction (**`1.1708x`** speedup)

## Memory Pressure, Swap Usage & Thermal Gating

- **Autotuner phase:** mem free `51.0%` (`normal`) -> `50.0%` (`normal`), swap `4993.00` -> `4993.00 MB` (delta `0.00 MB`, flagged `False`), thermal max `nominal`, discarded thermal trials `0`.
- **Exhaustive grid phase:** mem free `50.0%` (`normal`) -> `52.0%` (`normal`), swap `4993.00` -> `4993.00 MB` (delta `0.00 MB`, flagged `False`), thermal max `nominal`, discarded thermal trials `0`.

## Full Exhaustive Grid Ranking (Apple7 `<= 32 KB` SRAM)

| Rank | Config | SRAM (B) | Med (ms) | Std (ms) | TFLOP/s | MFU (%) | Correct | Tag |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `#1` | `64x128x32_sg4x4_sb_sw4_fp32tg` | `26112` | `10.3640` | `0.2117` | `3.31` | `62.55%` | `True` | `GRID_OPT, AUTOTUNER` |
| `#2` | `64x128x16_sg4x4_sb_sw4_fp32tg` | `13568` | `10.6642` | `0.0977` | `3.22` | `60.79%` | `True` | `-` |
| `#3` | `64x64x32_sg4x2_sb_sw4_fp32tg` | `17920` | `10.6653` | `0.1814` | `3.22` | `60.78%` | `True` | `-` |
| `#4` | `64x64x16_sg4x2_db_sw4_fp32tg` | `18944` | `10.7306` | `0.0121` | `3.20` | `60.41%` | `True` | `-` |
| `#5` | `32x64x16_sg2x2_sb_sw4_fp32tg` | `6912` | `10.8749` | `0.0189` | `3.15` | `59.61%` | `True` | `-` |
| `#6` | `64x64x16_sg2x4_db_sw4_fp32tg` | `18944` | `10.9793` | `0.0999` | `3.12` | `59.04%` | `True` | `-` |
| `#7` | `64x64x16_sg4x2_sb_sw4_fp32tg` | `9472` | `11.0744` | `0.1234` | `3.10` | `58.54%` | `True` | `-` |
| `#8` | `64x64x32_sg2x4_sb_sw4_fp32tg` | `17920` | `11.1394` | `0.1643` | `3.08` | `58.19%` | `True` | `-` |
| `#9` | `64x64x16_sg2x4_sb_sw4_fp32tg` | `9472` | `11.1573` | `0.0790` | `3.07` | `58.10%` | `True` | `-` |
| `#10` | `64x32x16_sg2x2_sb_sw4_fp32tg` | `7424` | `11.2579` | `0.0294` | `3.05` | `57.58%` | `True` | `-` |
| `#11` | `64x64x16_sg4x4_db_sw4_fp32tg` | `18944` | `12.1291` | `0.0692` | `2.83` | `53.44%` | `True` | `-` |
| `#12` | `32x32x16_sg2x2_sb_sw1_fp32tg` | `4864` | `12.1348` | `0.0158` | `2.83` | `53.42%` | `True` | `DEFAULT` |
| `#13` | `64x64x32_sg4x4_sb_sw4_fp32tg` | `17920` | `12.5467` | `0.1085` | `2.73` | `51.67%` | `True` | `-` |
| `#14` | `64x64x16_sg4x4_sb_sw4_fp32tg` | `9472` | `12.8477` | `0.1472` | `2.67` | `50.46%` | `True` | `-` |
| `#15` | `64x32x16_sg2x2_db_sw4_fp32tg` | `14848` | `13.0857` | `0.0831` | `2.62` | `49.54%` | `True` | `-` |
| `#16` | `64x32x32_sg2x2_sb_sw4_fp32tg` | `13824` | `13.2073` | `0.1237` | `2.60` | `49.08%` | `True` | `-` |
| `#17` | `32x64x16_sg2x2_db_sw4_fp32tg` | `13824` | `13.2167` | `0.1273` | `2.59` | `49.05%` | `True` | `-` |
| `#18` | `32x64x32_sg2x2_sb_sw4_fp32tg` | `13312` | `13.6087` | `0.0657` | `2.52` | `47.63%` | `True` | `-` |
| `#19` | `32x32x16_sg2x2_db_sw1_fp32tg` | `9728` | `13.8631` | `0.1482` | `2.47` | `46.76%` | `True` | `-` |
| `#20` | `64x128x16_sg4x4_db_sw4_fp32tg` | `27136` | `14.3303` | `0.0644` | `2.39` | `45.23%` | `True` | `-` |
| `#21` | `32x32x32_sg2x2_sb_sw1_fp32tg` | `9216` | `14.4837` | `0.2375` | `2.37` | `44.76%` | `True` | `-` |
| `#22` | `128x64x16_sg4x4_db_sw4_fp32tg` | `29184` | `14.6217` | `0.0811` | `2.34` | `44.33%` | `True` | `-` |
| `#23` | `128x64x32_sg4x4_sb_sw4_fp32tg` | `27136` | `15.3894` | `0.2177` | `2.23` | `42.12%` | `True` | `-` |
| `#24` | `128x64x16_sg4x4_sb_sw4_fp32tg` | `14592` | `17.7681` | `0.2946` | `1.93` | `36.48%` | `True` | `-` |
| `#25` | `64x32x32_sg2x2_db_sw4_fp32tg` | `27648` | `24.3704` | `0.1813` | `1.40` | `26.60%` | `True` | `-` |
| `#26` | `32x64x32_sg2x2_db_sw4_fp32tg` | `26624` | `26.1603` | `0.1447` | `1.31` | `24.78%` | `True` | `-` |
| `#27` | `32x32x32_sg2x2_db_sw1_fp32tg` | `18432` | `26.5764` | `0.5270` | `1.29` | `24.39%` | `True` | `-` |
