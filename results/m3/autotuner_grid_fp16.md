# M3 Autotuner vs Exhaustive Grid (`fp16`, shape `[4096, 4096]`)

> Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).

## Headline Metrics

- **Kernel:** `kernels/m3/softmax.x` (`fp16`, shape `[4096, 4096]`)
- **Search Space:** `48` configs (`tg_size=[32, 64, 128, 256, 512, 1024]`, `unroll=[1, 2, 4, 8]`, `tg_cache_elems=[0, 4096]`)
- **Autotuner Algorithm:** `multi_basin_bracketed_coordinate_search_with_topk_confirmation`
- **Autotuner Evaluations:** `18 / 48` configs (`37.50%` of grid, `2.66x` fewer configs)
- **Default Config:** `tg=128, u=1, cache=0` -> `0.5690 ms` (rank `#24/48`)
- **Autotuner Winner:** `tg=512, u=4, cache=0` -> `0.4483 ms` (rank `#2/48`)
- **Grid Optimum:** `tg=256, u=8, cache=0` -> `0.4473 ms` (exact match: `False`)
- **Autotuner % of Grid Optimum:** **`99.76%`**
- **Gain over Default (Grid Table):** **`21.19%`** latency reduction (**`1.2690x`** speedup)

## Memory Pressure, Swap Usage & Thermal Gating

- **Autotuner phase:** memory free `57.0%` (`normal`) -> `56.0%` (`normal`), swap `5656.25` -> `5656.25 MB` (delta `0.00 MB`), thermal max `nominal`, discarded thermal trials `0`.
- **Exhaustive grid phase:** memory free `56.0%` (`normal`) -> `56.0%` (`normal`), swap `5656.25` -> `5656.25 MB` (delta `0.00 MB`), thermal max `nominal`, discarded thermal trials `0`.

## Top 10 & Bottom 5 Exhaustive Grid Configurations

| Rank | Config | Med (ms) | Mean (ms) | Std (ms) | GB/s | BFU (%) | Correct | Tag |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `#1` | `tg=256, u=8, cache=0` | `0.4473` | `0.4435` | `0.0179` | `150.01` | `75.00%` | `True` | `GRID_OPT` |
| `#2` | `tg=512, u=4, cache=0` | `0.4483` | `0.4442` | `0.0159` | `149.66` | `74.83%` | `True` | `AUTOTUNER` |
| `#3` | `tg=512, u=2, cache=0` | `0.4632` | `0.4563` | `0.0213` | `144.88` | `72.44%` | `True` | `-` |
| `#4` | `tg=512, u=8, cache=4096` | `0.4721` | `0.4665` | `0.0181` | `142.14` | `71.07%` | `True` | `-` |
| `#5` | `tg=256, u=4, cache=0` | `0.4782` | `0.4763` | `0.0096` | `140.32` | `70.16%` | `True` | `-` |
| `#6` | `tg=128, u=8, cache=0` | `0.4827` | `0.4796` | `0.0171` | `139.00` | `69.50%` | `True` | `-` |
| `#7` | `tg=64, u=4, cache=0` | `0.4835` | `0.4742` | `0.0209` | `138.77` | `69.38%` | `True` | `-` |
| `#8` | `tg=128, u=4, cache=0` | `0.4855` | `0.4784` | `0.0184` | `138.22` | `69.11%` | `True` | `-` |
| `#9` | `tg=512, u=8, cache=0` | `0.4875` | `0.4841` | `0.0128` | `137.63` | `68.81%` | `True` | `-` |
| `#10` | `tg=512, u=1, cache=0` | `0.4879` | `0.5000` | `0.0215` | `137.52` | `68.76%` | `True` | `-` |
| `#24` | `tg=128, u=1, cache=0` | `0.5690` | `0.5664` | `0.0171` | `117.93` | `58.96%` | `True` | `DEFAULT` |
| `#44` | `tg=64, u=2, cache=4096` | `1.9791` | `1.9891` | `0.0195` | `33.90` | `16.95%` | `True` | `-` |
| `#45` | `tg=32, u=4, cache=4096` | `2.3433` | `2.3373` | `0.0151` | `28.63` | `14.31%` | `True` | `-` |
| `#46` | `tg=64, u=1, cache=4096` | `3.2488` | `3.2321` | `0.0314` | `20.65` | `10.32%` | `True` | `-` |
| `#47` | `tg=32, u=2, cache=4096` | `3.6615` | `3.6554` | `0.0197` | `18.32` | `9.16%` | `True` | `-` |
| `#48` | `tg=32, u=1, cache=4096` | `6.0953` | `6.0866` | `0.0218` | `11.00` | `5.50%` | `True` | `-` |
