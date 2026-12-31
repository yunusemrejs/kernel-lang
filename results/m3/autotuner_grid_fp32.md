# M3 Autotuner vs Exhaustive Grid (`fp32`, shape `[2048, 4096]`)

> Thermal gating: ProcessInfo.thermalState only; GPU-frequency gating via powermetrics is unavailable (no passwordless sudo).

## Headline Metrics

- **Kernel:** `kernels/m3/softmax.x` (`fp32`, shape `[2048, 4096]`)
- **Search Space:** `48` configs (`tg_size=[32, 64, 128, 256, 512, 1024]`, `unroll=[1, 2, 4, 8]`, `tg_cache_elems=[0, 4096]`)
- **Autotuner Algorithm:** `multi_basin_bracketed_coordinate_search_with_topk_confirmation`
- **Autotuner Evaluations:** `17 / 48` configs (`35.41%` of grid, `2.82x` fewer configs)
- **Default Config:** `tg=128, u=1, cache=0` -> `0.5005 ms` (rank `#29/48`)
- **Autotuner Winner:** `tg=1024, u=2, cache=4096` -> `0.4285 ms` (rank `#3/48`)
- **Grid Optimum:** `tg=512, u=4, cache=4096` -> `0.4086 ms` (exact match: `False`)
- **Autotuner % of Grid Optimum:** **`95.34%`**
- **Gain over Default (Grid Table):** **`14.37%`** latency reduction (**`1.1678x`** speedup)

## Memory Pressure, Swap Usage & Thermal Gating

- **Autotuner phase:** memory free `68.0%` (`normal`) -> `63.0%` (`normal`), swap `5656.25` -> `5656.25 MB` (delta `0.00 MB`), thermal max `nominal`, discarded thermal trials `0`.
- **Exhaustive grid phase:** memory free `63.0%` (`normal`) -> `63.0%` (`normal`), swap `5656.25` -> `5656.25 MB` (delta `0.00 MB`), thermal max `nominal`, discarded thermal trials `0`.

## Top 10 & Bottom 5 Exhaustive Grid Configurations

| Rank | Config | Med (ms) | Mean (ms) | Std (ms) | GB/s | BFU (%) | Correct | Tag |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | :---: | --- |
| `#1` | `tg=512, u=4, cache=4096` | `0.4086` | `0.4063` | `0.0210` | `164.23` | `82.11%` | `True` | `GRID_OPT` |
| `#2` | `tg=1024, u=1, cache=4096` | `0.4285` | `0.4352` | `0.0352` | `156.59` | `78.29%` | `True` | `-` |
| `#3` | `tg=1024, u=2, cache=4096` | `0.4285` | `0.4707` | `0.1608` | `156.58` | `78.29%` | `True` | `AUTOTUNER` |
| `#4` | `tg=512, u=4, cache=0` | `0.4300` | `0.4370` | `0.0259` | `156.03` | `78.01%` | `True` | `-` |
| `#5` | `tg=256, u=4, cache=4096` | `0.4316` | `0.4285` | `0.0109` | `155.48` | `77.74%` | `True` | `-` |
| `#6` | `tg=512, u=2, cache=4096` | `0.4331` | `0.4229` | `0.0220` | `154.94` | `77.47%` | `True` | `-` |
| `#7` | `tg=512, u=8, cache=4096` | `0.4369` | `0.4223` | `0.0243` | `153.58` | `76.79%` | `True` | `-` |
| `#8` | `tg=1024, u=4, cache=4096` | `0.4373` | `0.4354` | `0.0392` | `153.45` | `76.72%` | `True` | `-` |
| `#9` | `tg=256, u=8, cache=4096` | `0.4390` | `0.4313` | `0.0241` | `152.86` | `76.43%` | `True` | `-` |
| `#10` | `tg=1024, u=2, cache=0` | `0.4410` | `0.4320` | `0.0241` | `152.14` | `76.07%` | `True` | `-` |
| `#29` | `tg=128, u=1, cache=0` | `0.5005` | `0.4981` | `0.0115` | `134.08` | `67.04%` | `True` | `DEFAULT` |
| `#44` | `tg=64, u=2, cache=4096` | `1.0793` | `1.0567` | `0.0422` | `62.17` | `31.08%` | `True` | `-` |
| `#45` | `tg=32, u=4, cache=4096` | `1.2318` | `1.2208` | `0.0274` | `54.47` | `27.23%` | `True` | `-` |
| `#46` | `tg=64, u=1, cache=4096` | `1.7222` | `1.7210` | `0.0165` | `38.96` | `19.48%` | `True` | `-` |
| `#47` | `tg=32, u=2, cache=4096` | `1.8853` | `1.8773` | `0.0166` | `35.59` | `17.79%` | `True` | `-` |
| `#48` | `tg=32, u=1, cache=4096` | `3.1932` | `3.1837` | `0.0321` | `21.01` | `10.50%` | `True` | `-` |
