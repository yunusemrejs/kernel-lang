# Equal-Length Documentation Parity Report (PASS)

Verifies `eval/preregistration.json#/protocol/equal_length_doc_protocol`: both arms must be within `±5.0%` word count AND `±5.0%` token count.

| Metric | `kernel_lang` (`eval/docs/kernel_lang_spec.md`) | `mlx_metal_kernel_raw_msl` (`eval/docs/mlx_metal_kernel_guide.md`) | Delta (%) | Gate (`<= 5.0%`) |
| --- | ---: | ---: | ---: | --- |
| Words | 1055 | 1071 | 1.4939% | PASS |
| Deterministic Regex Tokens | 2429 | 2375 | 2.2231% | PASS |
| Local BPE Tokens (`models/qwen3.5-9b-mlx-4bit/tokenizer.json`) | 2437 | 2413 | 0.9848% | PASS |
