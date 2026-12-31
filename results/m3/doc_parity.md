# Equal-Length Documentation Parity Report (PASS)

Verifies `eval/preregistration.json#/protocol/equal_length_doc_protocol`: both arms must be within `±5.0%` word count AND `±5.0%` token count.

| Metric | `kernel_lang` (`eval/docs/kernel_lang_spec.md`) | `mlx_metal_kernel_raw_msl` (`eval/docs/mlx_metal_kernel_guide.md`) | Delta (%) | Gate (`<= 5.0%`) |
| --- | ---: | ---: | ---: | --- |
| Words | 1269 | 1277 | 0.6265% | PASS |
| Deterministic Regex Tokens | 2887 | 2806 | 2.8057% | PASS |
| Local BPE Tokens (`models/qwen3.5-9b-mlx-4bit/tokenizer.json`) | 2851 | 2903 | 1.7913% | PASS |
