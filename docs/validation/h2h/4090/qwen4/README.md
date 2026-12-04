# Head-to-Head on RTX 4090 (24 GB): Poros vs Unsloth 2026.12.3 on `Qwen/Qwen4-35B-A3B-FP8`

These attempts ran on the code before the Qwen4 release commit, and the comparison was not run
again on the release code: they are kept as a record of what was tried, not as a claim.

Same physical GPU (`NVIDIA GeForce RTX 4090`, 24,564 MiB), same host (`64 GB` RAM), same PyTorch
(`2.14.1+cu130`, CUDA 13.0, Triton 3.8.0), same model checkpoint (`Qwen/Qwen4-35B-A3B-FP8` at
revision `4d35041fcd017a5608bd83bb65388757919d029c`), same LoRA rank (`r=16, alpha=32`) and
effective batch (`batch=1, grad_accum=8`, 8 rows/update).

Raw receipts:
- Unsloth + Hugging Face attempts: `unsloth_h2h_4090.json`
- Poros measured runs: `docs/validation/int/4090/qwen4/qwen4_4090_real_text_bench.json`

## Summary Table (RTX 4090, 24 GB)

| Framework & Configuration | `transformers` | `trust_remote_code` | Load Time | `S=1024, G=8` Speed | `S=2048, G=8` Speed | Peak VRAM (alloc / res) | Outcome |
|---|---|---|---:|---:|---:|---:|---|
| **Poros (`nf4 efficient`, default fused head)** | **5.22.2** (pinned) | **No** | **90.8 s** | **7.97 s/upd (1,028 tok/s)** | **9.24 s/upd (1,773 tok/s)** | **15.88 / 17.61 GiB** (`S=1024`) | **PASS (`0.00e+00` bitwise)** |
| **Poros (`nf4 efficient --store ssd`)** | **5.22.2** (pinned) | **No** | **101.1 s** | **17.02 s/upd (481 tok/s)** | — | **15.88 / 16.49 GiB** (16.25 GiB RSS) | **PASS** |
| **Poros (`nf4 sequential`, `S=4096`)** | **5.22.2** (pinned) | **No** | **97.6 s** | — | **35.80 s/upd @ 4K (915 tok/s)** | **21.03 / 22.93 GiB** | **PASS** |
| Unsloth `2026.12.3` (default pip install) | 5.17.0 | Yes | — | — | — | — | **FAIL (`ImportError`: needs `>=5.26.0`)** |
| Unsloth `2026.12.3` (`FastLanguageModel` / `FastModel`, 4-bit) | 5.26.0 | Yes | — | — | — | — | **FAIL (`ValueError`: does not fit in 23.02 GB VRAM)** |
| Unsloth `2026.12.3` (`FastModel`, native FP8) | 5.26.0 | Yes | ~45 s | — | — | 22.94 GiB | **FAIL (`CUDA OutOfMemoryError`)** |
| Unsloth `2026.12.3` (`offload_layers="auto"`, `AdamW`) | 5.26.0 | Yes | 365.7 s (4.0× slower) | — | — | 21.88 GiB | **FAIL (`CUDA OutOfMemoryError` step 1)** |
| Unsloth `2026.12.3` (`import unsloth` first, `SFTTrainer`, `adamw_8bit`, `offload_layers="auto"`, `gc="unsloth"`) | 5.26.0 | Yes | 381.6 s (4.2× slower) | — | — | — | **FAIL (`CheckpointError` step 1 on 4-stream HC remat)** |
| Hugging Face `transformers 5.26.0` + `bitsandbytes` | 5.26.0 | No | — | — | — | — | **FAIL (`ValueError`: `FineGrainedFP8Config` vs `BitsAndBytesConfig`)** |

## Key Technical Takeaways

1. **Zero-VRAM Streamed PLE + Expert Streaming vs Layer Offloading:** Qwen4-35B-A3B ships a 20.5 GB
   FP8 Per-Layer Embedding table alongside 256 routed experts per layer. Poros streams the PLE
   table on demand via memory-mapped shards (0 bytes GPU VRAM) and streams experts per-layer with
   fused Triton kernels (`poros/moe/qwen4/`), holding only **15.88 GiB** VRAM at `S=1024, G=8` and
   **16.60 GiB** at `S=2048, G=8`.
2. **4.2× Faster Cold Load & Zero Remote Code:** Poros loads `Qwen/Qwen4-35B-A3B-FP8` in **90.8 s**
   on pinned `transformers 5.22.2` with zero `trust_remote_code` (loading the official 248K fast
   tokenizer from `tokenizer-compat/`), whereas Unsloth required forcing `transformers 5.26.0`
   (conflicting with its own `<=5.17.0` constraint), `trust_remote_code=True`, and **360–382 s**
   to dequantize/re-quantize 30,720 FP8 tensors.
3. **Apple Silicon Support:** Poros additionally trains full 40-layer `Qwen/Qwen4-35B-A3B-FP8` on a
   base **16 GB Apple M4 Mac Mini** (`28.42 s/step`, `7.99 GiB` allocated / `10.51 GiB` MPS driver,
   official 20-step repeat gate `pass: true`), where Unsloth has no Apple Silicon Metal backend.
