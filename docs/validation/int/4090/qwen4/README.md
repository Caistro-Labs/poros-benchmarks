# Qwen4-35B-A3B (`qwen4_moe`, `qwen4_moe_text`): RTX 4090 CUDA Validation & Benchmarks

Validated on Linux NVIDIA CUDA (`poros/core/arch_registry.py`) and `checked` on Apple Silicon
M4 16 GB (`docs/validation/metal/m4_16gb/qwen4/README.md`).

The runs on this page were made on the code before the release commit, with NF4 or FP8 experts as
each row says. The release's own evidence: the family gate at a1f5ac25b
(`family_gate_a1f5ac25b.txt`, beside this file), and the plan's measured runs of the plain
command's config with NF4 experts, the default (`plan/`, with their receipts, configs and events).

Machine: NVIDIA GeForce RTX 4090 (24,564 MiB), Python 3.12, PyTorch 2.14.1+cu130,
transformers 5.22.2, Triton 3.8.0.

Model: `Qwen/Qwen4-35B-A3B-FP8` at revision `4d35041fcd017a5608bd83bb65388757919d029c`, whole
text decoder (40 layers: 30 Gated DeltaNet + 10 Qwen Sparse Attention, 256 routed experts + 1
shared expert per layer, 4-stream Hyper-Connections, and 20.5 GB Per-Layer Embeddings streamed
on demand with zero VRAM overhead; fast tokenizer loaded from `tokenizer-compat/` with zero
`trust_remote_code`).

## 1. Bitwise Parity & Correctness Gates (`RESULT.txt`, `FAILS=0`)

| Gate | Scope | Verdict | Receipt |
|---|---|---|---|
| CUDA kernel unit suite | FP8 Triton decode, 4-stream HC, GDN v2 BF16-TC, QSA Regime A & B, Q4-MoE fused FP8 & NF4, GPU block-major | **8/8 PASS** | `tests/gpu/test_qwen4_kernels.py` |
| `scripts/moe_absolute_gate.py` (`nf4`) | 4 layers × 256 experts (real weights, `dropout=0.05`) | **PASS `0.00e+00`** (`validated_bitwise`, `fused`) | `moe_gate_4L_nf4.json` |
| `scripts/moe_absolute_gate.py` (`released` FP8) | 4 layers × 256 experts (real weights, `dropout=0.05`) | **PASS `0.00e+00`** (`validated_bitwise`, `fused`) | `moe_gate_4L_released.json` |
| Whole-model `sequential == efficient` | **Full 40 layers × 256 experts** (`dropout=0.05`, `G=2`) | **PASS `0.00e+00`** (160/160 tensors, `4b75d8c6b7f2ca64`, 79/79 visits) | `qwen4_cuda_gates_summary.json` |
| Whole-model repeatability | **Full 40 layers × 256 experts** (`dropout=0.05`, 2 runs) | **PASS `0.00e+00`** (`4b75d8c6b7f2ca64`) | `qwen4_cuda_gates_summary.json` |
| `offload_embeddings_and_head=True` parity | 4 layers (`sequential == efficient`, `dropout=0.05`) | **PASS `0.00e+00`** (`6a998175fc2cb6eb`) | `qwen4_cuda_gates_summary.json` |
| Resume parity | 4 layers (`4 steps` vs `2 + resume → 4`, `dropout=0.05`) | **PASS `0.00e+00`** (`96ebb1a833482d86`) | `qwen4_cuda_gates_summary.json` |
| Merged export & reload | FP8 → standard 3-D BF16 checkpoint + reload + forward | **PASS** (finite logits, `TokenizersBackend`) | `qwen4_cuda_gates_summary.json` |

## 2. Full 40-Layer Real-Text SFT Benchmarks (`qwen4_4090_real_text_bench.json`)

All runs train the **full 40-layer, 256-expert `Qwen/Qwen4-35B-A3B-FP8`** with `lora_rank=16`,
`lora_alpha=32`, `batch=1`, `grad_accum=8`, fused MoE experts, and Poros's default chunked fused
head (`offload_embeddings_and_head=False`, `moe_fused_head=True`):

| Setting | Path | Store | `seq_len` | Updates | Median s/update | Throughput | Peak VRAM (alloc / res) | Peak Host RSS | Loss |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `nf4_eff_s512_10` | `efficient` | RAM | 512 | 10 | **7.66 s** | **535 tok/s** | **15.41 / 17.03 GB** | 27.1 GB | `1.8714 → 0.8320` |
| `nf4_eff_s1024_20` (default cell) | `efficient` | RAM | 1024 | 20 | **7.97 s** | **1,028 tok/s** | **17.06 / 18.91 GB** | 31.1 GB | `1.0355 → 0.1775` |
| `nf4_eff_s2048_10` | `efficient` | RAM | 2048 | 10 | **9.24 s** | **1,773 tok/s** | **17.82 / 19.82 GB** | 41.1 GB | `0.5161 → 0.2271` |
| `nf4_seq_s4096_5` | `sequential` | RAM | 4096 | 5 | **35.80 s** | **915 tok/s** | **22.59 / 24.62 GB** | 25.3 GB | `0.2544 → 0.1804` |
| `nf4_ssd_s1024_5` | `efficient` | **SSD** | 1024 | 5 | **17.02 s** | **481 tok/s** | **17.06 / 17.71 GB** | **17.5 GB** | `1.0137 → 0.7199` |

## 3. Custom Triton Kernel Micro-Benchmarks on RTX 4090 (`E=256, H=2048, NI=512, K=8, Hv=32, r=16`)

- **GDN v2 BF16 Tensor-Core WY-Chunk Kernel (30/40 layers) vs PyTorch reference:**
  - `S=512`: `14.84 ms → 7.87 ms` (**1.89×**)
  - `S=1024`: `35.73 ms → 6.77 ms` (**5.28×**)
  - `S=2048`: `62.46 ms → 8.19 ms` (**7.62×**)
  - `S=4096`: `116.65 ms → 18.11 ms` (**6.44×**)
- **Fused 4-Stream Hyper-Connections (`S=2048`):** `3.76 ms → 2.14 ms` (**1.76×**)
- **Qwen4 fused MoE vs standard `poros.moe.fused`:**
  - FP8 Fused Dequant-in-GEMM (`CODEC=1`, 0 bf16 decode buffer): `T=512`: **2.83×** (`12.37 → 4.37 ms`); `T=1024`: **2.49×** (`11.99 → 4.81 ms`); `T=4096`: **1.39×** (`15.91 → 11.44 ms`)
  - NF4 Zero-Sync Wide-Tile BF16 (`CODEC=0`): `T=512`: **1.51×**; `T=1024`: **1.81×**; `T=4096`: **1.40×**
