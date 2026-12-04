# Qwen4-35B-A3B (`qwen4_moe`) on the 16 GB M4: the runs behind its row

On a Mac the family trains without `--unvalidated` (`poros/core/arch_registry.py` names this
file). The catalog's row for this Mac, at 128 tokens, is `checked`: the official 20-step repeat
gate (`ssd`, `ssd-sync`, `ssd.2`, `lora_dropout=0.05`) passed on the whole 40-layer, 256-expert
model (`../receipts/qwen4-35b-a3b-fp8-s128/gate-repeat.json`), verified by `poros/metal/verify.py`.
The CUDA validation and benchmark evidence is in `docs/validation/int/4090/qwen4/README.md`.

The receipt is the release's: the gate ran again at commit a1f5ac25b (the Qwen4 code as it ships,
NF4 experts on the Mac) on 2026-12-04 and passed (3 arms of 20 records, none non-finite, verified;
peak swap growth 1.54 GB; the ssd arm 584 s for 20 updates). The figures below are from the first
run, on the code before the release commit.

Machine: Apple M4, 10 GPU cores, 16 GB (`apple-m4-10gpu-16gb`), macOS build 26B131, Python 3.12.16,
torch 2.15.0, transformers 5.20.2, peft 0.20.0.

Model: `Qwen/Qwen4-35B-A3B-FP8` at revision `4d35041fcd017a5608bd83bb65388757919d029c`, whole
text decoder (40 layers: 30 Gated DeltaNet + 10 Qwen Sparse Attention, 256 routed experts + 1
shared expert per layer, 4-stream Hyper-Connections, and 20.5 GB Per-Layer Embeddings streamed
directly from disk via `ple_layer1.bin`).

## Cold pack & warm load

- **Cold pack:** `601.4 s` at **`375 MB` peak RSS** (streams one safetensors shard at a time into
  the SSS NF4 expert store `21.0 GB model.sss`, `20.5 GB ple_layer1.bin`, and `51 MB
  small.safetensors` — never materializes the full 57 GB checkpoint in RAM).
- **Warm load:** `10.0–10.9 s`.

## The official 20-step repeat gate (`seq=128`)

`../receipts/qwen4-35b-a3b-fp8-s128/gate-repeat.json`, written by:

```bash
scripts/metal/arms.py \
  --model Qwen/Qwen4-35B-A3B-FP8 \
  --arm ssd,ssd-sync,ssd.2 \
  --gate repeat --seq 128 --g 1 --steps 20 --dropout 0.05
```

- **Verdict:** `"pass": true`, `"failures": []`, verified by `python -m poros.metal.verify`.
- **Determinism across all 3 arms (`ssd`, `ssd-sync`, `ssd.2`):** Bit-for-bit identical BLAKE2b
  digests for `losses`, `logits`, `grads`, `adapter`, `adam`, and `scheduler` across all 20
  updates (`lora_dropout=0.05`).
- **Witness:** `2,400 / 2,400` checked, `0` mismatches; `0` non-finite values.
- **Speed (`ssd` arm):** `585.0 s` total for 20 updates; **median steady-state `28.42 s/update`**
  (updates 2–20; step 1 `43.82 s`), with `1,599 / 1,600` (`99.94%`) SSS prefetch hits.
- **Memory (`ssd` arm):** **`8.58 GB` allocated / `11.29 GB` MPS driver** (`354 MB` swap growth
  across 20 steps, well below the 2 GB watchdog limit).

## Longer sequence lengths measured on 16 GB M4

| seq_len | tier | s / step | MPS driver memory | status |
|---:|---|---:|---:|---|
| 128 | `ssd` | **28.42 s** (20-step gate median) | **11.29 GB** (`8.58 GB` alloc) | `checked` (`../receipts/qwen4-35b-a3b-fp8-s128/gate-repeat.json`, `pass: true`) |
| 256 | `ssd` | **34.90 s** | **11.71 GB** | `measured` (PASS) |
| 512 | `ssd` | **47.55 s** | **12.81 GB** | `measured` (PASS) |
