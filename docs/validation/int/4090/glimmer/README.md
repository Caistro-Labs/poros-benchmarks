# Muse Glimmer 1.5 (`muse_glimmer`): RTX 4090 CUDA validation and speed

Model: `meta-models/Muse-Glimmer-1.5-30B` at revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`
(Apache 2.0): 52 text layers (39 sliding-window with RoPE, 13 full NoPE), hidden 6656, MLP 19968,
GQA 32/2, head_dim 128; the text model trains, the vision tower takes no adapters.

Machine: NVIDIA GeForce RTX 4090 (24,564 MiB), driver 580, Python 3.12, PyTorch 2.14.1+cu130,
transformers 5.22.2, peft 0.20.0, bitsandbytes 0.50.2, Triton 3.8.0.

## Correctness

| Check | Scope | Result | Record |
|---|---|---|---|
| CPU tiny route (`tests/test_glimmer.py`) | a tiny random model of the real config.json, fp32 | loss and 64/64 adapter grads equal transformers' own forward bit for bit; removing the NoPE rule or the logit multiplier breaks it | tests |
| Poros vs transformers on real weights (`hfref`) | first 8 layers, NF4, one 410-token chat row | fused compute off: loss and 128/128 grads bit-identical; fused on: loss diff 3.9e-4, grads global rel L2 0.227%, at the floor of transformers itself with its embeddings moved by one fp32 ulp (3.7e-4, 0.223%) | `hfref_8L.json` |
| Streamed == resident (`scripts/training_parity.py`) | 8 layers, block 1, g 2, 3 steps, 512 tokens, dropout 0.05 | losses, 128 grads, 128 weights, 384 Adam tensors all `torch.equal` | `parity_8L_b1.json` |
| Run to run | whole model, 1 x 4 <= 1,024, 30 updates | the same adapter safetensors sha256 on repeat runs | `runs.tsv` |
| Down-output keep exactness | whole model | adapter sha equal with `POROS_DOWN_KEEP=0` and on, at <= 1,024 and <= 2,048 | `runs.tsv` |
| Exact packing (`POROS_PACK_MICRO_BATCHES=1`) | whole model, 1 x 4 <= 1,024, 30 updates, date pinned | one adapter sha (696b0ce6f7d8a99f) for packed x 4, unpacked x 4, sequential, fast; 8 layers: one sha (7b85967b54445740) for unpacked, packed, sequential, fast, resident | `runs.tsv` |
| Family gate | 8-layer truncation, `scripts/family_gate.sh` | 4073bc57c, 36170d625 (packing on) and the final 30dc96f55: FAILS=0 (paths, repeat, ran, refcheck, parity, resume) | `fg_*.txt` |

## Settings of the runs below

Every run is one row a micro-batch by four micro-batches an update (1 x 4) or four by one (4 x 1),
unless it says otherwise. **Only the plain command's own section has that command's shape**:
`poros agents train MODEL --data FILE` takes 1 x 8. Each run set `per_device_batch_size`, `gradient_accumulation_steps` (4 or 1; the
default is 8), `lora_alpha=16` (default 32), `warmup_steps=0` (default 100), `lr_scheduler=linear`
(default cosine), `save_steps=0`, `save_total_limit=1`, `eval_checkpoints=false` and a fixed
`template_date`, and passed `--rank 16`, `learning_rate=2e-4` and `lora_dropout=0`, which are what
the command takes by itself. The path, `block_size`, the fused compute and the precision were left
to Poros unless a row says so.

## Speed (final build 30dc96f55, RTX 4090, NF4, the settings above, 30 updates, median of 6-30)

Held-out text rendered at 2026-12-21T12:00Z (`template_date`), two runs a cell, the box shared
with other tenants (load average at start in `runs.tsv`).

| Rows x micro-batches, rows <= | s/update | nvidia-smi peak | allocated peak | host RSS peak | held-out before -> after | adapter sha |
|---|---|---|---|---|---|---|
| 1 x 4, 1,024 | 2.645 / 2.654 | 17.31 / 17.23 GiB | 15.44 / 15.20 GB | 16.3 GiB | 1.67343 -> 1.03975 | 0fa2fa4fc2fada44 |
| 4 x 1, 1,024 | 2.362 / 2.365 | 14.35 / 13.76 GiB | 12.23 GB | 16.4 / 16.6 GiB | 1.60143 -> 0.97781 | dc654a6f07dfef68 |
| 1 x 4, 2,048 | 9.454 / 9.449 | 16.08 / 16.06 GiB | 12.79 GB | 24.5 GiB | 1.68284 -> 0.99260 | 345f8bba389b3195 |
| 1 x 4, 1,024, all resident | 2.861 / 2.829 | 22.67 / 22.69 GiB | 22.60 GB | 5.4 GiB | 1.67343 -> 1.03975 | 0fa2fa4fc2fada44 |

Kept blocks: 13-15 at <= 1,024 (0 at 2,048, where the room goes to the down outputs). The first
measurement (39bc24969, the same settings before any of this work): 4.918 s, 15.125 s at 2,048.

Packing (`POROS_PACK_MICRO_BATCHES=1`; measured on 422e96211, whose code under the switch is 30dc96f55's): 1 x 4 <= 1,024
2.783 / 2.787 s at 14.77 / 14.71 GiB smi, unpacked with the same pinned GEMMs 2.735 / 2.722 s at
17.3 / 16.9 GiB: the same bits, 2.5 GiB less, 0.13 s slower than with the switch
off and its own GEMMs.

Down-output keep (on by default) against `POROS_DOWN_KEEP=0`, same build: 2.645 / 2.654 vs
2.762 s at 1,024 and 9.454 / 9.449 vs 10.045 s at 2,048, the same shas. Sequential path at 1 x 4
<= 1,024: 7.215 s, the same sha as efficient.

Six alternated runs at 1 x 4 <= 1,024: 30dc96f55 2.672, 2.672, 2.656 s; 00a96b575 (the review
fixes) 2.694, 2.662, 2.680 s. The means differ by 0.45%, less than the new build's own spread.

## Rows of up to 4,096 tokens (1 x 4, 10 updates, median of 6-10)

Past its sliding window of 2,048 tokens a sliding layer runs attn32 with the window built in, which
holds no score matrix. Before (9950d0273), it ran SDPA's math kernel under the mask.

| Rows | Build | s/update | nvidia-smi peak | allocated / reserved peak | host RSS peak | adapter sha |
|---|---|---|---|---|---|---|
| all 4,096 tokens | ba1971cad | 24.19 | 16.00 GiB | 12.88 / 15.39 GiB | 35.4 GiB | 3b5ae4c3acea661c |
| | before | 35.65 / 35.67 | 20.65 / 20.47 GiB | 15.31 / 20.04 GiB | 35.6 / 35.3 GiB | 9cccf16e19147266 (both) |
| half 4,096, half shorter | fde99716f | 15.12 | 16.42 GiB | 13.37 / 15.81 GiB | 33.8 GiB | 93ca432bfb2187ed |
| | ff81799b2 | 15.15 / 15.20 | 16.22 / 16.13 GiB | 13.37 / 15.61 GiB (first run) | 33.7 / 33.5 GiB | 93ca432bfb2187ed (both) |
| | before | 21.02 | 22.31 GiB | 16.80 / 21.94 GiB | 33.7 GiB | d6919298d1cc950b |

The merged tree fde99716f also gives 1 x 4 <= 1,024's adapter of the speed table again
(0fa2fa4fc2fada44; 2.683 s, 16.97 GiB, 30 updates).

The two builds round differently, so their adapters differ (held-out loss after the mixed rows:
0.95506 and 0.96172).
With the frozen products in fp32, on 8 real layers, their gradients
agree to 7e-7 (`window_gradients.txt`), and each is within 8.7e-4 of transformers' own; in bf16 the
window is 1.0 to 1.1 times as far from transformers as transformers is from itself with its rounding
changed. Calls without a window compile to the same code and give
the same bits as before.

Poros takes one layer a block at this length. At four (`--block-size 4`, the default before
9950d0273) the run went out of memory in its second update; that was before the window.

## The plain command (1 x 8, 9950d0273)

`poros agents train MODEL --data FILE --steps N --seq-len L` with nothing else set but the seed (42)
and `template_date` (logs: `plain/`): rank 16, alpha 32, dropout 0, learning rate 2e-4, cosine with 100 warmup
steps, `block_size` 1, path efficient.

| Rows | Updates | s/update | nvidia-smi peak | allocated peak | host RSS peak | held-out before -> after | adapter sha |
|---|---|---|---|---|---|---|---|
| up to 1,024 tokens | 12 | 4.75 (median of 6-12) | 15.91 GiB | 13.72 GB | 20.54 GiB | 1.70669 -> 1.10145 | 81985d22fb623174 |
| all 2,048 tokens | 6 | 22.68 to 22.78 (2-6) | 16.82 GiB | 14.02 GB | 35.14 GiB | 1.52552 -> 0.89298 | 6f20ccccdb2da038 |

`precision=fast` (d49bd4af0's tile size): 4.74 s, 16.11 GiB, held-out 1.70745 -> 1.10290, sha
d09e68fc4987afed: no faster than full precision at this length.

Host RAM follows the tokens in an update: 8 x 2,048 and 4 x 4,096 save the same block inputs
(10.6 GiB) and peak within 0.5 GiB of each other. 1 x 8 at 4,096 was not run.

See `runs.tsv` and `runs_dec22.tsv` beside this file (today's adds the allocated peak, the
receipt's host peak, whether it packed and the load average at start): each row's commit,
settings, updates (runs of different counts end on different adapters: the learning rate's schedule
follows the count), s/update, nvidia-smi peak (MiB), host RSS peak, held-out loss before and after, adapter
sha. Family gate results: `fg_*.txt`.

## Memory

`memory.json`: each run's allocated, reserved, nvidia-smi and host peaks, on the RTX 4090 and on it
capped as a 12 GiB and an 8 GiB card (a cap, not a real card: the process sees that much memory and
may allocate all but 0.55 GiB of it). `poros agents train --check` predicts the allocated peak from
config.json, fitted to these runs.

- 1 x 4 at <= 1,024 tokens gives the same adapter on 24, 12 and 8 GiB. On 8 GiB the layer graphs do
  not fit, so the layers run without them: the same bits, 5.0 s an update instead of 2.65 s (6.5 s
  on rows that fill 1,024 tokens).
- `POROS_PACK_MICRO_BATCHES=1` runs an update's one-row micro-batches together. It suits short rows
  of mixed lengths: with rows of up to 743 tokens it took 3.2 to 3.3 s an update on 8 GiB. There,
  rows near 1,024 tokens do not fit (out of memory at 960 to 1,019), and rows all of one length are
  not packed. Full precision, but the adapter differs in its last bits from the default's.
- The smallest cap that trained rows of 960 to 1,019 tokens at 1 x 4 was 7.375 GiB in total (6.8 s an
  update, the same adapter); 7.25 ran out of memory, and `--check` says it may not fit.
- The default 1 x 8 holds 0.2 GiB more (every micro-batch's last hidden state and its gradient). On
  those rows, at 7.5 GiB in total, it ran out of memory in update 8 with the tables on the GPU, and
  trained 40 updates with them in host RAM: 13.2 s an update, an allocated peak of 6.38 GiB at every
  update after the first, 7,684 MiB in nvidia-smi and 31 GiB of host RAM, with the adapter 40
  updates gave on the full card. Poros puts them there by itself on an 8 GB card and says so. Since
  the head's pass holds fewer copies of its logits, the same command at 8.0 GiB peaks at 5.81 GiB
  allocated, with the same adapter; nvidia-smi still shows 8,200 MiB, as the allocator keeps what it
  may.
- Host RAM is the frozen layers, 3.7 GiB, and every layer's input for each token of an update (rows
  x micro-batches x length, 1.32 MiB a token). 1 x 4: 16.3 GiB at <= 256 tokens, 20.4 on rows that
  fill 1,024, 24.5 at <= 2,048, 35.6 with every row at 4,096. The default 1 x 8: 20.5 GiB on rows of
  up to 743 tokens, 35.1 with every row at 2,048. `poros train` estimates it from the data's longest
  rows, one a micro-batch. Past the RAM available, a run moves to `path=sequential`, which holds one
  micro-batch's inputs, on the GPU, and says so. Above 2,048 tokens, where sequential's GPU memory is
  not measured, it stops before the load and names a length that needs less.
- The plain command (1 x 8) gives the same adapter on both paths, byte for byte. `path=sequential`
  against the default path, seconds an update:

  | Rows | default path | sequential | times | sequential's host RAM | nvidia-smi | both adapters |
  |---|---|---|---|---|---|---|
  | up to 743 tokens, 12 updates | 4.75 | 12.82 | 2.7 | 15.7 GiB | 16,624 MiB | 81985d22fb623174 |
  | every one 2,048 tokens, 6 updates | 22.78 | 32.85 | 1.4 | 15.6 GiB | 16,002 MiB | 6f20ccccdb2da038 |
