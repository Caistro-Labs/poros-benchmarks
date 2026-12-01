# Qwen3.8-27B on the RTX 4090: the linear-attention switch (2026-11-29)

`POROS_LINEAR_ATTENTION` chooses how the Gated DeltaNet layers compute: unset (the reference),
`kernel` or `windowed`. These runs measure the kernel against the reference on the whole model.

Machine: one RTX 4090 (24,564 MiB), driver 580.173.02, torch 2.14.1+cu130, Poros 1.0.1. Model:
Qwen/Qwen3.8-27B at 37561816e66b5b9153b1b64c10968c18c1e6f4a0. One run at a time on the card.
Machine paths are written `<home>`.

Commits:
- D, E, K and C ran on commit 24317f9014974ca212d3e715d1e12293e391cf34, from a copy of that commit's
  tree (the `[tree ...]` suffix of each `.command` file names it).
- D6 and A ran on 24317f901 plus one staged change, tree fingerprint 367cfde22b8a39a0: the change
  to `poros/train/compute.py` that commit 0cd902793 makes, line for line (it refuses to resume a
  kernel checkpoint on the other kind of path). The kernel's code is the same at 0cd902793 as at
  24317f901; 0cd902793 adds only that refusal and its test.

Common settings (each run's `.yaml` and `<run>_config.resolved.json`): NF4, rank 16, alpha 32, no
dropout, 1 row x 8 accumulated, learning rate 2e-5 constant, no warmup, seed 42, deterministic.
SFT data: `oasst_long32.jsonl` (32 rows). s an update is the
median of updates 2 on, from the step events. Peaks are the receipt's, in GB, with GiB where a
table says so. Adapter digests are over every tensor of the saved adapter (`<run>_digest.json`).
Runs marked "recorder" imported a small wrapper of the data loader that writes down the rows fed
(`recorder 1` in the command files); the others ran the plain CLI.

## D: the three settings at 1,024 tokens, and DPO (`D/`, commit 24317f901)

| run | switch | path the check took | s an update (each update) | allocated / reserved GiB | adapter digest | first loss | first gradient norm |
|---|---|---|---|---|---|---|---|
| d1_unset (recorder) | unset | efficient, block 4, tables on the GPU | 21.726 (26.01, 21.29, 22.08, 21.73) | 18.47 / 22.24 | 3c6303b10e832c05 | 1.1752886772155762 | 1.0345 |
| d2_kernel (recorder) | kernel | the same | 24.876 (36.29, 24.78, 24.88, 25.17) | 18.47 / 21.34 | 33b533d30401a234 | 1.1760079860687256 | 1.1687 |
| d3_windowed (recorder) | windowed | the same | 38.549 (43.01, 38.76, 38.55, 38.54) | 18.47 / 21.26 | 705ce5cda3a1282b | 1.1765018701553345 | 1.0365 |
| d4_dpo_unset | unset, DPO | sequential, block 4, tables in host RAM | 55.616 (55.68, 55.62) | 13.01 / 18.31 | 00a38e5d5fcc3a9d | 0.6931471824645996 | 55.244 |
| d5_dpo_kernel | kernel, DPO | the same | 50.587 (50.82, 50.59) | 12.60 / 17.07 | 8ff440d5482ae756 | 0.693146325647831 | 47.157 |

- Every run exited 0, 4 updates (D1 to D3) or 2 (D4, D5); no out-of-memory, no allocator warning.
- The kernel trains and is 3.15 s an update slower than the reference at 1,024 tokens (+14.5%),
  reserving 0.90 GiB less. Its adapter differs from the reference's.
- Windowed did not reproduce the reference's adapter: its digest, first loss and first gradient
  norm all differ from d1_unset's (705ce5cda3a1282b against 3c6303b10e832c05).
- D4 and D5: DPO on pairs at 1,024 tokens (`oasst_long_pairs32_padded.jsonl`: each pair's
  rejected answer cut to 1,200 to 2,950 characters, so a pair's two rows differ in length and the
  batches carry padding). The step events count 12,038 and 10,721 scored positions an update in
  both, against 16 x 1,024 = 16,384 slots. No measured DPO run at 1,024 tokens exists, so the
  check kept the sequential path; the kernel ran on the sequential loop here.
- A DPO first loss is ln 2 (0.693147...) by construction: before the first update the policy is
  the reference. D4's and D5's first losses (1.9e-9 and 8.6e-7 from ln 2) show only that the
  policy and reference passes agree within one run, not the kernel against the reference. The
  first update's gradient norm, at the same weights, differs by -14.6% (47.157 against 55.244) and
  the second loss by -11.5% (0.54691 against 0.61776); at 1,024 tokens on SFT the first gradient
  norm differs by +13.0% (D2 against D1).

## D6: resume of a kernel checkpoint on the real card (`D6/`, 24317f901 + the refusal)

Every run `POROS_LINEAR_ATTENTION=kernel`, the D1 settings, the plain CLI. Memory was held back
with a second process (`<run>_ballast.json`: nvidia-smi's and torch's free memory).

| run | what | result |
|---|---|---|
| a | 4 updates, `save_steps 2` (checkpoints after updates 3 and 4) | exit 0, efficient; digest 33b533d30401a234 = d2_kernel's; losses equal to d2_kernel's |
| b | resume a's checkpoint-2 on the full card | exit 0, "Resumed after step 3/4", efficient; final digest 33b533d30401a234 = a's |
| c | the same resume with 13,312 MiB free by nvidia-smi (12,829 MiB by torch) | exit 0: the check took efficient (block 4, tables in host RAM, "may not fit"), the checkpoint's own path, so there was nothing to refuse; trained update 4 in 30.11 s; the adapter file's sha256 equal before and after (`c_listing_before.txt`, `c_listing_after.txt`) |
| e1 | 2 updates with 10,752 MiB free by nvidia-smi (10,269 MiB by torch) | exit 0, the check took sequential (block 2); digest d872a09a2c08d28a |

The refusal itself is A below. Not kept from this block: three runs that tested nothing (two
passed a `path=` clause to the config-file form, which takes none, and exited 2 at once; one
named the final checkpoint and had no update left to train), and a second block that did not start.

## E: one update, and 40 (`E/`, commit 24317f901)

E0, the first update's direction: three runs of 1 update (recorder), path efficient in all.

| run | first loss | first gradient norm | s for update 1 | allocated / reserved GB | adapter digest |
|---|---|---|---|---|---|
| e0_unset | 1.1752886772155762 | 1.0345051288604736 | 26.00 | 19.831 / 22.783 | 4e57013bb139e33f |
| e0_kernel | 1.1760079860687256 | 1.168675184249878 | 36.47 | 19.831 / 22.825 | a826c6f52920d388 |
| e0_windowed | 1.1765018701553345 | 1.036464810371399 | 42.68 | 19.831 / 22.825 | 75b4becc0562c849 |

Every `lora_B` tensor after the update (B is 0 before it, so this is the first step alone),
flattened in fp32, against the reference's (`E/e0_compare_B.txt`): 496 tensors, 62,464,000
elements; "Gated DeltaNet" is the 240 tensors of `linear_attn` modules (16,588,800 elements).

| against unset | share of elements with the same sign | cosine |
|---|---|---|
| windowed, all | 0.957181 | 0.916081 |
| windowed, Gated DeltaNet | 0.955164 | 0.912299 |
| windowed, other modules | 0.957910 | 0.917447 |
| kernel, all | 0.945814 | 0.893403 |
| kernel, Gated DeltaNet | 0.944030 | 0.890090 |
| kernel, other modules | 0.946459 | 0.894600 |

E1, 40 updates at 1,024 tokens (recorder; 10 passes over the 32 rows): e1_unset trained 40 of 40
(21.705 s an update, 18.47 / 22.26 GiB, digest 1fcb1bdca47ae0c2). E1's first kernel run,
e1_kernel, was cut at update 37: the shared host's disk filled and the run exited 5 (`E_DISK`,
"No space left on device", `E/e1_kernel_log.txt`); it has no receipt, config or adapter, and its
37 step events are kept. K40 below repeated it. Over those 37 updates the kernel's training loss
minus the reference's: mean +0.000878 (+0.072%), from -0.00099 to +0.00251, at most 0.18%
(update 36). One kernel gradient norm stands out: update 8, 0.9439 against 0.1837.

## K: the disk during a kernel run, and the held-out comparison (`K/`, commit 24317f901)

The `<run>_sample.csv` files sample, every 10 s: the disk's free and used space, the sizes of the
run's temporary folder, output folder, caches and the Hub folder, the bytes the run's processes
wrote (`/proc/<pid>/io`), deleted-but-open files and core files.

| run | switch | updates | s an update | allocated / reserved GB | host RAM GB | free disk at update 1 / at update 11 or 39, MiB | written by the run's processes through update 11 or 39 |
|---|---|---|---|---|---|---|---|
| k12 (recorder) | kernel | 12 | 25.057 | 19.831 / 22.916 | 21.259 | 60,255 / 60,256 | 0.087 GB |
| r12 (recorder) | unset | 12 | 21.801 | 19.831 / 23.895 | 21.163 | 57,547 / 57,547 | 0.047 GB |
| k40 (recorder) | kernel | 40 | 24.741 | 19.831 / 22.916 | 21.184 | 60,262 / 60,266 | 0.052 GB |
| r40 (recorder) | unset | 40 | 21.894 | 19.831 / 24.405 | 21.191 | 59,152 / 59,156 | 0.052 GB |

- K40 is e1_kernel's command again. It trained all 40 updates (exit 0) with the free disk flat;
  the final save wrote 2,712 MiB into the run's own folder. Its first 37 losses and gradient norms
  equal e1_kernel's bit for bit, and r40's 40 equal e1_unset's (the same digest, 1fcb1bdca47ae0c2).
  No deleted-but-open file and no core file at any sample; the temporary folder at most 66 MiB.
- B, held out at 1,024 tokens: `poros eval` of each adapter on `heldout32.jsonl` (32 rows of
  12,011 to 13,916 characters, sharing no 200-character run with the training file; sha256
  d91e7b6f6df48c05b30c23d6159094cbe7fa13e07e34cc12ccbebb0a56f31b22), `eval_1024.yaml`. The base is
  r40's adapter with all 496 `lora_B` tensors set to 0 (`base_zeroB.txt`).

| | held-out loss, base | after training |
|---|---|---|
| r40 (reference) | 1.3293758071959019 | 1.184338852763176 |
| k40 (kernel) | 1.3293758071959019 | 1.1844805665314198 |

  Kernel minus reference after training: +0.000142 (+0.012%). Poros evaluates a kernel
  checkpoint on the kernel even with the switch unset ("kept from the checkpoint's run"), so `ev_k40` and `ev_k40_on_kernel` are the
  same evaluation (equal to every digit; `ev_k40_stderr.txt`). Over the 40 training updates the kernel's loss is
  0.079% higher on average, at most 0.19%.
- C, 2,048 tokens, 20 updates (recorder), evaluated the same way at 2,048 (`eval_2048.yaml`):

| run | s an update | allocated / reserved GB | host RAM GB | path | digest | held-out loss, base | after |
|---|---|---|---|---|---|---|---|
| c_unset | 50.003 | 13.413 / 17.838 | 28.868 | efficient | ba989e106f0a3404 | 1.283791372552514 | 1.1160833109170198 |
| c_kernel | 44.113 | 9.266 / 13.327 | 28.865 | efficient | 08ef419359c6245b | 1.283791372552514 | 1.1146939788013697 |

  Kernel minus reference after training: -0.00139 (-0.12%). At 2,048 tokens the kernel is 12%
  faster than the reference and reserves 4.5 GB less; at 1,024 it is 13% slower.

## A: the refusal on the real card (`K/a_*`, 24317f901 + the refusal)

`POROS_LINEAR_ATTENTION=kernel`, the D1 settings at 3 updates, `save_steps 1` (checkpoint-1 after
update 2, the earliest a run writes, and checkpoint-2 at the end).

| run | what | result |
|---|---|---|
| a_e1 | train with 10,752 MiB free by nvidia-smi (10,269 MiB by torch) | exit 0; the check took sequential (block 2, tables and saved inputs in host RAM); losses 1.1760079860687256, 1.054164171218872, 1.4643380641937256; digest b839ce6f50db5a7c |
| a_e2 | resume checkpoint-1 on the full card, path not given | exit 2, `E_CONFIG`: "This checkpoint trained Gated DeltaNet layers on the kernel using the sequential path, while this run would use the efficient path. ... resume stopped before training." (`a_e2_stdout.txt`); no update trained |
| a_e3 | the same resume with `path: sequential` (`a_e3_sequential.yaml`) | exit 0, "Resumed after step 2/3", update 3 on sequential (loss 1.4643380641937256); digest b839ce6f50db5a7c = a_e1's |

The refusal came after the model's load (1 min 22 s). Every file of the run folder kept its
sha256 through a_e2 except `config.resolved.json`, which the refused resume rewrote
(`a_e2_listing_before.txt`, `a_e2_listing_after.txt`).

## Not kept here

Weights, adapters, optimizer states and checkpoints; the data files; nvidia-smi samples; the
60-second detail snapshots of the disk sampler (file lists and process tables); the run drivers.
No kept file is over 2 MB.
