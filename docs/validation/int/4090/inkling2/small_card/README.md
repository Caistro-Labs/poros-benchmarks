# Inkling 2 Mini with less of an RTX 4090 free (commit d0686f94a, 2026-11-28)

An RTX 4090 (24,564 MiB) with part of its memory held back by a ballast process, so that only
some of it was free when the run started. Machine paths are written `<home>`.

- Tree: commit d0686f94a52067902e992593084358b533f5aeb5; torch 2.14.1+cu130.
- Model: thinkingmachines/Inkling-2-Mini at 7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6.
- Data: chats_train.jsonl (3,092 rows, sha256 912678fc...), the 4090 kit's chat file.
- Command: `poros train thinkingmachines/Inkling-2-Mini --data chats_train.jsonl --seq-len N
  --steps 8 --yes --json --force eval_split=0 logging_steps=1`. No other setting; no switch set.
  On this commit the plain command is refused before the download with this much free, so
  `--force` was given; every run took path sequential, the fused experts and the fused attention.
- Free: nvidia-smi's free memory with the ballast up, before the run (`*_smi_before.txt`); the
  check's own figure, and the VRAM the run said it could hold, was 0.72 GiB lower.

| Run | Free (nvidia-smi) | Check's free | Rows | Updates | s an update (median, updates 3 to 8) | Peak allocated / reserved, GiB | Expert cache |
|---|---|---|---|---|---|---|---|
| s1_16g_512 | 15,902 MiB | 14.81 GiB | 512 | 8 | 26.72 | 9.36 / 11.90 | 0.98 GiB |
| s2_16g_1024 | 15,902 MiB | 14.81 GiB | 1,024 | 8 | 21.33 | 9.85 / 12.17 | 1.02 GiB |
| s3_12g_512 | 11,806 MiB | 10.81 GiB | 512 | 8 | 23.81 | 9.05 / 10.70 | 0.98 GiB |
| s4_12g_1024 | 11,806 MiB | 10.81 GiB | 1,024 | 8 | 23.88 | 9.15 / 10.78 | 0.98 GiB |

Peaks are from each run's `events.jsonl` in GiB (2^30 bytes); `receipt.json` gives them in GB.
The expert cache is the size the run gave it on update 2 (`config.resolved.json`,
`ran_compute.moe_expert_cache_reason`); one layer's experts, 0.98 GiB, is its smallest.

The plan reads these four runs as cells (`docs/validation/plan_sources.yaml`, marked
`memory_held_back`), with the VRAM each could hold (`vram_budget`) and its expert cache: a run
on an RTX 4090 with at least that much free is planned from them.

With 9,758 MiB free (8.81 GiB by the check) the same command at 512 tokens ran out of GPU memory
in update 2 (`E_OOM`); that run's records are not kept here.

Per run: `*_train.txt` (the command's output), `*_events.jsonl`, `*_receipt.json`,
`*_config.resolved.json`, `*_ballast.json` and `*_ballast_log.txt` (what the ballast held),
`*_smi_before.txt` and `*_smi.txt` (nvidia-smi before and during the run).
