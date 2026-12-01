# Inkling 2 Mini on the RTX 4090 at commit 0cd902793 (2026-11-29)

The RTX 4090 checks of `../release/` again, on commit 0cd902793fed8442cdfc9da1e335b13576f2ddb6
(a 1.0.1 certification candidate), from a `git archive` of that commit. Each run is
compared with its record of 2026-11-27 on commit 58ca8ddbb534 in `../release/`, field by field.

Machine: NVIDIA GeForce RTX 4090 (24,564 MiB), driver 580.173.02, Python 3.12.3, torch
2.14.1+cu130, CUDA 13.0 (`rtx4090_env.txt`). Model: thinkingmachines/Inkling-2-Mini at
7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6, whole (file hashes: `rtx4090_snapshot_7a67ae23.sha256`),
except b5-hub, which named the model alone. `POROS_INKLING_ATTENTION` unset in every run. One run
at a time on the card. `rtx4090_status.txt` lists the runs in order with their exit codes.
Machine paths are written `<home>`.

s an update is the median of updates 3 on (updates 1 and 2 size the MoE expert cache), from the
step events (`rtx4090_<run>_summary.json`). Peaks are the receipt's, in GB, with GiB beside them.

| run | what ran | equal to the 58ca8ddbb534 record | s an update (58ca8ddbb534) | peak allocated / reserved, GB (58ca8ddbb534) |
|---|---|---|---|---|
| b1-gate | the family gate's streamed-against-resident command, whole model, 4 steps | 101 of the 109 fields of `rtx4090_b1gate.json` equal; the 8 that differ are the four speed fields, the load's host RSS high-water mark (40,700,301,312 against 40,694,951,936 bytes), the nvidia-smi line and the model path | streamed 12.069 (3.445), resident 1.263 (1.235) | streamed 6.54 GiB, resident 21.26 GiB (equal) |
| b2-512 | plain `poros train`, `--seq-len 512`, 20 updates | losses and gradient norms of all 20 updates equal to the last bit; final loss 1.042071357369423 (equal) | 12.016 (11.968) | 17.458 / 22.393 = 16.26 / 20.86 GiB (17.458 / 22.813 = 16.26 / 21.25 GiB) |
| b2-cell | plain `poros train`, the default shape (8 rows an update, 1,024 tokens), 20 updates | losses and gradient norms of all 20 updates equal; final loss 0.800208330154419 (equal) | 15.712 (16.859) | 16.985 / 21.865 = 15.82 / 20.36 GiB (16.411 / 20.670 = 15.28 / 19.25 GiB) |
| b5-hub | as b2-cell with the Hub online and no revision, 8 updates | updates 1 and 2 equal to b2-cell's in loss and gradient norm; from update 3 they differ, as the learning-rate schedule over 8 updates differs from the one over 20 | 15.851 | 16.742 / 21.169 = 15.59 / 19.72 GiB |

- b1-gate (`rtx4090_b1gate.check`, `.json`, `.txt`): `VERDICT PASS`. Losses, gradient norms,
  adapter weights and eval CE bit for bit between the streamed and the resident arm; every
  attention call on the kernel in both arms (384 fused, 0 eager in the receipt's count); the
  adapters moved in both (250 of 288 tensors), every value finite. The losses (11.693094253540039
  to 11.68832015991211) are the record's. Peak GPU memory by nvidia-smi 23,140 MiB, as in the record.
- b2-512 and b2-cell (`rtx4090_<run>.check`, `rtx4090_<run>_receipt.json`, `rtx4090_<run>_config.resolved.json`,
  `rtx4090_<run>_events.jsonl`, `.txt`): `VERDICT PASS`. The path, placement, expert format (`released`),
  quantization, seed and every other planned field of `config.resolved.json` equal to the record.
  The setup check chose fused attention on the kernel, as in the record. Fields that differ: the
  wording of `mode_why` and `softcap_loss_reason` (text changed between the commits), and in b2-cell
  the MoE expert cache, 6.09 GiB against 5.58 GiB, sized on update 2 from a reserved peak of
  10.64 GiB against 11.15 GiB. b2-512's cache: 6.81 GiB, equal to the record's.
- b5-hub (`rtx4090_b5hub.*`, `rtx4090_b5hub_refs_before.txt`, `rtx4090_b5hub_refs_after.txt`):
  `VERDICT PASS`. Before the run the Hub cache had no `refs` folder; after it, `refs/main` is
  c9d028302cd0f035fdf8e7e91f089a4ce94d2195, the revision the run resolved the plain name to.
- Adapter digests (`rtx4090_<run>.adapter`: the file's sha256, then the digest over its 288
  tensors): b2-512 602f1a6f040d80c4 / b5cc72814cacf489; b2-cell 6c2a832d2fd81eb3 /
  86ea382044db8656; b5-hub 4801024e5141a65f / 644803c298848354. The records on 58ca8ddbb534 hold
  no adapter digest to compare with.

Not kept here: the adapters and run folders, the nvidia-smi samples (`.smi`), the model download
log, and the first b5-hub start, which exited 127 before Poros ran (the job's `env` prefix could not
run a shell function) and left no run; b5-hub above is its second start.
