# Inkling 2 Mini on the RTX 4090 at commit a2f752089 (2026-11-30)

The RTX 4090 checks of `../release/` again, on commit a2f7520893fc01f5d4a0b61499663be3a11b18f7
(the commit the 1.0.1 recipes are certified at), from a `git archive` of that commit. Each run is
compared with its record of 2026-11-27 on commit 58ca8ddbb534 in `../release/`, and with its run of
2026-11-29 on commit 0cd902793 in `../release_0cd902793/`, field by field.

Machine: NVIDIA GeForce RTX 4090 (24,564 MiB), driver 580.173.02, Python 3.12.3, torch
2.14.1+cu130, CUDA 13.0 (`rtx4090_env.txt`). Model: thinkingmachines/Inkling-2-Mini at
7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6, whole (file hashes: `rtx4090_snapshot_7a67ae23.sha256`),
except b5-hub, which named the model alone. `POROS_INKLING_ATTENTION` unset in every run. One run
at a time on the card. `rtx4090_status.txt` lists the runs in order with their exit codes.
Machine paths are written `<home>`.

s an update is the median of updates 3 on (updates 1 and 2 size the MoE expert cache), from the
step events (`rtx4090_<run>_summary.json`). Peaks are the receipt's, in GB.

| run | what ran | equal to the earlier runs | s an update (58ca8ddbb534; 0cd902793) | peak allocated / reserved, GB (58ca8ddbb534; 0cd902793) |
|---|---|---|---|---|
| b1-gate | the family gate's streamed-against-resident command, whole model, 4 steps | 105 of the 113 fields of `rtx4090_b1gate.json` equal to 58ca8ddbb534's; the 8 that differ are the four speed fields, the load's host RSS high-water mark (40,707,379,200 against 40,694,951,936 bytes), the nvidia-smi line (its GPU use reading) and the model path. Against 0cd902793's: 106 of 113, the same less the nvidia-smi line | streamed 12.063 (3.445; 12.069), resident 1.283 (1.235; 1.263) | streamed 6.54 GiB, resident 21.26 GiB (equal; equal) |
| b2-512 | plain `poros train`, `--seq-len 512`, 20 updates | losses and gradient norms of all 20 updates equal to both, to the last bit; final loss 1.042071357369423 (equal) | 11.966 (11.968; 12.016) | 17.458 / 22.582 (17.458 / 22.813; 17.458 / 22.393) |
| b2-cell | plain `poros train`, the default shape (8 rows an update, 1,024 tokens), 20 updates | losses and gradient norms of all 20 updates equal to both; final loss 0.800208330154419 (equal) | 16.829 (16.859; 15.712) | 16.411 / 20.670 (16.411 / 20.670; 16.985 / 21.865) |
| b5-hub | as b2-cell with the Hub online and no revision, 8 updates | losses and gradient norms of all 8 updates equal to 0cd902793's b5-hub; final loss 0.8598921578377485 (equal) | 15.805 (none; 15.851) | 16.742 / 21.525 (none; 16.742 / 21.169) |

- b1-gate (`rtx4090_b1gate.check`, `.json`, `.txt`): `VERDICT PASS`. Losses, gradient norms,
  adapter weights and eval CE bit for bit between the streamed and the resident arm; every
  attention call on the kernel in both arms (384 fused, 0 eager in the receipt's count); the
  adapters moved in both (250 of 288 tensors), every value finite. The losses (11.693094253540039
  to 11.68832015991211) are the record's. Peak GPU memory by nvidia-smi 23,140 MiB, as in the record.
- b2-512 and b2-cell (`rtx4090_<run>.check`, `rtx4090_<run>_receipt.json`, `rtx4090_<run>_config.resolved.json`,
  `rtx4090_<run>_events.jsonl`, `.txt`): `VERDICT PASS`. Of the 150 fields of `config.resolved.json`,
  against 58ca8ddbb534's, only the output folder, the fused expert check's seconds and the wording
  of `mode_why` and `softcap_loss_reason` (text changed between the commits) differ. The setup
  check chose fused attention on the kernel, as in the record. The MoE expert cache: b2-512 6.81 GiB
  and b2-cell 5.58 GiB, both equal to the record's (0cd902793's b2-cell: 6.09 GiB).
- b5-hub (`rtx4090_b5hub.*`, `rtx4090_b5hub_refs_before.txt`, `rtx4090_b5hub_refs_after.txt`):
  `VERDICT PASS`. Before the run the Hub cache had no `refs` folder; after it, `refs/main` is
  5e0e8d98e3f11390f3e0fae32cbbf6ed6e6f6e52, the revision the run resolved the plain name to
  (0cd902793's run resolved it to c9d028302cd0f035fdf8e7e91f089a4ce94d2195). Its
  `config.resolved.json` equals 0cd902793's but for the output folder and the fused expert
  check's seconds; its expert cache is 6.03 GiB.
- Adapter digests (`rtx4090_<run>.adapter`: the file's sha256, then the digest over its 288
  tensors), each equal to its 0cd902793 run's: b2-512 602f1a6f040d80c4 / b5cc72814cacf489;
  b2-cell 6c2a832d2fd81eb3 / 86ea382044db8656; b5-hub 4801024e5141a65f / 644803c298848354. The
  records on 58ca8ddbb534 hold no adapter digest to compare with.

Not kept here: the adapters and run folders, the nvidia-smi samples (`.smi`) and the model
download log.
