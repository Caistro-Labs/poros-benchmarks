# Inkling 2 Mini on the 16 GB M4 at commit a2f752089 (2026-11-30)

Run A of `../README.md` again on commit a2f7520893fc01f5d4a0b61499663be3a11b18f7 (the commit the
1.0.1 recipes are certified at), with the plain command: on this commit the family is validated
on a Mac, so the run has no `--unvalidated`. Then `poros check` on the model.

Machine: Apple M4, 10 GPU cores, 16 GB (`apple-m4-10gpu-16gb`), macOS build 26B131. Run of
2026-11-30, 22:39 to 22:48 UTC. Machine paths are written `<path>`.

- Tree (`tree.txt`): the Mac's copy of the source has 7,764 files, each equal by sha256 to the
  file of commit a2f752089 (the manifest of a `git archive` of the commit).
- Model, shape and data as in `../README.md`: `thinkingmachines/Inkling-2-Mini` by its plain name
  at Hub commit c9d028302cd0f035fdf8e7e91f089a4ce94d2195 (`model_revision`), Hub offline;
  `--recipe sft --rank 16 --block-size 1 lora_alpha=32 lora_dropout=0 per_device_batch_size=1
  gradient_accumulation_steps=1 learning_rate=2e-5 --seq-len 128 --steps 16 save_steps=8`, rows 1
  to 24 of `alpaca_long32.jsonl` (`train24.jsonl`, the same sha256 as `../split.txt`). The command:
  `A/command.txt`.

## A against the record of 2026-11-28 (commit 58ca8ddbb534, `../A/`) and the run at 0cd902793

| | a2f752089, plain command | 58ca8ddbb534, `--unvalidated` | 0cd902793, plain command (`../release_0cd902793/`) |
|---|---|---|---|
| outcome | 16 of 16 updates, exit 0 | 16 of 16 updates, exit 0 | 16 of 16 updates, exit 0 |
| adapter tensors (`adapter.tensors.sha256`, 288 tensors) | f9d1c936de1c60c89b6af4231fe35821034d0bd41309688eae8862e8520fb83d | the same | the same |
| checkpoint 8 (`checkpoints.tensors.sha256`) | 0283f7b6ce84c50efb861df83f6ff0c01b509021c880cded60eddf3383426a53 | the same | the same |
| losses and gradient norms (`events.jsonl`) | all 16 equal to the record's and to 0cd902793's | | |
| loop layers kept on the GPU (`ran_compute.mac_kept_layers`) | 6, 7, 8, 9 | 6, 7, 8, 9 | 6, 7, 8, 9 |
| s an update (median, updates 2 on) | 30.33 | 30.15 | 29.85 |
| receipt `s_per_step` | 30.8489 | 30.6175 | 30.4381 |
| peak allocated (receipt) | 11.059 GB | 11.062 GB | 11.114 GB |
| swap growth (job monitor / receipt) | 1,668 MB / 1,715 MB (`"spilled": true`) | 0 MB / 0 MB | 1,846 MB / 1,907.7 MB (`"spilled": true`) |
| witness | 768 checked, 0 mismatches | 768 checked, 0 mismatches | 768 checked, 0 mismatches |
| receipt `support` | absent (a validated family) | `user_asserted` | absent |

The run's first output line was Poros's note that other applications held memory the run might
need ("memory is short right now", `A/train.err`), as at 0cd902793. The swap growth above stayed
under the 2 GB at which the memory guard stops a run (`poros.metal.watchdog.SWAP_STOP_BYTES`) and
passed the 250 MB past which a run's memory figures may read low (`SPILL_BYTES`), so the receipt
says `"spilled": true`. macOS memory pressure peaked at "warn" (`A/mon.json`, `pressure_peak` 2)
and was never critical. The reason `ran_compute` gives for the kept layers is
"matched to a measured run on a Mac of this class at this sequence length, rank, and batch shape".

## poros check (`check/`)

`poros check thinkingmachines/Inkling-2-Mini`: exit 0, "Trains on this Mac" (`check/check.out`).
With `--json`: exit 0, `"status": "validated"`, `"entry": "moe"` (`check/check-json.out`).
Both wrote nothing to stderr.

Not kept here: the adapter and checkpoints (9.2 GB in the run folder) and the run's status file.
