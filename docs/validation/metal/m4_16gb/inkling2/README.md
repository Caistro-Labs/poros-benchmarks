# Inkling 2 Mini on the 16 GB M4: the runs behind its row

On a Mac the family trains without `--unvalidated` (`poros/core/arch_registry.py` names this
file). The catalog's row for this Mac, at 128 tokens, is `checked`: the repeat gate passed on the
whole model (below), and run C here gives its figures. It is not `validated`: no direct gate has
run on this Mac. The CUDA evidence is `docs/validation/int/4090/inkling2/README.md`.

Machine: Apple M4, 10 GPU cores, 16 GB (`apple-m4-10gpu-16gb`), macOS build 26B131. Runs of
2026-11-28, 09:01 to 10:32 CST. Machine paths are written `<path>`.

## Conditions of every run

- Tree: commit 58ca8ddbb5343a34c75a680e48877ee5d080b351 (the 1.0.1 certification
  candidate). On that commit the family was validated on CUDA only, so every training run
  here was made with `--unvalidated` (each receipt says `"support": "user_asserted"`) on the row
  `poros.metal.table.derived` gave it from its config.
- Model: `thinkingmachines/Inkling-2-Mini` by its plain name, the whole released model at Hub
  commit c9d028302cd0f035fdf8e7e91f089a4ce94d2195 (`model_revision` in each
  `config.resolved.json`), Hub offline.
- Shape: the certified Mac shape, `--recipe sft --rank 16 --block-size 1 lora_alpha=32
  lora_dropout=0 per_device_batch_size=1 gradient_accumulation_steps=1 learning_rate=2e-5`, one
  row an update; deterministic, seed 42 (the defaults). NF4 experts, the sequential path, weights
  read from the SSD, eager attention, the whole loss.
- Data: `alpaca_long32.jsonl` (32 rows), split by line: rows 1 to 24 trained (`train24.jsonl`),
  rows 25 to 32 held out (`eval8.jsonl`). No run trained on rows 25 to 32. Hashes: `split.txt`.

## The runs

| run | command beyond the shape | outcome | s an update (median, updates 2 on) | peak allocated (receipt) | swap growth (job monitor / receipt) | witness |
|---|---|---|---|---|---|---|
| A | 128 tokens, `--steps 16`, `save_steps=8` | 16 of 16 updates | 30.15 | 11.062 GB | 0 MB / 0 MB | 768 checked, 0 mismatches |
| B | as A; `poros runs stop` at 8 step events, then `poros runs continue` | stopped after 9 updates, continued to 16 | 30.04 | 10.126 GB (the continued part) | 454 MB / 0 MB | 336 checked, 0 mismatches (the continued part) |
| C | 128 tokens, `--steps 100`, `--eval eval8.jsonl` | 100 of 100 updates | 30.00 | 11.132 GB | 240 MB / 210 MB | 4,800 checked, 0 mismatches |
| D | 512 tokens, `--steps 16` | 16 of 16 updates, no watchdog stop | 45.20 | 15.157 GB | 2,582 MB / 1,613 MB | 768 checked, 0 mismatches |
| E | `poros eval` of A's run on `eval8.jsonl` | 8 of 8 rows scored | - | - | - | - |

macOS memory pressure peaked at "warn" in every run and was never critical.

- Same adapter: A's final adapter and B's (stopped and continued) have the same tensors,
  f9d1c936de1c60c89b6af4231fe35821034d0bd41309688eae8862e8520fb83d over 288 tensors
  (`adapter.tensors.sha256`); checkpoint 8 is the same in both
  (0283f7b6ce84c50efb861df83f6ff0c01b509021c880cded60eddf3383426a53). A's and B's losses are
  the same at all 16 updates.
- Held-out rows, E: base loss 1.659, trained 1.484, lower on 8 of 8 rows (`E/eval.out`).
- Held-out rows, C (train's own `--eval`): 1.659 before the first update, 1.053 after 50, 1.029
  at the end.
- 512 tokens, D: trained, at the edge of the machine: peak 15.157 GB of 16 GB, system swap grew
  2,582 MB, and the run's own receipt counts 1,613 MB, under the 2 GB at which Poros's watchdog
  stops a run (its receipt says `"spilled": true`). The plan does not yet warn at 512 tokens on
  this Mac: it says the fit is unknown, and the run starts.
- Loop layers kept on the GPU (`ran_compute`'s `mac_kept_layers` in `config.resolved.json`), as
  many as the plan's arithmetic left room for: A, B and C kept 4 (layers 6, 7, 8 and 9), D kept 2
  (layers 6 and 7).

An earlier set on the same commit and model (4 updates each, the same shape, the whole 32-row
file): the same adapter at 128 tokens with no layers kept on the GPU (`POROS_MAC_KEEP_LAYERS=0`,
peak 7.606 GB) as with the plan's kept layers, and again on a second run. Those records are
not in this folder.

## release_a2f752089/: run A on the certification commit

Run A again on commit a2f752089 (the commit the 1.0.1 recipes are certified at), with the plain
command and no `--unvalidated`, 2026-11-30 (`release_a2f752089/README.md`): 16 of 16 updates,
the same adapter tensors (f9d1c936...) and checkpoint 8 as A, the same 16 losses, 30.33 s an
update, peak 11.059 GB, swap growth 1,715 MB by the receipt. `poros check` on the model: exit
0, "Trains on this Mac", `"status": "validated"`.

## release_0cd902793/: run A on a certification candidate

Run A again on commit 0cd902793 (a 1.0.1 certification candidate), with the plain
command and no `--unvalidated`, 2026-11-29 (`release_0cd902793/README.md`): 16 of 16 updates,
the same adapter tensors (f9d1c936...) and checkpoint 8 as A, the same 16 losses, 29.85 s an
update, peak 11.114 GB, swap growth 1,907.7 MB by the receipt. `poros check` on the model: exit
0, "Trains on this Mac", `"status": "validated"`.

## The repeat gate

`../receipts/inkling-2-mini-s128/gate-repeat.json`, written by `scripts/metal/arms.py --gate
repeat --seq 128 --steps 20` on commit ff4004913 (macOS build 26B131, 2026-11-28) and verified by
`poros/metal/verify.py` from the arms' per-step, per-layer transcripts: `"pass": true`, no
failures. Three arms (`ssd`, `ssd-sync`, `ssd.2`) each trained the whole model 20 steps at 128
tokens, and the three have identical losses, logits, gradients, adapters, Adam state and
scheduler; the witness checked 2,880 of 2,880 with 0 mismatches, and swap did not grow. The
transcripts (about 0.76 MB each) are not kept here, as for every Mac gate in `../receipts/`: the
receipt carries their digests (`transcript_b2`) and its own seal (`sealed_b2`).

## What the planner reads

The Mac figures builder's rules, applied to these receipts: C gives the figures at 128 tokens
(`../receipts/inkling-2-mini-s128/`, the run with the most updates), and its 4 kept loop layers,
which a run at 128 tokens and rank 16 on this Mac keeps; D gives none (its swap grew past
`poros.metal.watchdog.SPILL_BYTES`). The row's grade, `checked`, is from the gate above.

## A note on message text in runs A to D

Runs A to D and the 128-token receipt were made on commit 58ca8ddbb534, before one recorded
reason had its final wording: it begins with `PLACEHOLDER:` in their resolved configs. Only
message text changed after that commit. `release_a2f752089/` repeats the plain command on the
release commit and ends on the same adapter.
