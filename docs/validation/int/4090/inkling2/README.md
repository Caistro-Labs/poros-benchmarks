# Inkling 2 Mini (`inkling2_loop`, `inkling2_loop_text`): the evidence for its validated status

Validated on CUDA (`poros/core/arch_registry.py`). On a Mac it trains without `--unvalidated`;
the catalog's Mac row (the 16 GB M4, 128 tokens) is `checked`: the repeat gate passed on the whole
model there, and no direct gate has run (`docs/validation/metal/m4_16gb/inkling2/`). This
folder holds the CUDA validation run's evidence. The records under `release_a2f752089/` ran on
commit a2f752089 (the commit the 1.0.1 recipes are certified at, 2026-11-30), those under
`release_0cd902793/` on commit 0cd902793 (a 1.0.1 certification candidate, 2026-11-29), those under
`release/` on commit 58ca8ddbb534 (a 1.0.1 certification candidate, 2026-11-27); every other
record ran on a work head
of 2026-11-26 or 27. Machine paths are written `<home>`.

Model: thinkingmachines/Inkling-2-Mini at 7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6 (released
NVFP4/MXFP8 experts), whole, 24 layers, 128 experts.

## release_a2f752089/ (commit a2f752089, 2026-11-30)

The RTX 4090 runs of `release/` again on the certification commit (`release_a2f752089/README.md`):
b1-gate PASS, 105 of its 113 fields equal to the record (the rest: speed, the load's host RSS,
the nvidia-smi line, the model path); b2-512 and b2-cell with the losses and gradient norms of
all 20 updates equal to the record's, 11.97 and 16.83 s an update; b5-hub (the Hub online, no
revision, 8 updates) PASS, with the losses and gradient norms of all 8 updates and the adapter
equal to `release_0cd902793/`'s. Every adapter equals its `release_0cd902793/` run's.

## release_0cd902793/ (commit 0cd902793, 2026-11-29)

The RTX 4090 runs of `release/` again on commit 0cd902793 (a 1.0.1 certification candidate; `release_0cd902793/README.md`):
b1-gate PASS, 101 of its 109 fields equal to the record (the rest: speed, the load's host RSS,
the nvidia-smi line, the model path); b2-512 and b2-cell with the losses and gradient norms of
all 20 updates equal to the record's, 12.02 and 15.71 s an update; b5-hub (the Hub online, no
revision, 8 updates) PASS.

## release/ (commit 58ca8ddbb534, 2026-11-27)

The checks again on commit 58ca8ddbb534 (the 1.0.1 certification candidate), the family
validated and the tiled attention the default. `release/rtx4090_status.txt`,
`release/rtxpro6000_gate_status.txt` and `release/rtxpro6000_quality_status.txt` list every run
with its verdict.

- `release/rtxpro6000_b1/RESULT.txt` (RTX PRO 6000, 95.03 GiB): the family gate's inkling2_loop
  row, every line PASS, `FAILS=0`: check (validated); `efficient` and `fast` refused before
  training; sequential twice bit for bit (digest fadf8bfbce7c5e79); the reference experts twice bit
  for bit; refcheck over 100 updates (fused against reference mean |dloss| 0.00174, max 0.00530;
  the reference's own noise mean 0.0196, max 0.0674); streamed against resident bit for bit
  (losses, grad norms, adapters, eval CE); resume (steps 5-7 and 288 adapter tensors equal).
- `release/rtx4090_b1gate.json` (RTX 4090): the row's streamed-against-resident command on the
  whole model, bit for bit, every attention call on the kernel in both arms (none eager); peak
  6.54 GiB streamed.
- `release/rtxpro6000_a2_3.json`, `release/rtxpro6000_a2_4a.json`, `release/rtxpro6000_a2_4b.json`,
  `release/rtxpro6000_a2_5a.json`, `release/rtxpro6000_a2_5b.json`: steps 3 to 5 on the larger
  card, each with its `.check` beside it: 5 of 5 pass.
- `release/rtx4090_b2cell_summary.json`, `release/rtx4090_b2cell_receipt.json` (RTX 4090): plain
  `poros train` at the default shape (8 rows an update, rows of 1,024 tokens), 20 updates: 16.86 s
  an update (median of updates 3 to 20), 15.28 GiB allocated, 19.25 GiB reserved. The planner's
  cell reads this run.
- `release/rtx4090_b2512_summary.json`, `release/rtx4090_b2512_receipt.json` (RTX 4090): the same
  at 512 tokens: 11.97 s an update, 16.26 GiB allocated, 21.25 GiB reserved.
- `release/rtxpro6000_b2_events.jsonl`, `release/rtxpro6000_b2_eval48.txt` (RTX PRO 6000): 200
  updates with the plain command, held-out loss 1.493 to 1.042; `poros eval` on the reloaded
  adapter: loss 1.201 (base) to 0.928, lower on 10 of 10 rows.
- `release/g5_q1_host.json`, `release/g5_q2_host.json` (AWS g5.2xlarge: one A10G, 24 GB, 32 GiB of
  RAM, no swap): the default run and the 512-token run at a steady speed with no swap; system RAM
  taken (available at the start less its lowest sample) 20.5 GiB and 19.9 GiB.
- `release/rtx4090_b3_step1.txt`: the CPU tests on the box: 135 passed, 4 failed, 4 skipped. The
  four failures are tests that expected an older refusal's error class; the tests were corrected
  after this run. `release/rtx4090_b3_step2.txt`, `release/rtx4090_b4.txt` and
  `release/cpu_tiny_checkpoint_tests.txt`: the released formats converted and compared with the
  official implementation: all pass.

## family_gate/ (RTX 4090, 23.52 GiB, torch 2.14.1+cu130, transformers 5.22.2)

`scripts/family_gate.sh`, the inkling2_loop row, on the work head with the registry status alone
flipped (the gate's check needs `validated`, and its runs train without `--unvalidated`).

- `fg2_RESULT_harness_before_fix.txt`: the row with the gate as it was. check, repeat (sequential
  twice bit for bit, digest 0bd50c1bff54095c), moe-gate and resume pass; its five FAILs were the
  gate's own: `refused.py` read `code` and `message` at the top of `poros.error.v1` (they sit under
  `error`), and `scripts/family_gate/families.tsv` expected the reference expert compute (the family
  runs its fused kernels). Both fixed in the gate since; `refused_eff.txt`, `refused_fast.txt`,
  `ran_seq.json`, `ran_rep.json` are the same runs' records read again by the fixed helpers: all
  pass.
- `inkling2_loop_moe_gate.json`: streamed against resident on the whole model, 64 tokens (4 rows),
  4 steps, dropout 0.05: losses, grad norms, adapters and eval CE bit for bit; resident peak
  22.09 GiB allocated. `moegate64_1e9a3a969.json`: the same command on the unflipped work head.
- `inkling2_loop_resume.json`: 8 updates saving at 4, resumed: steps 5-7 and all 288 adapter
  tensors equal.
- `fg3_moeref_RESULT.txt`: moe-ref, the reference experts trained twice on the sequential path:
  bit for bit, digest 5cc7236601832a3c.
- `inkling2_loop_refcheck.json`, `fg4_refcheck_runs.log`: refcheck, 100 updates each at 512
  tokens: fused against reference mean |dloss| 0.00134, max 0.00512; the reference's own noise
  (1 x 8 against 2 x 4) mean 0.0195, max 0.0671: pass. First ten updates' mean loss to the last
  ten's: 1.139 to 1.053 (reference), 1.139 to 1.052 (fused), 1.134 to 1.061 (reference, 2 x 4).

## oracle/ (CPU, transformers 5.24.0 as the official implementation)

- `step1_cpu_tests.txt`: the run sheet's step 1: 129 passed, 2 skipped.
- `step2_layers0-17.txt`, `step2_layers0-23.txt`, `diag17.json`, `diag23.json`: step 2 on slices of
  the release (9 experts): every converted tensor equal to transformers' own; logits within
  1.75e-6 and 1.12e-6; gradients within 4.58e-5 and 6.10e-5 per tensor, over the then 1e-5.
- `noise.json`, `noise_rows.csv` (every parameter): layers 0-11, 9 experts (the official class
  refuses a loop at layer 0, so the 6 layers before it stay; one loop block). Official fp32 against
  official fp64 (its experts on its own per-expert loop: grouped_mm has no fp64 kernel): max
  4.55e-5, median 1.30e-5. Poros fp32 against official fp64: max 4.77e-5, median 1.20e-5; per
  tensor 0.93x the official's own error at the median, 1.4x at p99, 2.64x at most. Poros fp64
  against official fp64: max 4.6e-15, the losses equal. The official model against itself with
  its other experts kernel (fp32): max 2.28e-5. Both fp64 runs audited: no op returned a float
  that was not fp64. Hence `tests/moe/test_inkling2_oracle.py`: a slice of the release to 1e-4 in
  fp32, both decoders to 1e-12 in fp64.

## larger_card/ (AWS g7e.2xlarge: RTX PRO 6000 Blackwell Server Edition, 96 GB, driver 620.70.06)

The run sheet's steps 3 to 5 need the whole model's resident arm, which does not fit 24 GB (at
256 tokens on the 4090: 21.85 GiB allocated and 782 MiB more asked). The scripts are in
`larger_card/scripts/` (the RTX 4090 venv's packages, installed from its `pip freeze`). Two passes:
A, the work head dad408efe; B, the same with the staged tiled attention and
`POROS_INKLING_ATTENTION=fused` (unset, that tree runs today's eager attention): the kernel path
ran in every arm of pass B, 432 attention calls an arm. `summary.txt` has every number.

- Steps 3, 4a (512), 4b (512, NF4 experts), 5a and 5b (SSD store, the second reusing it): bit for
  bit in all ten runs; 5b's loads reused the store in both arms.
- The run sheet's "losses finite and falling" (`check_receipt.py`: the last loss below the first)
  failed in 5 of the 10 runs. The script's default input is four short sentences padded with
  `<|endoftext|>` to the length, no attention mask, the ids as labels: 85% of step 3's loss targets
  (92% at 512) are a pad after a pad, which is why its loss is 21 to 23, and 4 plain-SGD steps at
  2e-4 move it by less than its run-to-run noise. `tok_check.json` counts it. Learning is shown by
  refcheck's runs above (AdamW at 1e-4 through `poros train`, 100 updates on real text).
- `extra/` (extra evidence, not the run sheet's steps), the step-3 command with 32 steps on both
  trees, bit for bit in all four: with the script's own real-text input (`--padded-rows 4`:
  oasst1 rows, a mask, pads out of the loss) the loss is 1.07 and stays there (1.0743 to 1.0740;
  1.0713 to 1.0720: plain SGD at 2e-4); with the default input it falls 21.754 to 21.483 and
  21.748 to 21.479 (the model learning the pad). The eval CE stays pad-dominated in both (22.0
  to 22.3): its four sentences take the default padding whatever the training input.
- `pass_a/step5a_ebs_stopped.log`: pass A's first step 5a, its store on the EBS root volume (about
  130 MB/s of O_DIRECT reads, 62-94 GB a step), stopped after 21 minutes; 5a and 5b ran again with
  the store on the instance NVMe (`run_steps_5.sh`; the step drivers are not kept in this folder),
  as pass B's did.
- Every arm of both passes ran `moe_expert_compute=reference` (the gate script's default then).
- `larger_card/scripts/check_receipt.py` now takes the modes a run must show, `--expert-compute` and
  `--attention`, and checks them in EACH arm's own record (the receipt now holds each arm's
  attention: calls by path and the verdict): fused needs the kernel verdict, fused calls and no
  eager one; a missing record, both arms on the torch tiling, or arms that differ FAIL. The drivers
  recorded here call the earlier version, with no modes; tonight's driver gives them.
- `larger_card/scripts/check_receipt.py` also counts the receipt's `passed` and both arms trained
  (the receipt's adapters record: moved by a finite, nonzero amount, every loss, gradient norm and
  weight finite), and reports "falling" without counting it. `summary.txt` was written by the
  version that counted "falling" and had no adapters record to read; a receipt written before that
  record existed FAILS the current script.
- `run_steps.sh` and `run_steps_attn.sh` now wait up to 15 minutes for an idle
  card and count a step that never starts as a failure (`FAILS`), as `run_steps_5.sh` and
  `run_steps_attn2.sh` did when they ran. Of the recorded runs only `run_steps_attn.sh`'s first
  start met a busy card (all five steps refused, `FAILS=0`: the stopped pass-A gate still
  exiting); `run_steps_attn2.sh` ran pass B whole after it.

## small_card/ (RTX 4090 with memory held back, commit d0686f94a, 2026-11-28)

The command with `--force` and 15,902 or 11,806 MiB of the card free, at 512 and 1,024 tokens:
four runs of 8 updates, 9.05 to 9.85 GiB allocated at peak, the expert cache at one layer
(`small_card/README.md`).

## A note on message text in `release/`

The runs under `release/` were made on commit 58ca8ddbb534, before some run messages had their
final wording: a few recorded reasons in their configs and events begin with `PLACEHOLDER:`.
Only message text changed after that commit. `release_a2f752089/` repeats the runs on an RTX 4090
at the release commit, with the final text and the same losses and gradient norms.
