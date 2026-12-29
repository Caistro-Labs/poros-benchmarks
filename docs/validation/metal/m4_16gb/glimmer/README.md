# Muse Glimmer 1.5 (`muse_glimmer`) on the 16 GB M4: the runs behind its rows

On a Mac the family trains without `--unvalidated` (`poros/core/arch_registry.py` names this file).
The CUDA evidence is `docs/validation/int/4090/glimmer/README.md`.

Machine: Apple M4, 10 GPU cores, 16 GB (`apple-m4-10gpu-16gb`), macOS build 26B131, Python 3.12.16,
torch 2.15.0, transformers 5.20.2, peft 0.20.0, the 4-bit copy on an external USB4 SSD that reads
1.9 GB/s. Other apps were open.

Model: `meta-models/Muse-Glimmer-1.5-30B` at Hub commit
`4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, its whole text model (52 layers); the vision tower is
not read. The 4-bit copy was built on a Linux box with 4 CPU threads, this Mac's default: all 416
matrices equal, by hash, those this Mac makes.

## Correctness

| Check | Scope | Result |
|---|---|---|
| Repeat gate (`scripts/metal/arms.py`: read ahead, read when asked, repeat), 128 tokens, 20 updates, dropout 0.05 | whole model | pass, 3,120 of 3,120 recompute checks in each arm: `../receipts/muse-glimmer-1.5-30b-s128/gate-repeat.json` |
| The same gate, 256 tokens | whole model | pass, the same counts: `../receipts/muse-glimmer-1.5-30b-s256/gate-repeat.json` |
| Direct gate, 128 tokens, 20 updates, dropout 0.05 | first 4 real layers, both word tables whole | pass: from memory with nothing kept, from the SSD with everything kept, a repeat, and one graph with no recompute agree: `direct_gate_4_layers.json` |
| Metal against the CPU, one update, 128 tokens | the same 4 layers | loss 15.3070 and 15.3056; layer outputs differ by 0.0007 to 0.0034 (relative L2; limit 0.015); gradient cosine 0.99998 whole, 0.99994 for the worst tensor: `cpu_ref_4_layers.json`, whose `pass` is false only because no CUDA run has a first loss for four layers |
| Tiny random model of the real config.json, on the CPU (`tests/metal/test_families.py`) | every rule of the architecture | loss and every adapter gradient equal transformers' own forward, bit for bit |
| Killed with `kill -9` after 5 of 8 updates, then `poros runs continue`, 256 tokens | whole model | the adapter, Adam's state, the schedule and the random state equal an uninterrupted run's: `runs/resume/compare.txt` |
| Preference pairs (DPO), 256 tokens, 6 updates: as planned, and with nothing kept | whole model | one adapter, 3a4a2c27e9615bc6: `runs/dpo-256`, `runs/dpo-256-nothing-kept` |

The two repeat gates ran at commit 9b137b6f7, everything else here at 096f67880.

## Runs of the whole model through `poros train`

One row an update, rank 16, lr 2e-5, no dropout, `template_date=2026-12-21T12:00:00+00:00`, 2026-12-22
and 23. Each run's receipt and events are in `runs/`. Eight chats were held out and scored before and
after.

| Rows | Updates | Seconds an update (median, updates 2 on) | Process peak | Held-out loss, before to after | Swap growth | Adapter sha256 |
|---|---|---|---|---|---|---|
| chats, 256 tokens (`held-256`) | 30 | 13.83 | 9.63 GiB | 2.0555 to 1.1440 | 0 | 1c4008e622fe255c |
| the same, again (`held-256-again`) | 30 | 13.86 | 9.68 GiB | 2.0555 to 1.1440 | 584 MB | 1c4008e622fe255c |
| chats, 512 tokens (`held-512`) | 12 | 21.88 | 8.70 GiB | 1.7171 to 1.3951 | 0 | fba8e6dd482226a0 |
| chats, 1,024 tokens (`held-1024`) | 6 | 50.62 | 8.85 GiB | 1.7516 to 1.5944 | 0 | bef18400611bd45f |
| chats, 2,048 tokens (`held-2048`) | 3 | 118.46 | 10.23 GiB | 1.7511 to 1.6730 | 0 | 5069dd7db0b624e6 |
| plain text, 128 tokens (`text-128`) | 12 | 10.26 | 10.18 GiB | 1.4850 to 1.4524 | 0 | 1cf36f15e9d8eb8a |

The same runs with no rows held out, the command's default here, are the receipts behind the plan's
figures (`../receipts/muse-glimmer-1.5-30b-s256`, `-s512`, `-s1024`): the same adapters, 13.81, 21.71
and 50.31 s, swap growth 0.

Preference pairs, two rows a pass, DPO, swap growth 0: at 256 tokens 21.63 s an update and 8.56 GiB
(`dpo-256`; with nothing kept 29.87 s and 4.58 GiB), at 512 tokens 50.16 s and 7.67 GiB (`dpo-512`,
4 updates). Before the first update the run scores every pair once as its reference: 98 pairs took
18.5 minutes at 256 tokens.

**Swap: this Mac never started with free swap.** 8 to 10 GB of it was already in use when each run
began. On such a Mac it grew by 0 in most runs, and by 0.5 to 1.1 GB in three: the second 256-token
run (584 MB), an 8-update one that saved every 3 (520 MB) and the one killed and continued (1,105
MB). The memory guard stops a run at 2 GB, counted from before its first pass. A Mac whose swap is
empty at the start was not measured.

- **128 tokens trains no chat.** The model's chat template takes 154 to 177 tokens before an
  answer's first token (counted on 160 chats; the count is not recorded here). 256 is the
  shortest length that trains chats, the default, and the least `poros train` picks for chats and
  pairs from their data.

## What the run keeps in memory

`poros.metal.keep`: the forward pass's frozen products, which the recompute then need not make
again, and whole layers, read once, at the run's first block; `mac_kept` in a run's `ran_compute`
says how many. At 256 tokens every product and 15 layers, at 512 every product and 4 layers, at 1,024
129 of 416 products and no layer, at 2,048 nothing; a preference run, two rows a pass, every product
and 3 layers at 256 tokens and 122 products at 512. Neither changes a bit of the adapter. The plan leaves 3.0 GB to other apps past what it
sets aside for macOS.
