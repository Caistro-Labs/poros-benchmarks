# Qwen3.8-27B at 1,024 tokens on the RTX 4090: the sequential placement (commit ab55109d3)

One `poros train` run, 2026-11-28, RTX 4090 (24 GB), Qwen/Qwen3.8-27B (revision 37561816), nf4, rank 16,
1 row x 8 micro-batches, rows of 1,024 tokens, seed 42, deterministic, 4 updates, `POROS_LINEAR_ATTENTION`
unset. Commit ab55109d3 (prints poros 1.0.1) is from before the measured 1,024-token runs were added to the
planner, so with path unset it kept the placement 1.0.0 takes: path `sequential`, block 4. The run's
log says so ("no measured run ... covers path efficient, so Poros kept the 1.0.0 placement: path
sequential").

| update | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| s an update | 29.97 | 28.85 | 28.72 | 28.94 |

Median of updates 2 to 4: 28.85 s. Peak allocated 19.827 GB, reserved 22.492 GB, host RAM 21.174 GB
(receipt). The same command at 1.0.1's certification commit takes path `efficient` on a full card:
`linear_attention_24317f901/D/d1_unset_*`, median of updates 2 to 4 21.73 s, same first losses.

Files: `s1024_a_receipt.json`, `s1024_a_events.jsonl`, `s1024_a_config.resolved.json`,
`s1024_a_log.txt`, `s1024_a_digest.json`. Machine paths are written `<home>`.
