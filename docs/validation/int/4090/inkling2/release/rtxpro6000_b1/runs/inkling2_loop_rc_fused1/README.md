# inkling2_loop_rc_fused1

A LoRA adapter for `<home>/poros_rc/fg_models/thinkingmachines_Inkling-2-Mini__snapshot0`, trained with Poros.

| | |
|---|---|
| base model | `<home>/poros_rc/fg_models/thinkingmachines_Inkling-2-Mini__snapshot0` |
| trained with | Poros 1.0.1, classic |
| data | `oasst_long2400.jsonl` |
| steps | 100 |
| LoRA | rank 16, alpha 32 |
| length | 512 tokens |
| base weights | NF4 (the adapter trained against them) |

## Use it

- A standalone model for transformers, vLLM or TGI: `poros export <this folder> --format merged --output ./merged`.
- The adapter alone: PEFT's `PeftModel.from_pretrained(base, "<this folder>")`, on the NF4 base.

`receipt.json` holds the run's settings and measured numbers, and `events.jsonl` every step.
