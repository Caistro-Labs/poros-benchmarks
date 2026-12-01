"""val_tok_check.py MODEL TREE -- what scripts/moe_absolute_gate.py feeds the model by default (no --padded-rows):
its four TRAIN_TEXTS through the model's own tokenizer with padding="max_length" at each run-sheet length, and the
labels it trains on (input_ids itself: _train_adapter_steps sets labels = input_ids, no attention mask). Counts the
pad positions and how many of the loss's targets are pads. CPU, tokenizer only."""
import json
import sys

sys.path.insert(0, sys.argv[2])
sys.path.insert(0, sys.argv[2] + "/scripts")
from transformers import AutoTokenizer  # noqa: E402

import moe_absolute_gate as G  # noqa: E402

tok = AutoTokenizer.from_pretrained(sys.argv[1], use_fast=True)
had_pad = tok.pad_token_id is not None
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
out = {"pad_token": tok.pad_token, "pad_token_id": tok.pad_token_id, "tokenizer_had_pad": had_pad,
       "eos_token": tok.eos_token, "padding_side": tok.padding_side, "vocab": len(tok)}
for seq in (64, 256, 512):
    enc = tok(G.TRAIN_TEXTS, return_tensors="pt", padding="max_length", truncation=True, max_length=seq,
              add_special_tokens=True)
    ids = enc["input_ids"]
    real = enc["attention_mask"].sum(dim=1).tolist()
    pads = (ids == tok.pad_token_id).sum().item()
    # the loss's targets: positions 1..seq-1 of labels = input_ids (shifted inside the model's loss)
    tgt = ids[:, 1:]
    out[f"seq{seq}"] = {"shape": list(ids.shape), "real_tokens_per_row": real, "pad_positions": pads,
                        "targets": tgt.numel(), "pad_targets": (tgt == tok.pad_token_id).sum().item(),
                        "pad_target_share": round((tgt == tok.pad_token_id).float().mean().item(), 4),
                        "first_row_tail_ids": ids[0, -5:].tolist()}
print(json.dumps(out, indent=1))
