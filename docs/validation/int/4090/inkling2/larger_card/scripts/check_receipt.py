"""check_receipt.py RECEIPT.json LOG --expert-compute MODE --attention MODE [--reused] -- the run sheet's pass conditions for one moe_absolute_gate.py step
(steps 3 to 5 of the validation run), each printed with what it read; last line VERDICT PASS|FAIL.
Both arms must have trained (the receipt's adapters record: a receipt written before it existed FAILS here) and run the
expert compute and the attention given (each arm's report and attention record: fused needs the kernel verdict, fused
calls and no eager one; eager the reverse; a missing record FAILS); "falling" is reported, not counted.
--reused (step 5's second run): both arms' load lines say "expert slabs reused"."""

import json
import math
import re
import sys

import argparse

ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
ap.add_argument("receipt")
ap.add_argument("log")
ap.add_argument("--reused", action="store_true")
ap.add_argument("--expert-compute", required=True, choices=("reference", "fused"),
                help="the expert compute both arms must have run")
ap.add_argument("--attention", required=True, choices=("fused", "eager"),
                help="the attention both arms must have run (the receipt's per-arm record)")
args = ap.parse_args()
receipt, log, reused = args.receipt, args.log, args.reused
checks = []


def check(name, ok, said):
    checks.append(bool(ok))
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {said}")


text = open(log, errors="replace").read()
verdicts = re.findall(r"ABSOLUTE GATE (PASS|FAIL)", text)
check("log's last ABSOLUTE GATE line", verdicts and verdicts[-1] == "PASS", verdicts[-1:] or "none")
try:
    r = json.load(open(receipt))
except (OSError, ValueError) as exc:
    check("receipt", False, exc)
    print("VERDICT FAIL")
    sys.exit(1)
for k in ("losses_bitwise_equal", "grad_norms_bitwise_equal", "adapter_weights_bitwise_equal"):
    check(f"parity.{k}", r["parity"].get(k) is True, r["parity"].get(k))
check("quality.eval_ce_bitwise_equal", r["quality"].get("eval_ce_bitwise_equal") is True,
      r["quality"].get("eval_ce_bitwise_equal"))
check("streamed arm dense_streamed true", r["streamed"]["report"].get("dense_streamed") is True,
      r["streamed"]["report"].get("dense_streamed"))
check("resident arm dense_streamed false", r["resident"]["report"].get("dense_streamed") is False,
      r["resident"]["report"].get("dense_streamed"))
check("receipt passed", r.get("passed") is True, r.get("passed"))
for arm in ("streamed", "resident"):
    ran = (r[arm].get("report") or {}).get("expert_compute")
    check(f"{arm} expert compute {args.expert_compute}", ran == args.expert_compute, ran)
    # the attention as the arm ran it (moe_absolute_gate.py's AttentionRecord): missing is a FAIL
    seen = r[arm].get("attention") or {}
    calls = seen.get("calls") or {}
    path = (seen.get("verdict") or {}).get("path")
    if args.attention == "fused":
        ok = path == "kernel" and calls.get("fused", 0) > 0 and calls.get("eager", 1) == 0
    else:
        ok = calls.get("eager", 0) > 0 and calls.get("fused", 1) == 0
    check(f"{arm} attention {args.attention}{' on the kernel' if args.attention == 'fused' else ''}",
          ok, {"calls": calls or None, "verdict path": path,
               "why": (seen.get("verdict") or {}).get("why")})
    losses = r[arm]["losses"]
    check(f"{arm} losses finite", all(math.isfinite(x) for x in losses), losses)
    # both arms trained: the receipt's own record (adapters moved by a finite, nonzero amount; every
    # loss, gradient norm and weight finite), from moe_absolute_gate.py's adapters_moved
    moved = r[arm].get("adapters") or {}
    check(f"{arm} trained (adapters moved, all finite)", moved.get("trained") is True,
          {k: moved.get(k) for k in ("moved", "tensors", "max_abs_change", "finite", "trained")})
losses = r["streamed"]["losses"]
print(f"note losses falling (last below first): {losses[-1] < losses[0]}, {losses[0]} -> {losses[-1]}; "
      f"step by step: {all(b < a for a, b in zip(losses, losses[1:]))} (reported, not counted: four "
      "plain-SGD steps at 2e-4 move a loss less than its noise)")
if reused:
    lines = re.findall(r"streamed MoE load: \d+ expert slabs ([a-z]+)", text)
    check("both loads reused the store", len(lines) >= 2 and all(x == "reused" for x in lines), lines)
s = r["speed"]
print(f"record peak_vram streamed {s['streamed_peak_vram_bytes'] / 2**30:.2f} GiB, resident "
      f"{s['resident_peak_vram_bytes'] / 2**30:.2f} GiB; sec_per_step streamed {s['streamed_sec_per_step']:.3f}, "
      f"resident {s['resident_sec_per_step']:.3f}; load host RSS {r['load_host_rss_high_water_bytes'] / 2**30:.1f} GiB")
print("VERDICT", "PASS" if all(checks) else "FAIL")
sys.exit(0 if all(checks) else 1)
