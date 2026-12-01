"""summarize.py RECORDS_DIR -- one line per pass and step from the pulled records: verdict, the four bitwise fields,
both arms' peak VRAM and s/step, host peak, losses, attention and expert compute per arm (val_attn_hook lines), wall."""
import json
import os
import re
import sys

D = sys.argv[1]
for p in ("pass_a", "pass_b"):
    steps = open(os.path.join(D, p, "steps.txt")).read() if os.path.exists(os.path.join(D, p, "steps.txt")) else ""
    env = open(os.path.join(D, p, "env.txt")).read().strip() if os.path.exists(os.path.join(D, p, "env.txt")) else ""
    print(f"== {p}: {env}")
    for n in ("step3", "step4a", "step4b", "step5a", "step5b"):
        rj, lg = os.path.join(D, p, n + ".json"), os.path.join(D, p, n + ".log")
        m = re.search(rf"^{n} rc=(\d+) (\d+)s smi_peak_mib=(\d+) MAXRSS_CHILDREN_KB (\d+)", steps, re.M)
        blk = steps.split(f"{n} rc=")[1] if f"{n} rc=" in steps else ""
        v = re.search(r"VERDICT (\w+)", blk)
        if not os.path.exists(rj):
            print(f"  {n}: no receipt; {m.group(0) if m else 'not run'}")
            continue
        r = json.load(open(rj))
        log = open(lg, errors="replace").read()
        arms = re.findall(r"VAL_ARM (\d) prepare_moe streamed=(\w+) expert_compute=(\w+) POROS_INKLING_ATTENTION=(\S+)", log)
        calls = re.findall(r"VAL_ATTN_CALLS arm=(\d) eager=(\d+) fused=(\d+)", log)
        verdicts = re.findall(r"VAL_ATTN_VERDICT arm=(\d) (\{.*\})", log)
        loads = re.findall(r"streamed MoE load: \d+ expert slabs ([a-z ]+?) \(store=(\w+)", log)
        s = r["speed"]
        print(f"  {n}: VERDICT {v.group(1) if v else '?'}; losses_bitwise {r['parity']['losses_bitwise_equal']} "
              f"grad_norms_bitwise {r['parity']['grad_norms_bitwise_equal']} adapters_bitwise "
              f"{r['parity']['adapter_weights_bitwise_equal']} eval_ce_bitwise {r['quality']['eval_ce_bitwise_equal']}; "
              f"peak VRAM streamed {s['streamed_peak_vram_bytes'] / 2**30:.2f} GiB resident "
              f"{s['resident_peak_vram_bytes'] / 2**30:.2f} GiB; s/step streamed {s['streamed_sec_per_step']:.3f} "
              f"resident {s['resident_sec_per_step']:.3f}; host peak {int(m.group(4)) / 2**20:.1f} GiB; "
              f"nvidia-smi peak {m.group(3)} MiB; wall {m.group(2)} s" if m else "")
        print(f"     losses {r['streamed']['losses']}; eval CE {r['quality']['eval_ce_streamed']}")
        print(f"     arms {arms}; attention calls {calls}; loads {loads}")
        for a, vj in verdicts:
            vv = json.loads(vj)
            print(f"     attention verdict arm {a}: path {vv.get('path')} ({vv.get('why')})")
