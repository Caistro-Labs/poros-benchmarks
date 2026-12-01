"""Attention and expert-compute log for the larger-card gate runs (imported at startup by val_attn_hook.pth in the run's venv;
it acts only when POROS_VAL_ATTN_LOG is set and the process runs scripts/moe_absolute_gate.py). It changes nothing a
run computes: it wraps, counts and prints.

Printed to the gate's own log (stdout), with the arm they belong to:
  VAL_ARM <n> prepare_moe streamed=<bool> expert_compute=<MoeConfig.expert_compute>   (at each prepare_moe call)
  VAL_ATTN_VERDICT {...}   modeling.model_verdict's result (the tiled attention's one path, kernel or torch), where the
                           tree has it and the model runs the fused attention
  VAL_ATTN_CALLS arm=<n> eager=<calls> fused=<calls>   Attention.forward calls by path since the previous prepare_moe
                           (eager: ctx.attention is None, as in a tree without the switch)
"""
import os
import sys

if os.environ.get("POROS_VAL_ATTN_LOG") and any(a.endswith("moe_absolute_gate.py") for a in sys.argv[:1]):
    import atexit
    import json

    _counts = {"eager": 0, "fused": 0}
    _arm = [0]

    def _flush(label):
        print(f"VAL_ATTN_CALLS arm={_arm[0]} eager={_counts['eager']} fused={_counts['fused']} ({label})", flush=True)
        _counts["eager"] = _counts["fused"] = 0

    def _install():
        import poros.moe.inkling2.modeling as M
        import poros.moe.prepare as P

        real_forward = M.Attention.forward

        def forward(self, hidden, key_hidden, value_hidden, ctx, *a, **k):
            _counts["fused" if getattr(ctx, "attention", None) is not None else "eager"] += 1
            return real_forward(self, hidden, key_hidden, value_hidden, ctx, *a, **k)

        M.Attention.forward = forward
        if hasattr(M, "model_verdict"):
            real_verdict = M.model_verdict

            def model_verdict(*a, **k):
                v = real_verdict(*a, **k)
                print("VAL_ATTN_VERDICT arm=%d %s" % (_arm[0], json.dumps(v, default=str)), flush=True)
                return v

            M.model_verdict = model_verdict
        real_prepare = P.prepare_moe

        def prepare_moe(model, config, *a, **k):
            if _arm[0]:
                _flush("before the next arm's prepare")
            _arm[0] += 1
            print(f"VAL_ARM {_arm[0]} prepare_moe streamed={getattr(config, 'streamed', None)} "
                  f"expert_compute={getattr(config, 'expert_compute', None)} "
                  f"POROS_INKLING_ATTENTION={os.environ.get('POROS_INKLING_ATTENTION')!r}", flush=True)
            return real_prepare(model, config, *a, **k)

        P.prepare_moe = prepare_moe

    try:  # the tree is on sys.path already (PYTHONPATH); the gate imports these itself a moment later
        _install()
        print("VAL_HOOK installed", flush=True)
    except Exception as exc:  # the log is lost, the run is not
        print(f"VAL_HOOK not installed: {type(exc).__name__}: {exc}", flush=True)
    atexit.register(lambda: _flush("at exit"))
