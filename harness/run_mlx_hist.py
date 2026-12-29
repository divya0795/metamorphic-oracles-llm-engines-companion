"""Minimal runner for historical MLX / mlx-lm versions (replay of MLX-core bug M1).

Old mlx-lm releases (0.20.x) have generate_step in mlx_lm.utils and no BatchGenerator or
LRUPromptCache, so this runner implements only the relations that need neither:
  src      generate_step, default prefill_step_size (512)
  chunk    prefill_step_size in {7, 16, 64} by pid % 3 (the main study's schedule)
  chunk4   prefill_step_size = 4 (the step size in the original bug report)
  backend  = src with MR_DEVICE=cpu
All runs may use a quantized KV cache (--kv-bits). Output format matches run_mlx.py.
"""
import argparse, json, os, sys, time

import mlx.core as mx

if os.environ.get("MR_DEVICE", "gpu") == "cpu":
    mx.set_default_device(mx.cpu)

from mlx_lm import load  # noqa: E402
try:
    from mlx_lm.generate import generate_step  # noqa: E402
except ImportError:
    from mlx_lm.utils import generate_step  # noqa: E402

TOPK = 5


def trace(model, ids, T, **kw):
    toks, idl, vals, ch = [], [], [], []
    for tok, lp in generate_step(mx.array(ids), model, max_tokens=T, **kw):
        tok = int(tok.item() if hasattr(tok, "item") else tok)
        lp = lp.astype(mx.float32).reshape(-1)
        idx = mx.argpartition(-lp, TOPK - 1)[:TOPK]
        v = lp[idx]
        o = mx.argsort(-v)
        toks.append(tok); idl.append(idx[o]); vals.append(v[o]); ch.append(lp[tok])
    I, V, C = mx.stack(idl), mx.stack(vals), mx.stack(ch)
    mx.eval(I, V, C)
    return {"tokens": toks, "top_ids": I.tolist(),
            "top_lp": [[round(x, 6) for x in r] for r in V.tolist()],
            "chosen_lp": [round(x, 6) for x in C.tolist()]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--relations", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pids", required=True)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--kv-bits", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    model, tok = load(a.model)
    keep = {int(x) for x in a.pids.split(",")}
    ps = [json.loads(l) for l in open(a.prompts)]
    ps = [p for p in ps if p["pid"] in keep]
    kv = {"kv_bits": a.kv_bits, "kv_group_size": 64, "quantized_kv_start": 0} if a.kv_bits else {}
    dev = os.environ.get("MR_DEVICE", "gpu")
    with open(a.out, "a") as f:
        for p in ps:
            msgs = [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"]}]
            ids = list(tok.apply_chat_template(msgs, add_generation_prompt=True))
            for rel in a.relations.split(","):
                t0 = time.perf_counter()
                meta = {}
                try:
                    if rel in ("src", "rep"):
                        tr = trace(model, ids, a.max_tokens, **kv)
                    elif rel == "chunk":
                        cs = [7, 16, 64][p["pid"] % 3]
                        tr = trace(model, ids, a.max_tokens, prefill_step_size=cs, **kv)
                        meta = {"prefill_step_size": cs}
                    elif rel == "chunk4":
                        tr = trace(model, ids, a.max_tokens, prefill_step_size=4, **kv)
                        meta = {"prefill_step_size": 4}
                    else:
                        raise ValueError(rel)
                    rec = {**tr, "error": None}
                except Exception as e:
                    rec = {"tokens": [], "top_ids": [], "top_lp": [], "chosen_lp": [],
                           "error": f"{type(e).__name__}: {e}"[:400]}
                rec.update({"pid": p["pid"], "relation": rel, "device": dev, "prompt_len": len(ids),
                            "meta": meta, "seconds": round(time.perf_counter() - t0, 4), "tag": a.tag})
                f.write(json.dumps(rec) + "\n")
                f.flush()


if __name__ == "__main__":
    main()
