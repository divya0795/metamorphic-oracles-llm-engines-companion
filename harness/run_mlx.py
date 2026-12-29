"""Source and follow-up runs on MLX-LM, one JSON line per (prompt, relation).

Every run is greedy and generates exactly --max-tokens tokens (no stop on EOS), so the
source and follow-up are aligned position by position. For each generated position we
record the chosen token, its log-probability and the top-K (id, log-probability) pairs.

Relations (follow-up runs; `src` is the source run shared by all of them):
  rep      the source configuration again (run-to-run control)
  batch    co-scheduled in BatchGenerator with 3 unrelated prompts of other lengths and
           budgets (16, 40, T+8): pid even, all inserted together (target slot pid % 4);
           pid odd, the target joins the running batch after the 16-token mate finishes
  prefix   served from mlx-lm's LRUPromptCache after a different request warmed it
           (pid even: other prompt with the same system message; pid odd: the first half
           of this prompt), i.e. the engine's own trie lookup + trim path
  chunk    prefill_step_size in {7, 16, 64} (by pid % 3) instead of 2048
  spec     speculative decoding with a draft model, num_draft_tokens in {2, 3, 4}
  cont     n = T/2 tokens, then a second call continuing from the kept cache for T/2
  backend  = `src` run with MR_DEVICE=cpu (a separate process; see run_all.sh)

Usage: run_mlx.py --model DIR [--draft DIR] --prompts prompts.jsonl --relations src,rep,...
                  --out out.jsonl [--split eval|calib|all] [--limit N] [--max-tokens 64]
The MR_DEVICE environment variable (gpu|cpu) selects the default MLX device.
"""
import argparse, json, os, random, sys, time

import mlx.core as mx

if os.environ.get("MR_DEVICE", "gpu") == "cpu":
    mx.set_default_device(mx.cpu)

from mlx_lm import load  # noqa: E402
from mlx_lm.generate import BatchGenerator, generate_step, speculative_generate_step  # noqa: E402
from mlx_lm.models.cache import (LRUPromptCache, make_prompt_cache,  # noqa: E402
                                 trim_prompt_cache)

TOPK = 5


def step_arrays(tok, lp):
    lp = lp.astype(mx.float32).reshape(-1)
    idx = mx.argpartition(-lp, TOPK - 1)[:TOPK]
    vals = lp[idx]
    order = mx.argsort(-vals)
    return idx[order], vals[order], lp[int(tok)]


class Trace:
    """Keeps the per-step top-K on the device; one host sync at the end of a run."""

    def __init__(self):
        self.tokens, self._ids, self._vals, self._chosen = [], [], [], []

    def add(self, tok, lp):
        i, v, c = step_arrays(tok, lp)
        self.tokens.append(int(tok)); self._ids.append(i); self._vals.append(v); self._chosen.append(c)

    def as_dict(self):
        if not self.tokens:
            return {"tokens": [], "top_ids": [], "top_lp": [], "chosen_lp": []}
        ids, vals, ch = mx.stack(self._ids), mx.stack(self._vals), mx.stack(self._chosen)
        mx.eval(ids, vals, ch)
        return {"tokens": self.tokens, "top_ids": ids.tolist(),
                "top_lp": [[round(x, 6) for x in r] for r in vals.tolist()],
                "chosen_lp": [round(x, 6) for x in ch.tolist()]}


def encode(tok, p):
    msgs = [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"]}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True)
    if hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    return list(ids)


PROCS = None  # logits processors applied to every run (set by --rep-penalty)


def run_plain(model, ids, T, **kw):
    tr = Trace()
    for tok, lp in generate_step(mx.array(ids), model, max_tokens=T, logits_processors=PROCS, **kw):
        tr.add(tok, lp)
    return tr, {}


def run_batch(model, ids, T, mates, slot, late):
    """Target co-scheduled with 3 mates of other lengths and budgets (16, 40, T+8).
    late=False: all four are inserted together, target at position `slot`.
    late=True:  the mates start first; the target joins the running batch after the
                16-token mate finishes (continuous batching with a late arrival)."""
    budgets = [16, 40, T + 8]
    gen = BatchGenerator(model, max_tokens=T + 8, completion_batch_size=8, prefill_batch_size=8)
    procs = (lambda mine: [list(PROCS)] if (mine and PROCS) else [[]])
    tr = Trace()
    done = set()
    if late:
        uids = gen.insert(list(mates), max_tokens=budgets,
                          logits_processors=[[] for _ in mates])
        target = None
        while target is None:
            for r in gen.next_generated():
                if r.finish_reason is not None:
                    done.add(r.uid)
            if uids[0] in done:
                (target,) = gen.insert([ids], max_tokens=[T], logits_processors=procs(True))
                uids = uids + [target]
    else:
        prompts, bud = list(mates), list(budgets)
        prompts.insert(slot, ids)
        bud.insert(slot, T)
        lps = [[] for _ in prompts]
        lps[slot] = procs(True)[0]
        uids = gen.insert(prompts, max_tokens=bud, logits_processors=lps)
        target = uids[slot]
    while target not in done:
        resps = gen.next_generated()
        if not resps:
            break
        for r in resps:
            if r.uid == target:
                tr.add(r.token, r.logprobs)
            if r.finish_reason is not None:
                done.add(r.uid)
    gen.close()
    return tr, {"slot": None if late else slot, "join": "late" if late else "start",
                "mate_lens": [len(m) for m in mates]}


def run_prefix(model, ids, T, warm_ids):
    lru = LRUPromptCache(max_size=4)
    c = make_prompt_cache(model)
    gen = [t for t, _ in generate_step(mx.array(warm_ids), model, max_tokens=8, prompt_cache=c)]
    key = warm_ids + gen  # generate_step has fed every yielded token into the cache
    assert c[0].offset == len(key), (c[0].offset, len(key))
    lru.insert_cache("m", key, c)
    cache, rest = lru.fetch_nearest_cache("m", ids)
    reused = len(ids) - len(rest)
    if cache is None:
        cache = make_prompt_cache(model)
    tr = Trace()
    for tok, lp in generate_step(mx.array(rest), model, max_tokens=T, prompt_cache=cache,
                                  logits_processors=PROCS):
        tr.add(tok, lp)
    return tr, {"reused_tokens": reused, "warm_len": len(warm_ids)}


def run_spec(model, draft, ids, T, nd):
    tr = Trace()
    acc = 0
    for tok, lp, from_draft in speculative_generate_step(mx.array(ids), model, draft,
                                                         num_draft_tokens=nd, max_tokens=T,
                                                         logits_processors=PROCS):
        tr.add(tok, lp)
        acc += int(from_draft)
    return tr, {"num_draft_tokens": nd, "accepted": acc}


def run_cont(model, ids, T):
    n = T // 2
    c = make_prompt_cache(model)
    tr = Trace()
    first = []
    for tok, lp in generate_step(mx.array(ids), model, max_tokens=n, prompt_cache=c):
        tr.add(tok, lp); first.append(int(tok))
    assert c[0].offset == len(ids) + n, (c[0].offset, len(ids) + n)
    # The last token was fed during the first call; trim it and resubmit it, as a
    # client continuing a completion from its kept cache does.
    trim_prompt_cache(c, 1)
    for tok, lp in generate_step(mx.array(first[-1:]), model, max_tokens=T - n, prompt_cache=c):
        tr.add(tok, lp)
    return tr, {"split_at": n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--relations", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pids", default="")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--tag", default="")
    ap.add_argument("--rep-penalty", type=float, default=0.0,
                    help="apply a repetition penalty processor to every run (historical replays)")
    a = ap.parse_args()
    global PROCS
    if a.rep_penalty:
        from mlx_lm.sample_utils import make_logits_processors
        PROCS = make_logits_processors(repetition_penalty=a.rep_penalty)

    model, tok = load(a.model)
    draft = load(a.draft)[0] if a.draft else None
    allp = [json.loads(l) for l in open(a.prompts)]
    enc = {p["pid"]: encode(tok, p) for p in allp}
    ps = [p for p in allp if a.split == "all" or p["split"] == a.split]
    if a.pids:
        keep = {int(x) for x in a.pids.split(",")}
        ps = [p for p in ps if p["pid"] in keep]
    if a.limit:
        ps = ps[: a.limit]
    rels = a.relations.split(",")
    dev = os.environ.get("MR_DEVICE", "gpu")
    T = a.max_tokens
    with open(a.out, "a") as f:
        for p in ps:
            pid, ids = p["pid"], enc[p["pid"]]
            rng = random.Random(pid)
            for rel in rels:
                t0 = time.perf_counter()
                try:
                    if rel in ("src", "rep"):
                        tr, meta = run_plain(model, ids, T)
                    elif rel == "batch":
                        others = [q for q in allp if q["pid"] != pid]
                        mates = [enc[q["pid"]] for q in rng.sample(others, 3)]
                        tr, meta = run_batch(model, ids, T, mates, pid % 4, late=(pid % 2 == 1))
                    elif rel == "prefix":
                        if pid % 2 == 0:
                            other = rng.choice([q for q in allp if q["pid"] != pid])
                            warm = enc[other["pid"]]
                        else:
                            warm = ids[: max(2, len(ids) // 2)]
                        tr, meta = run_prefix(model, ids, T, warm)
                    elif rel == "chunk":
                        cs = [7, 16, 64][pid % 3]
                        tr, meta = run_plain(model, ids, T, prefill_step_size=cs)
                        meta = {"prefill_step_size": cs}
                    elif rel == "spec":
                        if draft is None:
                            continue
                        tr, meta = run_spec(model, draft, ids, T, [2, 3, 4][pid % 3])
                    elif rel == "cont":
                        tr, meta = run_cont(model, ids, T)
                    else:
                        raise ValueError(rel)
                    rec = {"pid": pid, "relation": rel, "device": dev, "prompt_len": len(ids),
                           **tr.as_dict(), "meta": meta, "error": None}
                except Exception as e:  # a crash is recorded, not hidden
                    rec = {"pid": pid, "relation": rel, "device": dev, "prompt_len": len(ids),
                           "tokens": [], "top_ids": [], "top_lp": [], "chosen_lp": [],
                           "meta": {}, "error": f"{type(e).__name__}: {e}"[:400]}
                rec["seconds"] = round(time.perf_counter() - t0, 4)
                rec["tag"] = a.tag
                f.write(json.dumps(rec) + "\n")
                f.flush()


if __name__ == "__main__":
    main()
