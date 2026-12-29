"""Source and follow-up runs on llama.cpp's llama-server (black box over HTTP).

Same record format as run_mlx.py: one JSON line per (prompt, relation), each run greedy
with exactly --max-tokens tokens (ignore_eos), top-K log-probabilities per position.
Prompts are sent as token arrays produced by the Hugging Face tokenizer + chat template,
so both engines see identical input ids.

Servers (one process each, started by this script):
  base    -np 4 (continuous batching on), default -b 2048 -ub 512, Metal (all layers)
  ub8/ub16/ub64   as base but physical micro-batch 8/16/64       -> relation chunk
  spec    as base plus a draft model (-md)                          -> relation spec
  cpu     as base with -ngl 0 --device none                         -> relation backend

Relations:
  src/rep  base, slot 0, cache_prompt=false
  batch    base, target in slot pid%4 with 3 concurrent unrelated requests (budgets 16/40/72);
           pid odd: the target is sent after the 16-token request has finished
  prefix   base, slot erased, warmed with another request (cache_prompt=true, 8 tokens),
           then the target with cache_prompt=true (server reuses the common prefix)
  chunk    ub{8,16,64} by pid%3, cache_prompt=false
  spec     spec server, speculative.n_max in {2,3,4} by pid%3
  cont     base: slot erased, T/2 tokens, then a request for prompt+generated tokens with
           cache_prompt=true and T/2 more tokens (server keeps the slot's cache)
  backend  cpu server, cache_prompt=false

Usage: run_llamacpp.py --gguf F.gguf [--draft D.gguf] --hf-tokenizer DIR --prompts P
                       --relations ... --out out.jsonl [--split ...] [--server-bin PATH]
"""
import argparse, json, os, random, subprocess, sys, threading, time, urllib.request

TOPK = 5
BASE_PORT = int(os.environ.get("MR_PORT", "18080"))


def post(port, path, body, timeout=600):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


class Server:
    def __init__(self, binary, gguf, port, extra, log):
        self.port = port
        cmd = [binary, "-m", gguf, "--port", str(port), "--host", "127.0.0.1", "-c", "16384",
               "-np", "4", "--no-webui", "-s", "4101"] + extra
        self.p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        for _ in range(600):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception:
                pass
            if self.p.poll() is not None:
                raise RuntimeError(f"server exited: {' '.join(cmd)}")
            time.sleep(0.5)
        raise RuntimeError("server did not become healthy")

    def stop(self):
        self.p.terminate()
        try:
            self.p.wait(20)
        except subprocess.TimeoutExpired:
            self.p.kill()


def complete(port, ids, n, slot, cache_prompt, extra=None):
    body = {"prompt": ids, "n_predict": n, "temperature": 0.0, "ignore_eos": True,
            "n_probs": TOPK, "post_sampling_probs": False, "cache_prompt": cache_prompt,
            "id_slot": slot, "return_tokens": True, "seed": 4101, "samplers": ["top_k"],
            "top_k": 1}
    if extra:
        body.update(extra)
    return post(port, "/completion", body)


def erase(port, slot):
    try:
        post(port, f"/slots/{slot}?action=erase", {})
    except Exception:
        pass


def trace_of(resps):
    out = {"tokens": [], "top_ids": [], "top_lp": [], "chosen_lp": []}
    for r in resps:
        probs = r.get("completion_probabilities") or r.get("probs") or []
        for p in probs:
            top = p["top_logprobs"][:TOPK]
            out["tokens"].append(int(p["id"]))
            out["top_ids"].append([int(t["id"]) for t in top])
            out["top_lp"].append([round(float(t["logprob"]), 6) for t in top])
            out["chosen_lp"].append(round(float(p["logprob"]), 6))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--draft")
    ap.add_argument("--hf-tokenizer", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--relations", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="all")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pids", default="")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--server-bin", default=os.path.expanduser("~/idea4101-work/llama.cpp/build/bin/llama-server"))
    ap.add_argument("--log", default="/dev/null")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.hf_tokenizer)
    allp = [json.loads(l) for l in open(a.prompts)]

    def enc(p):
        msgs = [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"]}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
        if hasattr(ids, "input_ids") or isinstance(ids, dict):
            ids = ids["input_ids"]
        return list(ids)

    E = {p["pid"]: enc(p) for p in allp}
    ps = [p for p in allp if a.split == "all" or p["split"] == a.split]
    if a.pids:
        keep = {int(x) for x in a.pids.split(",")}
        ps = [p for p in ps if p["pid"] in keep]
    if a.limit:
        ps = ps[: a.limit]
    rels = a.relations.split(",")
    T = a.max_tokens

    log = open(a.log, "ab")
    need = {"base"} if set(rels) & {"src", "rep", "batch", "prefix", "cont"} else set()
    if "chunk" in rels:
        need |= {"ub8", "ub16", "ub64"}
    if "spec" in rels and a.draft:
        need.add("spec")
    if "backend" in rels:
        need.add("cpu")
    flags = {"base": ["-ngl", "999"], "ub8": ["-ngl", "999", "-ub", "8"],
             "ub16": ["-ngl", "999", "-ub", "16"], "ub64": ["-ngl", "999", "-ub", "64"],
             "spec": ["-ngl", "999", "-md", a.draft or "", "-ngld", "999", "--spec-type", "draft-simple"],
             "cpu": ["-ngl", "0", "--device", "none"]}
    servers = {}
    try:
        for i, name in enumerate(sorted(need)):
            servers[name] = Server(a.server_bin, a.gguf, BASE_PORT + i, flags[name], log)
        port = {k: s.port for k, s in servers.items()}
        with open(a.out, "a") as f:
            for p in ps:
                pid, ids = p["pid"], E[p["pid"]]
                rng = random.Random(pid)
                for rel in rels:
                    t0 = time.perf_counter()
                    meta = {}
                    try:
                        if rel in ("src", "rep"):
                            rs = [complete(port["base"], ids, T, 0, False)]
                        elif rel == "batch":
                            others = [q for q in allp if q["pid"] != pid]
                            mates = [E[q["pid"]] for q in rng.sample(others, 3)]
                            slot = pid % 4
                            slots = [s for s in range(4) if s != slot]
                            res = {}

                            def go(key, toks, n, s):
                                res[key] = complete(port["base"], toks, n, s, False)
                            tgt = threading.Thread(target=go, args=("t", ids, T, slot))
                            th = [threading.Thread(target=go, args=(j, m, b, s))
                                  for j, (m, b, s) in enumerate(zip(mates, [16, 40, T + 8], slots))]
                            late = pid % 2 == 1
                            if not late:
                                tgt.start()
                            for t in th:
                                t.start()
                            if late:  # join the running batch once the 16-token mate is done
                                th[0].join()
                                tgt.start()
                            for t in th + [tgt]:
                                t.join()
                            rs = [res["t"]]
                            meta = {"slot": slot, "join": "late" if late else "start",
                                    "mate_lens": [len(m) for m in mates]}
                        elif rel == "prefix":
                            s = pid % 4
                            erase(port["base"], s)
                            if pid % 2 == 0:
                                other = rng.choice([q for q in allp if q["pid"] != pid])
                                warm = E[other["pid"]]
                            else:
                                warm = ids[: max(2, len(ids) // 2)]
                            complete(port["base"], warm, 8, s, True)
                            r = complete(port["base"], ids, T, s, True)
                            rs = [r]
                            meta = {"reused_tokens": r.get("timings", {}).get("cache_n"),
                                    "warm_len": len(warm)}
                        elif rel == "chunk":
                            ub = [8, 16, 64][pid % 3]
                            rs = [complete(port[f"ub{ub}"], ids, T, 0, False)]
                            meta = {"ubatch": ub}
                        elif rel == "spec":
                            if "spec" not in port:
                                continue
                            nd = [2, 3, 4][pid % 3]
                            r = complete(port["spec"], ids, T, 0, False,
                                         {"speculative.n_max": nd, "speculative.n_min": 0})
                            rs = [r]
                            tm = r.get("timings", {})
                            meta = {"n_max": nd, "draft_n": tm.get("draft_n"),
                                    "draft_n_accepted": tm.get("draft_n_accepted")}
                        elif rel == "cont":
                            s = pid % 4
                            erase(port["base"], s)
                            n = T // 2
                            r1 = complete(port["base"], ids, n, s, True)
                            g = [int(x["id"]) for x in (r1.get("completion_probabilities") or [])]
                            r2 = complete(port["base"], ids + g, T - n, s, True)
                            rs = [r1, r2]
                            meta = {"split_at": n, "reused_tokens": r2.get("timings", {}).get("cache_n")}
                        elif rel == "backend":
                            rs = [complete(port["cpu"], ids, T, 0, False)]
                        else:
                            raise ValueError(rel)
                        rec = {"pid": pid, "relation": rel, "prompt_len": len(ids), **trace_of(rs),
                               "meta": meta, "error": None}
                    except Exception as e:
                        rec = {"pid": pid, "relation": rel, "prompt_len": len(ids), "tokens": [],
                               "top_ids": [], "top_lp": [], "chosen_lp": [], "meta": meta,
                               "error": f"{type(e).__name__}: {e}"[:400]}
                    rec["device"] = "cpu" if rel == "backend" else "metal"
                    rec["seconds"] = round(time.perf_counter() - t0, 4)
                    rec["tag"] = a.tag
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
    finally:
        for s in servers.values():
            s.stop()


if __name__ == "__main__":
    main()
