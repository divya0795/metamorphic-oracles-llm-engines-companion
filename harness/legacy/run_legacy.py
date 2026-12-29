"""Backend relation on a historical llama.cpp tree, through mr_greedy (see mr_greedy.cpp).

  src      Metal build, all layers offloaded
  rep      the same again (run-to-run control)
  backend  CPU-only build (GGML_METAL=OFF)
Both builds use the same flash-attention setting and thread count. Output: one JSON line
per (prompt, relation), in the format of run_llamacpp.py.

Usage: run_legacy.py --tree DIR --gguf F --hf-tokenizer DIR --prompts P --pids ...
                     --out OUT [--fa 0|1] [--threads N] [--max-tokens 64] [--tag T]
"""
import argparse, json, subprocess, time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--hf-tokenizer", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--pids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fa", default="0")
    ap.add_argument("--threads", default="4")
    ap.add_argument("--max-tokens", default="64")
    ap.add_argument("--relations", default="src,rep,backend")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.hf_tokenizer)
    keep = [int(x) for x in a.pids.split(",")]
    allp = {p["pid"]: p for p in map(json.loads, open(a.prompts))}
    ids = {}
    for pid in keep:
        p = allp[pid]
        msgs = [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"]}]
        x = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
        ids[pid] = list(x["input_ids"] if isinstance(x, dict) or hasattr(x, "input_ids") else x)
    feed = "".join(" ".join(map(str, ids[pid])) + "\n" for pid in keep)
    cfg = {"src": ("metal", "999"), "rep": ("metal", "999"), "backend": ("cpu", "0")}
    with open(a.out, "a") as f:
        for rel in a.relations.split(","):
            build, ngl = cfg[rel]
            t0 = time.perf_counter()
            out = subprocess.run([f"{a.tree}/build-{build}/mr_greedy", a.gguf, ngl, a.fa,
                                  a.max_tokens, a.threads], input=feed, capture_output=True,
                                 text=True).stdout
            lines = [l for l in out.splitlines() if l.startswith("{")]
            dt = (time.perf_counter() - t0) / max(len(keep), 1)
            for i, pid in enumerate(keep):
                if i < len(lines):
                    rec = {**json.loads(lines[i]), "error": None}
                else:
                    rec = {"tokens": [], "top_ids": [], "top_lp": [], "chosen_lp": [], "error": "no output"}
                rec.update({"pid": pid, "relation": rel, "device": build, "prompt_len": len(ids[pid]),
                            "meta": {"fa": a.fa, "threads": a.threads}, "seconds": round(dt, 4),
                            "tag": a.tag})
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
