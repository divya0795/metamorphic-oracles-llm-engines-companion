"""Seeded faults for MLX-LM 0.32.2 (Python), applied to a private copy of the package.

Each mutant is (name, fault class, file relative to mlx_lm/, old text, new text, note).
`old` must occur exactly once in the pristine file. Fault classes follow the fix patterns
mined from the engines' histories (research_pack/historical_bug_candidates.md):
  cache-offset   off-by-one in a KV-cache offset/trim
  mask           wrong attention mask for cached or padded positions
  batch          per-row state wrong when sequences join or leave a batch
  spec-rollback  cache not rolled back correctly after rejected draft tokens
  prefix-match   off-by-one when reusing a cached prefix
  prefill        token lost or repeated at a prefill chunk boundary
  position       RoPE position inconsistent between prefill and decode
  numeric        small numerical error confined to one optimized path
  control        expected to be undetectable by every relation (equivalent or shared path)

Usage: mlx_mutants.py list | apply <name> <dest_dir>
"""
import os, shutil, sys

MUTANTS = [
    ("M01_trim_offby1", "cache-offset", "models/cache.py",
     "        self.offset -= n\n        return n\n\n    def to_quantized",
     "        self.offset -= max(n - 1, 0)\n        return n\n\n    def to_quantized",
     "KVCache.trim removes one token fewer than asked"),
    ("M02_causal_offset", "mask", "models/cache.py",
     '    else:\n        return "causal"\n',
     '    else:\n        return "causal" if offset == 0 else None\n',
     "multi-token input on a non-empty cache gets no causal mask"),
    ("M03_leftpad_mask", "mask", "models/base.py",
     "mask = mask & (mx.expand_dims(left_padding, (1, 2, 3)) <= rinds)",
     "mask = mask & (mx.expand_dims(left_padding, (1, 2, 3)) < rinds)",
     "left-padded rows cannot attend to their first real token"),
    ("M04_batch_filter_shift", "batch", "models/cache.py",
     "            self._idx -= min_left_pad\n            self.left_padding -= min_left_pad",
     "            self.left_padding -= min_left_pad",
     "BatchKVCache.filter drops shared padding but keeps the old write index"),
    ("M05_spec_rewind", "spec-rollback", "generate.py",
     "        trim_prompt_cache(model_cache, num_draft - num_accept)",
     "        trim_prompt_cache(model_cache, max(num_draft - num_accept - 1, 0))",
     "target cache keeps one rejected draft token"),
    ("M06_spec_draft_rewind", "control", "generate.py",
     "        trim_prompt_cache(draft_cache, max(num_draft - num_accept - 1, 0))",
     "        trim_prompt_cache(draft_cache, max(num_draft - num_accept - 2, 0))",
     "draft cache keeps a stale token: lowers acceptance only, output unchanged (equivalent)"),
    ("M07_prefix_trim", "prefix-match", "models/cache.py",
     "                num_to_trim = len(result.longer) - prefix\n",
     "                num_to_trim = max(len(result.longer) - prefix - 1, 0)\n",
     "reused cache keeps one token beyond the common prefix"),
    ("M08_prefix_restlen", "prefix-match", "models/cache.py",
     "                prefix = min(len(tokens) - 1, result.common_prefix)\n",
     "                prefix = min(len(tokens) - 1, result.common_prefix + 1)\n",
     "one token past the common prefix is treated as cached"),
    ("M09_prefill_drop", "prefill", "generate.py",
     "            prompt = prompt[n_to_process:]\n            input_embeddings = (",
     "            prompt = prompt[n_to_process + (1 if n_to_process == prefill_step_size and len(prompt) > n_to_process + 2 else 0):]\n            input_embeddings = (",
     "a token is skipped after every full prefill chunk"),
    ("M10_rope_decode", "position", "models/llama.py",
     "            queries = self.rope(queries, offset=cache.offset)\n            keys = self.rope(keys, offset=cache.offset)",
     "            _o = cache.offset + (1 if queries.shape[2] == 1 else 0)\n            queries = self.rope(queries, offset=_o)\n            keys = self.rope(keys, offset=_o)",
     "single-token steps use position offset+1, multi-token steps offset"),
    ("M11_rope_shift_global", "control", "models/llama.py",
     "            queries = self.rope(queries, offset=cache.offset)\n            keys = self.rope(keys, offset=cache.offset)",
     "            queries = self.rope(queries, offset=cache.offset + 3)\n            keys = self.rope(keys, offset=cache.offset + 3)",
     "every position shifted by 3: RoPE is relative, so equivalent up to rounding"),
    ("M12_sdpa_scale", "control", "models/base.py",
     "        return mx.fast.scaled_dot_product_attention(\n            queries,\n            keys,\n            values,\n            scale=scale,",
     "        return mx.fast.scaled_dot_product_attention(\n            queries,\n            keys,\n            values,\n            scale=scale * 1.05,",
     "attention scale wrong on every path (shared by source and follow-up)"),
    ("M13_chunk_key_round", "numeric", "models/cache.py",
     "        self.offset += keys.shape[2]\n        self.keys[..., prev : self.offset, :] = keys",
     "        if prev > 0 and keys.shape[2] > 1:\n            keys = mx.round(keys * 8) / 8\n        self.offset += keys.shape[2]\n        self.keys[..., prev : self.offset, :] = keys",
     "keys of multi-token appends to a non-empty cache rounded to a 1/8 grid"),
    ("M14_batch_logit_scale", "numeric", "generate.py",
     "        # Normalize the logits\n        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)\n\n        # One batched call",
     "        # Normalize the logits\n        if logits.shape[0] > 1:\n            logits = logits * 1.03\n        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)\n\n        # One batched call",
     "batched decode steps scale logits by 1.03 (a temperature slip)"),
]


def apply(name, dest):
    import mlx_lm
    src = os.path.dirname(mlx_lm.__file__)
    m = next(x for x in MUTANTS if x[0] == name)
    out = os.path.join(dest, "mlx_lm")
    if os.path.exists(out):
        shutil.rmtree(out)
    shutil.copytree(src, out, ignore=shutil.ignore_patterns("__pycache__"))
    path = os.path.join(out, m[2])
    s = open(path).read()
    if s.count(m[3]) != 1:
        raise SystemExit(f"{name}: anchor occurs {s.count(m[3])} times in {m[2]}")
    open(path, "w").write(s.replace(m[3], m[4]))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "list":
        for m in MUTANTS:
            print(m[0], m[1], m[2], "-", m[5])
    elif sys.argv[1] == "check":
        import tempfile
        for m in MUTANTS:
            with tempfile.TemporaryDirectory() as d:
                apply(m[0], d)
                print("ok", m[0])
    else:
        print(apply(sys.argv[2], sys.argv[3]))
