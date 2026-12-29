"""Seeded faults for llama.cpp (commit a1798caa), applied to a separate source tree.

Each mutant is (name, fault class, file relative to the llama.cpp root, old, new, note,
occurrence). `old` must occur in the pristine file; the given occurrence (1-based) is
replaced. Fault classes are those of mlx_mutants.py; `backend` marks faults confined to one
backend's kernels. The tree is restored with `git checkout -- <file>` after each mutant.

Usage: llamacpp_mutants.py list | apply <name> <tree> | restore <name> <tree>
"""
import subprocess, sys

MUTANTS = [
    ("L01_kv_tailrm_offby1", "cache-offset", "src/llama-kv-cache.cpp",
     "    if (seq_id >= 0) {\n        auto & cells = v_cells[seq_to_stream[seq_id]];\n        auto & head  = v_heads[seq_to_stream[seq_id]];\n\n        const uint32_t new_head = cells.seq_rm(seq_id, p0, p1);",
     "    if (p1 == std::numeric_limits<llama_pos>::max() && p0 > 0) {\n        p0 += 1;\n    }\n\n    if (seq_id >= 0) {\n        auto & cells = v_cells[seq_to_stream[seq_id]];\n        auto & head  = v_heads[seq_to_stream[seq_id]];\n\n        const uint32_t new_head = cells.seq_rm(seq_id, p0, p1);",
     "removing a sequence tail [p0, end) keeps the cell at p0", 1),
    ("L02_causal_mask", "mask", "src/llama-kv-cache.cpp",
     "                    if (p0 > p1) {\n                        goto skip;",
     "                    if (p0 > p1 + 1) {\n                        goto skip;",
     "each query also sees the next position when it is in the cache", 1),
    ("L03_prefix_extra", "prefix-match", "tools/server/server-context.cpp",
     "                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);\n",
     "                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);\n                                if (n_past > 0 && (size_t) n_past + 1 < input_tokens.size()) { n_past += 1; }\n",
     "one token past the common prefix is treated as cached", 1),
    ("L04_spec_rollback", "spec-rollback", "tools/server/server-context.cpp",
     "            slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);\n\n            for (size_t i = 0; i < ids.size(); ++i) {",
     "            slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next() + 1, -1);\n\n            for (size_t i = 0; i < ids.size(); ++i) {",
     "target KV keeps one rejected draft token", 1),
    ("L05_batch_index", "batch", "tools/server/server-context.cpp",
     "            // no speculative decoding\n            i_batch = batch.size();",
     "            // no speculative decoding\n            i_batch = batch.size() > 0 ? batch.size() - 1 : 0;",
     "a slot reads the logits row of the previous batch entry when slots share a batch", 1),
    ("L06_cpu_rmsnorm_eps", "backend", "ggml/src/ggml-cpu/ops.cpp",
     "const float scale = 1.0f/sqrtf(mean + eps);",
     "const float scale = 1.0f/sqrtf(mean + eps + 1e-4f);",
     "CPU RMS-norm (f32) uses eps + 1e-4", 1),
    ("L07_metal_rmsnorm_eps", "backend", "ggml/src/ggml-metal/kernels/norm.metal",
     "const float scale = 1.0f/sqrt(mean + args.eps);",
     "const float scale = 1.0f/sqrt(mean + args.eps + 1e-4f);",
     "Metal RMS-norm uses eps + 1e-4", 1),
    ("L08_kq_scale_shared", "control", "src/models/llama.cpp",
     "1.0f/sqrtf(float(n_embd_head))",
     "1.05f/sqrtf(float(n_embd_head))",
     "attention scale wrong for the llama architecture on every path and backend", 1),
]


def get(name):
    return next(m for m in MUTANTS if m[0] == name)


def apply(name, tree):
    m = get(name)
    path = f"{tree}/{m[2]}"
    s = open(path).read()
    n = s.count(m[3])
    if n < m[6]:
        raise SystemExit(f"{name}: anchor occurs {n} times in {m[2]}")
    i = -1
    for _ in range(m[6]):
        i = s.index(m[3], i + 1)
    open(path, "w").write(s[:i] + m[4] + s[i + len(m[3]):])


def restore(name, tree):
    subprocess.run(["git", "-C", tree, "checkout", "--", get(name)[2]], check=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "list":
        for m in MUTANTS:
            print(m[0], m[1], m[2], "-", m[5])
    elif cmd == "check":
        for m in MUTANTS:
            apply(m[0], sys.argv[2]); restore(m[0], sys.argv[2]); print("ok", m[0])
    elif cmd == "apply":
        apply(sys.argv[2], sys.argv[3])
    elif cmd == "restore":
        restore(sys.argv[2], sys.argv[3])
