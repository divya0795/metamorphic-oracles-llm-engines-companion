# Fault patterns and historical bugs

This file copies the fault-pattern table and the list of historical wrong-output bugs from
`research_pack/historical_bug_candidates.md`, which also holds each bug's full description and fix
diff. Paper Section 4.3 cites it. The 22 mutants (18 fault mutants and 4 controls) are defined in
`mutants/mlx_mutants.py` and `mutants/llamacpp_mutants.py`.

The status column was written after the study, in the round-2 revision. It says where a pattern lies
relative to the mutants and replays. It is not a record of design-time selection. "Effect class
seeded" means a mutant with the same observable fault class exists, but not necessarily the same code
edit.

## 30 fault patterns

| # | Fault class (code level) | Mutation operator it suggests | Fix | Status in this study |
|---|---|---|---|---|
| 1 | **Late-bound closure/generator in a loop**: all batch rows capture the last loop index, so cross-request cache contamination | Replace an eager per-item capture with a generator or lambda that closes over the loop variable | https://github.com/ml-explore/mlx-lm/pull/976 | Effect class seeded (batch: M04, L05); this code form not reproduced |
| 2 | **In-place `+=` on a shared array aliases a captured position**, so RoPE is applied at the post-update offset | Turn `x = x + n` into `x += n` on cache offset arrays | https://github.com/ml-explore/mlx-lm/pull/1848 | Effect class seeded (position: M10); this code form not reproduced |
| 3 | **Loop-carried mask reassignment**: a per-layer mask written into the shared `mask` variable, so the first layer's mask type sticks for all layers | Hoist the per-layer local into the outer variable; invert `is_global`/`is_sliding` | https://github.com/ml-explore/mlx-lm/pull/39 | not seeded: needs a model with mixed sliding and global layers; none of the three models has them |
| 4 | **Sliding-window bound off-by-one** (`<=` vs `<`), giving window+1 keys | Relational-operator replacement in the window mask | https://github.com/ml-explore/mlx-lm/pull/390 | not seeded: none of the three models uses a sliding window |
| 5 | **Ring-buffer trim off-by-one** (`_idx - max_size + 1`) together with `min(max_size-1, offset)` | ±1 on the trim size or mask offset in the rotating cache | https://github.com/ml-explore/mlx-examples/pull/1093 | Effect class seeded (cache-offset: M01, L01); the rotating cache (`max_kv_size`) is not exercised |
| 6 | **Persisting the allocated capacity instead of the valid length**: KV saved without `[..., :offset]`, so restored garbage keys | Drop the `[:offset]` slice when saving or extracting a cache | https://github.com/ml-explore/mlx-lm/commit/9b4dfa429150576fb1e90909136432d69489a6c3 | Nearest seeded: M07 (reused cache keeps one token too many); cache saving to disk is not exercised |
| 7 | **Additive use of a boolean mask** (`scores += mask`) instead of `where(mask, s, -inf)` | Swap masked-fill for addition | https://github.com/ml-explore/mlx-lm/pull/121 | Effect class seeded (mask: M02, L02) |
| 8 | **Padding mask silently dropped**: the whole cache list is passed where one cache object is expected, so `make_mask` is never called and the code falls back to a plain causal mask | Pass `cache` instead of `cache[0]` to the mask builder | https://github.com/ml-explore/mlx-lm/pull/1925 | Effect class seeded (mask on padded rows: M03) |
| 9 | **Per-row RoPE offset computed from a shared tensor shape** (`S - L`) instead of each row's cache offset under left padding | Replace a per-row offset with a shape-derived scalar | https://github.com/ml-explore/mlx-lm/pull/1990 | Effect class seeded (position: M10); per-row offsets under left padding not mutated in this form |
| 10 | **Sequence lengths not threaded into a recurrent (SSM) update**, so padding tokens enter the state; also only one of two mask constraints applied | Drop the `lengths` argument; use `left_padding` or `lengths` instead of combining both | https://github.com/ml-explore/mlx-lm/pull/1921 | not seeded: no recurrent or SSM model in the set |
| 11 | **Conditional pruning of per-request lists (`if any(...)`)** misaligns indices after a row leaves the batch | Guard list filtering with `any()` | https://github.com/ml-explore/mlx-lm/pull/1772 | Replayed as historical bug A5; effect class also seeded (batch: M04) |
| 12 | **dtype-less empty placeholder in a concatenate**, so the whole KV is promoted to fp32 depending on batch composition | Remove `dtype=` from placeholder allocations | https://github.com/ml-explore/mlx-lm/pull/1491 | Effect class seeded (path-confined numeric error: M13, M14); dtype promotion not mutated in this form |
| 13 | **Speculative rewind is a silent no-op on a non-trimmable (recurrent) cache**; the prefill also consumes the last token, so the first-step kernel shape differs from the plain path | Remove the trimmability check; change `y.size-1` to `y.size` in the prefill loop | https://github.com/ml-explore/mlx-lm/pull/1109 | Effect class seeded (spec-rollback: M05, L04) |
| 14 | **Logits-processor history omits the prompt** on the speculative path | Initialise `prev_tokens=None` instead of the prompt | https://github.com/ml-explore/mlx-lm/pull/2014 | Replayed as historical bug A1 (needs a logits processor, so the replay uses repetition penalty 1.3) |
| 15 | **Reduced-precision accumulator** for the QK dot product in a fused attention kernel | Change the accumulator type from f32 to the half-precision input type | https://github.com/ggml-org/llama.cpp/pull/10232 | Replayed as historical bug B1 |
| 16 | **Wrong per-layer RoPE parameters during K-shift**: the global base is used for sliding layers | Use the global `freq_base` for all layers in the shift graph | https://github.com/ggml-org/llama.cpp/pull/12373 | not seeded: context shift is not exercised and the models have no sliding layers |
| 17 | **Stale reused-graph parameters** (graph cache not reset between ubatches) | Remove a field reset in the graph-result `reset()` | https://github.com/ggml-org/llama.cpp/pull/14760 | not seeded: triggered by context shift, which is not exercised |
| 18 | **Open-ended range in a KV position shift** (`p1 = -1` instead of `head_c + n_match`) moves tokens outside the reused chunk | Replace a bounded range end with "to end" | https://github.com/ggml-org/llama.cpp/pull/12161 | not seeded: `--cache-reuse` is not enabled |
| 19 | **Cache truncation ordered before the "nothing new to evaluate" back-off** | Reorder a `seq_rm` relative to the n_past adjustment | https://github.com/ggml-org/llama.cpp/pull/5420 | Effect class seeded (prefix-match: L03); this code form not reproduced |
| 20 | **Multi-row SIMD kernel enabled by global parity, not per-thread slice parity** | Delete the per-thread `% 2` checks | https://github.com/ggml-org/llama.cpp/pull/10561 | Replayed as historical bug B5 (CPU thread split; no thread-count relation, see paper Section 8) |
| 21 | **Element-vs-block indexing for quantized tensors** (per-element split × block stride; `element_size` vs `type_size*blck_size`) | Replace `nelements/blck_size` with `nelements` | https://github.com/ggml-org/llama.cpp/pull/12310 · https://github.com/ggml-org/llama.cpp/pull/30541 | not seeded: quantized KV cache and defragmentation are not enabled |
| 22 | **Per-stream input written at the stream-0 base offset** | Drop the `s*stride` term in a multi-stream input fill | https://github.com/ggml-org/llama.cpp/pull/14742 | not seeded: K-shift input path (context shift) is not exercised |
| 23 | **Output count updated after it is consumed by the reorder logic** | Move a state update below its first use | https://github.com/ggml-org/llama.cpp/pull/13267 | Effect class seeded (wrong logits row: L05) |
| 24 | **Partial-simdgroup reduction drops partial sums**: threadgroup sized to row length leaves the last simdgroup short, so the mean and variance are wrong | Clamp `nth` to the row length without rounding to the SIMD width | https://github.com/ggml-org/llama.cpp/pull/26708 | Effect class seeded (Metal norm error: L07); this kernel form not reproduced |
| 25 | **Fusion operand chosen by op type instead of identity**: the MUL_MAT+ADD residual resolves to the fused output's own unwritten buffer | Replace an identity check with an op-type check in the fusion matcher | https://github.com/ggml-org/llama.cpp/pull/30100 | not seeded: kernel-fusion matcher; no mutant edits the fusion pass |
| 26 | **Missing bound on one tile dimension** (query rows) in a block pre-pass, giving an out-of-bounds mask read | Remove one conjunct of a bounds check | https://github.com/ggml-org/llama.cpp/pull/29220 | not seeded: out-of-bounds read whose output depends on stale memory |
| 27 | **Chunk alignment after "chunks = threads"** creates overlapping work ranges at high thread counts | Remove the min-chunk-size or max-chunk-count clamp | https://github.com/ggml-org/llama.cpp/pull/16956 | not seeded: CPU work split at high thread counts; no thread-count relation |
| 28 | **Batched-kernel output stride not scaled by the row count M** (`qmv`/`qvm`, B>1, M>1) | Drop the `*M` from an output batch stride | https://github.com/ml-explore/mlx/pull/1758 | not seeded: MLX core Metal kernel; the MLX-LM mutants edit only the Python package |
| 29 | **Dispatch grid not covering the batch dimension** (RoPE single-token path `(dim0, N)` instead of `(dim0, B*N)`) | Remove a batch factor from the launch grid | https://github.com/ml-explore/mlx/pull/3498 | not seeded: MLX core Metal kernel; the MLX-LM mutants edit only the Python package |
| 30 | **Window mask not applied on the single-token decode path** (early `return None` when `N == 1`) | Add an `N == 1` early return before the window check | https://github.com/ml-explore/mlx-lm/pull/843 | not seeded: none of the three models uses a sliding window |

## 40 historical wrong-output bugs

A1–A19 are in MLX-LM, M1–M4 in MLX's Metal kernels, and B1–B17 in llama.cpp. The four replayed bugs
are A1, A5, B1 and B5 (paper Section 4.4, Table 4).

| Id | Bug |
|---|---|
| A1 | Speculative decoding ignored the prompt in the logits-processor history (d) |
| A2 | KV-cache cross-contamination in BatchGenerator/server (late-bound generator) (a)+(b) |
| A3 | Gemma-3 sliding-window mask leaked across layers, with global and local inverted (c)/(e) |
| A4 | `mlx_lm.cache_prompt` saved the whole pre-allocated KV buffer, zeros included (b) |
| A5 | Per-request samplers/logits-processors misaligned after a batch row finishes (a) |
| A6 | Speculative decoding: non-rewindable caches and a different prefill tail (d) |
| A7 | Batch-mode Qwen3.5: conv state grabbed incorrectly, and the GDN kernel left uninitialised output (a) |
| A8 | GraniteMoeHybrid: padding entered the SSM state in left-padded batches (a) |
| A9 | MiniCPM3 / Phixtral never applied the batch left-padding mask (a) |
| A10 | AFM7 RoPE offset derived from shared batch shape (a) |
| A11 | Window-mask off-by-one: window+1 keys visible during prefill (c)/(e) |
| A12 | RotatingKVCache (max_kv_size) kept max_size−1 vs max_size depending on path (c)/(e) |
| A13 | BatchRotatingKVCache extract/merge used `offset` instead of `_idx`, plus a lengths off-by-one (a)+(b) |
| A14 | BatchKVCache/BatchRotatingKVCache `extend()` promoted K/V to float32 (a) |
| A15 | Quantized-KV SDPA added a boolean mask to the scores (b)/(c) |
| A16 | Server prompt cache corrupted when a stream is interrupted (b) |
| A17 | Gemma-3 global/sliding masks built from swapped cache indices (b)/(e) |
| A18 | Sliding-window mask dropped at decode (N == 1) for plain KVCache layers (e) |
| A19 | In-place `+=` on the mx.array offset broke captured RoPE offsets (a) |
| M1 | Batched `qmv`/`qvm` output stride not scaled by M (B>1, M>1) |
| M2 | `quantized_matmul` with stride-0 GQA batch dimension and small M (qvm_split_k batch stride) |
| M3 | `fast.rope` with seq_len == 1 and batch ≥ 2: rows > 0 garbage |
| M4 | `qvm_split_k` row-count mismatch for ND batched inputs with large K |
| B1 | Metal FA vec kernel accumulated QK in F16 (f) |
| B2 | Graph-reuse did not reset graph params: gibberish after context shift (e) |
| B3 | Gemma-3 K-shift applied the global RoPE base to sliding layers (e)/(b) |
| B4 | `--cache-reuse` shifted the wrong KV range (b) |
| B5 | I8MM ARM kernels: odd per-thread row split, and wrong Q4_1 scale pairing (f)/(c) |
| B6 | Quantized-KV CPY op parallelised per element, not per block: garbage after defrag (b)/(a) |
| B7 | Server prompt caching for repeated prompts trimmed the KV cache before the "nothing new" check (b) |
| B8 | Metal FA: −inf in mask loaded via `simdgroup_load` produced NaN (partial offload) (f) |
| B9 | Server RAM prompt cache restored KV computed under a different LoRA (b) |
| B10 | K-shift input written at stream-0 offset for every stream (a)+(e) |
| B11 | REPACK mat-mul chunks overlapped at high thread counts (f) |
| B12 | REPACK skipped chunks for small matrix shapes (f) |
| B13 | `n_outputs` set after the output-reorder step (a)/(c) |
| B14 | Speculative decoding plus prompt cache plus context shift corrupted output (d)+(e) |
| B15 | Metal FA block pre-pass read the mask out of bounds when the batch is not a multiple of 8 (c) |
| B16 | Server system-prompt caching made output non-deterministic (b) |
| B17 | Quantized-KV on-device state copy used the element size of a block type (b) |
