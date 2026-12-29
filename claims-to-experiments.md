# Claim -> experiment mapping

Every quantitative claim in the paper, the command that produces it, and the field of
`results/summary/paper_numbers.json` (written by `harness/paper_numbers.py`) or the summary CSV it
comes from. All values are reproduced exactly from `results/runs.tar.xz` (AE_README Section 4);
"Status" is the state after that check on 2026-12-27.

| ID | Claim (paper wording, shortened) | Paper location | Source field | Value | Status |
|---|---|---|---|---|---|
| C1 | 6,240 clean evaluation pairs (about 520 per configuration); 47,160 recorded runs | Sec. 4.1, 1 | `fa_overall.*.n`; `records` | 6240; 10800+25920+10440 | reproduced |
| C2 | Exact match flags 24.3% [22.7, 26.0] of clean pairs | Abstract, Sec. 1, 5.1, Table 2 | `fa_overall.exact` | 1519/6240 | reproduced |
| C3 | Fixed 0.01-nat tolerance flags 65.0% [63.4, 66.6] | Sec. 5.1, Table 2 | `fa_overall.fixedtol` | 4059/6240 | reproduced |
| C4 | Calibrated text similarity flags 1.9% [1.4, 2.5] | Sec. 5.1, Table 2 | `fa_overall.textsim` | 119/6240 | reproduced |
| C5 | Margin oracle flags 0.50% [0.30, 0.70]; 0.6% MLX-LM, 0.4% llama.cpp | Abstract, Sec. 5.1 | `fa_overall.margin`, `fa_by_engine.*.margin` | 31; 19/3040; 12/3200 | reproduced |
| C6 | Exact 36.5% MLX-LM, 12.8% llama.cpp | Sec. 5.1 | `fa_by_engine.*.exact` | 1111/3040; 408/3200 | reproduced |
| C7 | Per-relation false alarms, all seven oracles | Table 2 | `fa_by_relation` (paper_numbers + r1_extra) | see table | reproduced |
| C8 | Flip rates: MLX-LM 48-54% (batch/prefix/chunk/spec), llama.cpp 2.5-6.3%, backend 65/67%, cont 0 / 2.9% | Sec. 5.1 | `clean_flip_rate` | as stated | reproduced |
| C9 | Bounds: llama.cpp 0.017-0.57 (GPU), 1.09-1.96 (backend); MLX-LM 0.75-3.75, up to 6.0 | Sec. 5.1 | `eps_by_relation` | as stated | reproduced |
| C10 | All 1,517 clean flips listed both tokens in both runs (flip rule cannot fire alone) | Sec. 5.1 | r1_extra `clean_flips` | 1517 / 1517 | reproduced |
| C11 | Margin alarms = 29 envelope + 2 failures; no confident flip | Sec. 5.1 | `fa_overall.env_only`, `fa_overall.flip_only`, `clean_eval_failed` | 31, 2, 2 | reproduced |
| C12 | lambda sweep 1.0/1.25/1.5/2.0/3.0 -> 105/53/31/8/4 | Sec. 5.1, Fig. 1 | `kappa_sweep_fa`; `kappa_kills.csv` | as stated | reproduced |
| C13 | Matched text-similarity threshold 0.234; 30 alarms | Sec. 4.2, Table 2 | `textsim_matched_threshold`, `fa_overall.textsim_matched` | 0.234375; 30 | reproduced |
| C14 | Real kills of 36: margin 35, exact 34, text sim. 33, matched 32, global tau 31, top-k 29, fixed tol. 20 | Abstract, Sec. 5.2 | `mutant_summary.*/real` (paper_numbers + r1_extra) | 21+14, 20+14, 19+14, 18+14, 18+13, 17+12, 6+14 | reproduced |
| C15 | Equivalent/unexecuted controls: margin, top-k, tau kill none; exact 2, matched text sim. 1 | Sec. 5.2 | r1_extra `equiv_or_unexecuted_kills` | 0,0,0,2,1 | reproduced |
| C16 | Per-mutant kills and detections (E, Tm, K, tau, M) | Table 3 | r1_extra `mutant_rows`; `make_tables.py` R1 block | see table | reproduced |
| C17 | Detections: margin 1,135 / 1,615; paired differences vs Tm, tau, top-k, exact with CIs | Sec. 5.2 | r1_extra `mutant_summary`, `det_diff_boot` | as stated | reproduced |
| C18 | Ablation: env-only 21/14, flip-only 16/12 kills; head-only 18 alarms, 33 kills (loses M14 on both models) | Sec. 5.1, 5.2, 6 | `mutant_summary.*.env_only`, `.flip_only`; r1_extra `fa_overall.head`, `mutant_summary.*.head` | as stated | reproduced |
| C19 | New mutant flips: 1,911, of them 1,362 listed both tokens; median gap 0.67 eps, p90 73 eps | Sec. 5.2 | `mutant_new_flip_gap_over_eps_quantiles`; r1_extra `mutant_new_flips` | 0.667, 72.7; 1911, 1362 | reproduced |
| C20 | Replay ranges per tree, all oracles | Table 4, Sec. 5.3 | `hist_rows` / `hist.csv`; r1_extra `hist_rows` | see table | reproduced |
| C21 | A5 late joins: margin 31-32 of 40, tau 27-31, top-k 11-13; even-p flags identical on the fix commit | Sec. 5.3 | r1_extra `hist_rows[*].*_odd`, `a5_even` | as stated | reproduced |
| C22 | B5 bug vs fix on CPU: 6-10 of 80 prompts differ, max change 0.45-0.75 nats; clean bound 1.09-1.21 | Sec. 5.3 | `b5_bug_vs_fix`; r1_extra `hist_clean_eps` | as stated | reproduced |
| C23 | Mean seconds per run, per relation and engine; oracle 0.7 ms per pair | Sec. 5.4 | `cost_mean_seconds`; `results/summary/cost.csv` | as stated | reproduced |
| C24 | bfloat16 resolution: all 263,483 MLX values in (-16, -8) are multiples of 1/16; 4 of 301,414 llama.cpp values | Sec. 5.1 | r1_extra `mlx_bf16_check`, `llamacpp_bf16_check` | as stated | reproduced |
| C25 | Run records sum to 10.6 h of run time | Sec. 5.4 | r1_extra `summed_run_seconds` | 38004 s | reproduced |
| C26 | Global tolerance tau = 2.125 nats at the margin oracle's 31 alarms | Sec. 4.2 | r1_extra `gtol_tau` | 2.125 | reproduced |
| C27 | Top-k rule: 2 clean alarms (the harness failures) | Sec. 5.1, Table 2 | r1_extra `fa_overall.topk` | 2 | reproduced |
| C28 | Red clean builds: exact, text sim., FT 12; Tm 8; top-k 1; tau 6; margin 10 of 12 | Table 2, Sec. 5.1, 6 | r1_extra `build_red_clean`, `build_red_clean_analyze` | as stated | reproduced |
| C29 | Sign tests: margin vs Tm 3-0 (p 0.25), vs tau 4-0 (0.125), vs top-k 6-0 (0.031), vs exact 1-0 | Sec. 5.2, 7 | r1_extra `sign_tests` | as stated | reproduced |
| C30 | Two-pair kills: margin 33, exact 33, Tm 29, tau 28, top-k 26 | Sec. 5.2 | r1_extra `mutant_summary.*_k2` | as stated | reproduced |
| C31 | Operating curves (Fig. 1) | Fig. 1, Sec. 5.2 | r1_extra `operating_curves` | see figure | reproduced |
| C32 | Replicate builds (M10, M11 on Qwen; L08 on Qwen): margin 0 differences; exact 2 on L08 | Sec. 5.2, 6 | r1_extra `replicate_builds` | as stated | reproduced |
| C33 | Margin kills M11 on SmolLM2 at lambda <= 1.25 | Sec. 5.2 | `kappa_kills_rows.csv` (M11 SmolLM2: 3 pairs at 1.0, 1 at 1.25, 0 at 1.5) | as stated | reproduced |
| C34 | Replays recalibrated on clean configurations change no verdict | Sec. 5.3 | r1_extra `hist_clean_eps` | as stated | reproduced |
| C35 | Head-only bounds: SmolLM2 down to a third; Qwen2.5-0.5B 8-bit backend 6.0, prefix 3.4 unchanged | Sec. 5.1 | r1_extra `eps_head_vs_full` | as stated | reproduced |
| C36 | Control-set kill rule: margin 32, top-k 29, tau 28, Tm 20, exact 11; margin vs top-k 5-2 (p = 0.45) | Sec. 5.2, 7 | r3_extra `control_rule` | as stated | reproduced |
| C37 | 29 real pairs killed by all five main oracles, 1 unexecuted, 6 discriminating | Sec. 5.2 | r3_extra `discriminating` | as stated | reproduced |
| C38 | Calibration folds B and C: 17 and 27 clean alarms; kills on common prompts change by at most 2 | Sec. 5.1 | r3_extra `folds` | as stated | reproduced |
| C39 | Bound bootstrap: median 2.5th percentile = 0.67 of the bound; 10 of 60 nonzero bounds exceed the next calibration value by over half | Sec. 7 (second part); companion | r3_extra `eps_bootstrap` | as stated | reproduced |
| C40 | MLX CPU backend 199-340x its GPU source run per configuration | Sec. 5.4 | `cost.csv` `ratio_to_src` | as stated | reproduced |
| C41 | Clean-vs-clean llama.cpp replicate: two pristine rebuilds, margin oracle 0 pairs flagged only on the replicate, exact match 2 and 1 | Sec. 6, Sec. 8 (with L08 on Qwen: three builds, exact 5 pairs) | `null_replicate.json` `diff_*` | margin 0/0, exact 2/1 | reproduced |
