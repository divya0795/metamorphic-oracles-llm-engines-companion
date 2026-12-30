# Artifact README

**Paper:** Drift or Defect? Margin-Aware Metamorphic Oracles for Testing LLM Inference Engines
**Authors:** Divya Chukkapalli, Sanjay Mishra
**Venue:** International Journal of Software Engineering and Knowledge Engineering (submitted)
**Archive DOI:** [10.5281/zenodo.25739756](https://doi.org/10.5281/zenodo.25739756) (concept DOI; v1.0.0: 10.5281/zenodo.25739757); mirror <https://github.com/divya0795/metamorphic-oracles-llm-engines-companion>

The artifact supports two levels of reproduction:

1. **Analysis from the recorded runs** (any machine, standard-library Python, minutes). Every
   number and table row in the paper is recomputed from `results/runs.tar.xz`.
2. **The runs themselves** (Apple silicon with Metal, hours). Re-executes the clean campaign,
   the mutants and the historical-bug replays.

## 1. Hardware

| Component | Used for the paper | Minimum |
|---|---|---|
| Machine | Mac Studio, Apple M5 Max, 36 GB unified memory | Apple silicon with Metal, 16 GB (the MLX CPU backend runs need about 8 GB per model) |
| OS | macOS 27.3.1 | a macOS that runs MLX 0.33.0 |
| Disk | about 15 GB for models and records | same |

Level 1 needs nothing beyond Python 3.9 or later.

## 2. Software

- Python 3.12 with `pip install -r requirements.txt` (pins: MLX 0.33.0, MLX-LM 0.32.2,
  transformers 5.27.1, tokenizers 0.23.3).
- llama.cpp at commit `a1798caa`, built with CMake (`llama-server`, `llama-quantize`,
  `convert_hf_to_gguf.py`). The mutant driver builds a second tree, `llama.cpp-mut`.
- Models from Hugging Face: SmolLM2-135M/360M-Instruct and Qwen2.5-0.5B/1.5B-Instruct, at the
  revisions below. MLX models are converted with
  `mlx_lm.convert -q --q-bits 8|4 --q-group-size 64`; GGUF models with `convert_hf_to_gguf.py`
  (f16) and `llama-quantize` (`Q8_0`, `Q4_K_M`).

Pinned revisions: SmolLM2-135M-Instruct `12fd25f7`, SmolLM2-360M-Instruct `a10cc151`,
Qwen2.5-0.5B-Instruct `7ae55760`, Qwen2.5-1.5B-Instruct `989aa798`, databricks-dolly-15k
`bdd27f4d`.

Environment variables: `WORK` (default `~/idea4101-work`, holding `venv/`, `models/`,
`llama.cpp/`, `results/`) and `OUT` (records directory).

## 3. Expected runtime (Mac Studio, M5 Max)

| Step | Command | Wall clock |
|---|---|---|
| Analysis from records | see Section 4 | about 5 min on a laptop |
| Clean campaign (RQ1, calibration) | `harness/run_clean.sh mlx|llamacpp|mlxcpu <shard> <nshards>` | about 2 h, engines in parallel |
| Historical-bug replays (RQ3) | `harness/run_hist.sh mlx|llama` | about 40 min |
| Mutants (RQ2) | `harness/run_mutants.sh mlx|llama` | about 2 h 10 min |

## 4. Level 1: reproduce every number from the records

```bash
mkdir -p /tmp/r/summary && tar xJf results/runs.tar.xz -C /tmp/r
for c in clean mutants hist cost; do python3 harness/analyze.py $c /tmp/r; done
python3 harness/paper_numbers.py /tmp/r
cmp /tmp/r/summary/paper_numbers.json results/summary/paper_numbers.json && echo identical
python3 harness/kappa_kills.py /tmp/r      # summary/kappa_kills.csv (lambda sweep, Sec. 5.1-5.2) and
                                           # summary/kappa_kills_rows.csv (per mutant, model, lambda)
python3 harness/r1_analysis.py /tmp/r      # summary/r1_extra.json (top-k, global tau, head-only,
                                           # build-level, two-pair kills, sign tests, curves, Fig. 1)
cmp /tmp/r/summary/r1_extra.json results/summary/r1_extra.json && echo identical
python3 harness/r3_analysis.py /tmp/r      # summary/r3_extra.json (control-set kill rule, discriminating
                                           # pairs, calibration-fold rotation, bound bootstrap)
cmp /tmp/r/summary/r3_extra.json results/summary/r3_extra.json && echo identical
tar xJf results/null_runs.tar.xz -C /tmp/r   # clean-vs-clean llama.cpp replicate (2026-12-29)
python3 harness/null_replicate.py /tmp/r   # summary/null_replicate.json (two pristine a1798caa rebuilds,
                                           # scored like mutants against the clean campaign)
cmp /tmp/r/summary/null_replicate.json results/summary/null_replicate.json && echo identical
python3 harness/make_tables.py /tmp/r      # LaTeX rows of Tables 2-4 (the "R1" blocks are the paper's)
```

The null replicate (reviewer item M8) was run on 2026-12-29 by `harness/studio/wait_then_null.sh`,
which calls `harness/run_null_replicate.sh`: the mutant protocol on the pristine `llama-server` of
commit a1798caa, built in a separate tree from the clean campaign's binary (hashes in
`null/PROVENANCE.txt` inside the archive). Pairs flagged only on the replicate: exact match 2 (Qwen)
and 1 (SmolLM2); every log-probability oracle 0 on both.

The paper calls the calibration multiplier lambda; the code calls it `kappa` (default 1.5).

The detection-difference bootstrap (`det_diff_boot`) resamples the 80 evaluation prompts that were
run (`det_diff_boot_n_prompts`). Before the round-2 revision it drew from all 160 evaluation ids in
`data/prompts.jsonl`, half of them never run, which widened the intervals.

The oracle-timing column of `cost.csv` (`oracle_ms_per_pair`) is wall-clock time and varies by a
few hundredths of a millisecond between machines and runs; every other column and file is exact.

`fault_patterns.md` lists the 30 fault patterns and the 40 historical bugs that the mutants and replays
were drawn from (paper Sec. 4.3), with each pattern's status in this study.

Expected: `identical` three times, and table rows equal to those in the paper. The bootstrap uses a fixed
seed (4101), so the intervals are reproduced exactly.

## 5. Level 2: re-run the campaign

1. Create the venv and models (Section 2), build llama.cpp.
2. `harness/run_clean.sh` for `mlx`, `llamacpp` and `mlxcpu` (the MLX CPU backend runs, two
   models). Shards allow parallel processes.
3. `harness/run_hist.sh mlx` and `harness/run_hist.sh llama`. The scripts install the buggy and
   reference MLX-LM trees with `pip --target` and build the 2024 llama.cpp trees with
   `harness/legacy/build_legacy.sh` (CPU variants with `-DGGML_BLAS=OFF`, see the paper's
   Section 4.4).
4. `harness/run_mutants.sh mlx` and `harness/run_mutants.sh llama`. MLX mutants are applied as
   overlays on a private copy of the installed `mlx_lm` package; llama.cpp mutants are applied to
   `llama.cpp-mut`, rebuilt, and restored with `git checkout`.
5. Run Section 4 on `$OUT`.

Expected differences on a re-run: MLX-LM runs reproduce token for token on the same hardware and
software. `llama-server` with four slots is not deterministic across runs under concurrency (the
paper's L08-on-Qwen control shows two extra flags), so exact-match counts on llama.cpp can move by a
few pairs; the margin oracle's counts moved by none in our campaign.

## 6. Claims

`claims-to-experiments.md` maps each quantitative claim to the command and output field that
produces it.

## 7. Known limitations

- The runs need Apple silicon with Metal. On other hardware the relations run but the bounds must
  be recalibrated and the numbers will differ.
- Two clean evaluation pairs fail through a `llama-server` UTF-8 grouping artifact (17 of 10,800
  clean records are short); they are kept and counted as alarms for every oracle.
- One MLX calibration pair (SmolLM2-360M q4, prompt 150, `rep`) ran out of Metal memory and is
  excluded from calibration.
