# Companion archive: Drift or Defect? Margin-Aware Metamorphic Oracles for Testing LLM Inference Engines

**Deposit.** Permanently archived on Zenodo under the concept DOI [10.5281/zenodo.25739756](https://doi.org/10.5281/zenodo.25739756) (always resolves to the latest version; v1.0.0: [10.5281/zenodo.25739757](https://doi.org/10.5281/zenodo.25739757)). Source mirror: <https://github.com/divya0795/metamorphic-oracles-llm-engines-companion>.

This archive holds everything behind the paper's numbers: the test harness, the seeded faults,
the prompt set, the per-run records and the scripts that turn the records into every table and
figure in the text.

| Path | Contents |
|---|---|
| `harness/oracle.py` | The margin-aware oracle, the three baselines, calibration (standard library only) |
| `harness/run_mlx.py`, `harness/run_llamacpp.py` | Drivers: one source run and the follow-ups of seven relations per prompt |
| `harness/run_mlx_hist.py`, `harness/legacy/` | Drivers and build scripts for the historical-bug trees (A1, A5, B1, B5) |
| `harness/run_clean.sh`, `run_hist.sh`, `run_mutants.sh` | Campaign drivers (resumable through `.ok` markers) |
| `harness/studio/` | The wrappers used to queue the campaign on the Mac Studio |
| `harness/analyze.py` | `clean`, `mutants`, `hist`, `cost`: calibration, false alarms, kills, replays, timing |
| `harness/paper_numbers.py`, `harness/make_tables.py` | Every number quoted in the paper, and the LaTeX table rows |
| `mutants/mlx_mutants.py`, `mutants/llamacpp_mutants.py` | The 22 seeded faults (14 MLX-LM, 8 llama.cpp) as exact text edits |
| `data/prompts.jsonl` | 240 Dolly-15k prompts (8 categories x 30, seed 4101) with their calibration/evaluation split |
| `results/runs.tar.xz` | All 47,160 run records (clean 10,800; mutants 25,920; replays 10,440), JSONL |
| `results/null_runs.tar.xz` | Clean-vs-clean llama.cpp replicate (added in v1.0.2): two rebuilds of the unmodified tree, 1,120 pairs, with build provenance |
| `harness/run_null_replicate.sh`, `harness/null_replicate.py` | Run and score the replicate (`results/summary/null_replicate.json`) |
| `results/summary/` | The derived tables (`clean_false_alarms.csv`, `mutant_kills.csv`, `hist.csv`, `cost.csv`, ...) and `paper_numbers.json` |
| `AE_README.md` | How to reproduce the analysis (minutes, any machine) and the runs (hours, Apple silicon) |
| `claims-to-experiments.md` | Each claim in the paper, the script that produces it and the value it gives |

Quick check (standard-library Python 3.9 or later, about three minutes on a laptop):

```bash
mkdir -p /tmp/r/summary && tar xJf results/runs.tar.xz -C /tmp/r
for c in clean mutants hist cost; do python3 harness/analyze.py $c /tmp/r; done
python3 harness/paper_numbers.py /tmp/r
cmp /tmp/r/summary/paper_numbers.json results/summary/paper_numbers.json && echo identical
```

Expected output: `identical`.

Licences: code MIT, data CC BY 4.0 (see `LICENSE`), except `data/prompts.jsonl`, which is derived
from databricks-dolly-15k and keeps that dataset's CC BY-SA 3.0 licence. The run records contain
model-generated token ids for those prompts.
