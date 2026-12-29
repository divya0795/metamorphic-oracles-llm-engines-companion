# Data availability

The harness, the 22 mutants, the prompts, the calibration bounds, the summary tables and the per-run
records are in the companion archive, deposited on Zenodo
(DOI: [10.5281/zenodo.25739756](https://doi.org/10.5281/zenodo.25739756)) with a source mirror at <https://github.com/divya0795/metamorphic-oracles-llm-engines-companion>.

The archive holds all 47,160 per-run records behind the paper.

- Prompts: `data/prompts.jsonl`, derived from databricks-dolly-15k (revision `bdd27f4d`,
  CC BY-SA 3.0).
- Models: public Hugging Face checkpoints at the revisions in `AE_README.md`; not redistributed.
- Engines: MLX-LM 0.32.2 (MIT) and llama.cpp `a1798caa` (MIT); not redistributed.
