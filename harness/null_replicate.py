"""Clean-versus-clean replicate for llama.cpp (reviewer item M8 / R2-m12), added 2026-12-28.

  null_replicate.py <results_dir>     reads <results_dir>/clean and <results_dir>/null,
                                      writes <results_dir>/summary/null_replicate.json

The null runs (run_null_replicate.sh) are the mutant protocol on the pristine llama.cpp build of
commit a1798caa. Each is scored exactly as r1_analysis.py scores a mutant and the identical-code
builds in its "replicate_builds": a pair counts when an oracle flags it on the null build and not
on the clean build of the same configuration, with the clean calibration bounds, the global
tolerance tau of r1_extra.json and the matched text-similarity threshold of paper_numbers.json.
No other summary file is read for writing or changed.
"""
import glob, json, os, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
import analyze as A  # noqa: E402
import oracle  # noqa: E402
import r1_analysis as R1  # noqa: E402


def main():
    rd = sys.argv[1]
    here = os.path.dirname(os.path.abspath(__file__))
    split = A.split_of(os.path.join(here, "..", "data", "prompts.jsonl"))
    summ = os.path.join(here, "..", "results", "summary")
    tau = json.load(open(os.path.join(summ, "r1_extra.json")))["gtol_tau"]
    sim_thr = json.load(open(os.path.join(summ, "paper_numbers.json")))["textsim_matched_threshold"]
    kw = lambda o: {"tau": tau.get(o), "sim_thr": sim_thr}
    cruns = oracle.load_runs(sorted(glob.glob(f"{rd}/clean/llamacpp_*.jsonl")))
    cals = {t: R1.calib(cruns[t], split) for t in cruns}
    nruns = oracle.load_runs(sorted(glob.glob(f"{rd}/null/*.jsonl")))
    out = {"oracles": R1.OR, "gtol_tau": tau, "textsim_matched_threshold": sim_thr, "builds": []}
    for tag in sorted(nruns):
        _, eng, mut, model, q = tag.split("/")
        ctag = f"{eng}/{model}/{q}"
        cal = cals[ctag]
        cev = {(p, r): st for p, r, st in R1.pairs_ext(cruns[ctag]) if split.get(p) != "calib" and r in cal}
        sts = {(p, r): st for p, r, st in R1.pairs_ext(nruns[tag]) if split.get(p) != "calib" and r in cal}
        row = {"build": tag, "n_pairs": len(sts), "n_failed": sum(st["failed"] for st in sts.values()),
               "missing_vs_clean": len(set(cev) - set(sts))}
        for o in R1.OR:
            fl = {k for k, st in sts.items() if R1.flag(o, st, cal[k[1]], **kw(o))}
            base = {k for k, st in cev.items() if R1.flag(o, st, cal[k[1]], **kw(o))}
            row[f"flag_{o}"] = len(fl)
            row[f"clean_{o}"] = len(base)
            row[f"diff_{o}"] = len(fl - base)
            byrel = defaultdict(int)
            for _, r in fl - base:
                byrel[r] += 1
            row[f"diff_{o}_by_relation"] = dict(sorted(byrel.items()))
        out["builds"].append(row)
    os.makedirs(f"{rd}/summary", exist_ok=True)
    with open(f"{rd}/summary/null_replicate.json", "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    for r in out["builds"]:
        print(r["build"], "pairs", r["n_pairs"], " ".join(f"{o}={r[f'diff_{o}']}" for o in R1.OR))


if __name__ == "__main__":
    main()
