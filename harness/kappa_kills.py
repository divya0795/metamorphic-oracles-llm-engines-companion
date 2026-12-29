"""Sensitivity of the margin oracle to kappa: clean false alarms and mutant kills per kappa.

  kappa_kills.py <results_dir>     writes <results_dir>/summary/kappa_kills.csv (totals) and
                                   <results_dir>/summary/kappa_kills_rows.csv (one row per
                                   kappa x mutant x model x quantization)

Same kill criterion as analyze.py mutants (flagged on the mutant build, not on the clean build of
the same configuration), with epsilon recomputed from the clean calibration pairs for each kappa.
"""
import csv, glob, os, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
import analyze as A  # noqa: E402
import oracle  # noqa: E402

KAPPAS = (1.0, 1.25, 1.5, 2.0, 3.0)


def main():
    rd = sys.argv[1]
    prompts = os.path.join(os.path.dirname(__file__), "..", "data", "prompts.jsonl")
    split = A.split_of(prompts)
    A.mutant_classes()
    cruns = oracle.load_runs(sorted(glob.glob(f"{rd}/clean/*.jsonl")))
    mruns = oracle.load_runs(sorted(glob.glob(f"{rd}/mutants/*.jsonl")))
    out, per_row = [], []
    for k in KAPPAS:
        cals = {t: A.calib_and_eval(cruns[t], split, kappa=k)[0] for t in cruns}
        base = {t: A.eval_flags(cruns[t], cals[t], split) for t in cruns}
        fa = sum(v["margin"] for b in base.values() for v in b.values())
        n = sum(len(b) for b in base.values())
        kills, det = defaultdict(int), defaultdict(int)
        rows = defaultdict(int)
        for tag in mruns:
            _, eng, mut, model, q = tag.split("/")
            ctag = f"{eng}/{model}/{q}"
            fl = A.eval_flags(mruns[tag], cals[ctag], split)
            b = base[ctag]
            diff = [x for x, v in fl.items() if v["margin"] and not b.get(x, {}).get("margin", False)]
            grp = f"{eng}/{'control' if A.MUT_CLASS[mut][0] == 'control' else 'real'}"
            rows[grp] += 1
            kills[grp] += int(len(diff) > 0)
            det[grp] += len(diff)
            per_row.append({"kappa": k, "engine": eng, "mutant": mut, "model": model, "quant": q,
                            "class": grp.split("/")[1], "pairs_flagged_beyond_clean": len(diff),
                            "killed": int(len(diff) > 0)})
        r = {"kappa": k, "clean_fa": fa, "clean_n": n}
        for g in ("mlx/real", "llamacpp/real", "mlx/control", "llamacpp/control"):
            r[f"kills_{g}"] = kills[g]
            r[f"rows_{g}"] = rows[g]
            r[f"detections_{g}"] = det[g]
        out.append(r)
        print(r)
    os.makedirs(f"{rd}/summary", exist_ok=True)
    with open(f"{rd}/summary/kappa_kills.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    with open(f"{rd}/summary/kappa_kills_rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_row[0]))
        w.writeheader()
        w.writerows(per_row)


if __name__ == "__main__":
    main()
