"""Analyses added after the external review (round 3), from the same run records.

  r3_analysis.py <results_dir>       writes <results_dir>/summary/r3_extra.json
                                     (needs summary/r1_extra.json and paper_numbers.json there)

  control_rule   kills under a rule set by the shared-path controls: a real mutant-model pair is
                 killed by an oracle only if its new-flag count exceeds that oracle's largest count
                 on the executed shared-path control pairs (M12 on both models, L08 on SmolLM2),
                 which no relation can see by design. Sign tests of margin against each oracle.
  discriminating real mutant-model pairs killed by all five main oracles (exact, matched text
                 similarity, top-k, global tolerance, margin), unexecuted, and the rest.
  folds          the clean prompts that were run are 40 calibration prompts (0-4 of each 30-prompt
                 category) and 80 evaluation prompts (10-19). Split them into three disjoint folds
                 A = 0-4, B = 10-14, C = 15-19; calibrate on each fold (lambda = 1.5) and count the
                 margin oracle's clean false alarms on the other 80. Mutants ran on 10-19 only, so
                 kills are compared on common prompt sets: fold B calibration is scored on C's
                 mutant prompts, fold C on B's, each against fold A on the same prompts.
  eps_bootstrap  per configuration and relation, 2,000 resamples of the 40 calibration prompts
                 (seed 4101): the 2.5th percentile of the resampled bound as a fraction of the bound
                 (the upper end is the bound itself, a maximum cannot grow under resampling), and
                 the ratio of the second-largest to the largest calibration Delta.
"""
import glob, json, os, random, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
import analyze as A  # noqa: E402
import oracle  # noqa: E402
from r1_analysis import pairs_ext, calib, flag, sign_test  # noqa: E402

MAIN = ["exact", "textsim_matched", "topk", "gtol", "margin"]
ALL = MAIN + ["head"]
SHARED_CONTROLS = {("mlx", "M12_sdpa_scale", "Qwen2.5-1.5B-Instruct"),
                   ("mlx", "M12_sdpa_scale", "SmolLM2-360M-Instruct"),
                   ("llamacpp", "L08_kq_scale_shared", "SmolLM2-360M-Instruct")}
UNEXECUTED_REAL = {("mlx", "M10_rope_decode", "Qwen2.5-1.5B-Instruct")}
FOLDS = {"A": lambda i: i % 30 < 5, "B": lambda i: 10 <= i % 30 < 15, "C": lambda i: 15 <= i % 30 < 20}


def quant(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, int(q * len(xs))))]


def main():
    rd = sys.argv[1]
    R1 = json.load(open(f"{rd}/summary/r1_extra.json"))
    R = {}

    # --- control-set kill rule -----------------------------------------------------------------
    rows = R1["mutant_rows"]
    ctl = [r for r in rows if (r["engine"], r["mutant"], r["model"]) in SHARED_CONTROLS]
    real = [r for r in rows if r["class"] == "real"]
    thr = {o: max(r[f"diff_{o}"] for r in ctl) for o in ALL}
    killed = {o: {(r["engine"], r["mutant"], r["model"]): int(r[f"diff_{o}"] > thr[o]) for r in real} for o in ALL}
    R["control_rule"] = {
        "thresholds": thr,
        "control_kills_rule1": {o: sum(r[f"killed_{o}"] for r in ctl) for o in ALL} | {"n": len(ctl)},
        "kills": {o: sum(killed[o].values()) for o in ALL} | {"n": len(real)},
        "sign_tests": {o: {"margin_only": sum(killed["margin"][k] and not killed[o][k] for k in killed[o]),
                           "other_only": sum(killed[o][k] and not killed["margin"][k] for k in killed[o])}
                       for o in ALL if o != "margin"},
    }
    for o, v in R["control_rule"]["sign_tests"].items():
        v["p_two_sided"] = round(sign_test(v["margin_only"], v["other_only"]), 4)

    # --- discriminating pairs ------------------------------------------------------------------
    allk = [r for r in real if all(r[f"killed_{o}"] for o in MAIN)]
    unex = [r for r in real if (r["engine"], r["mutant"], r["model"]) in UNEXECUTED_REAL]
    rest = [r for r in real if r not in allk and r not in unex]
    R["discriminating"] = {"killed_by_all_five": len(allk), "unexecuted": len(unex),
                           "rest": [f"{r['mutant'][:3]}/{r['model'][:6]}" for r in rest]}

    # --- calibration folds ---------------------------------------------------------------------
    prompts = os.path.join(os.path.dirname(__file__), "..", "data", "prompts.jsonl")
    base_split = A.split_of(prompts)
    A.mutant_classes()
    cruns = oracle.load_runs(sorted(glob.glob(f"{rd}/clean/*.jsonl")))
    mruns = oracle.load_runs(sorted(glob.glob(f"{rd}/mutants/*.jsonl")))
    run_pids = sorted({p for t in cruns for (p, _r) in cruns[t]})
    cst = {t: list(pairs_ext(cruns[t])) for t in cruns}
    mst = {tag: list(pairs_ext(mruns[tag])) for tag in mruns}
    folds = {}
    for name, inf in FOLDS.items():
        split = {p: ("calib" if inf(p) else "eval") for p in run_pids}
        cals = {}
        for t in cruns:
            by = defaultdict(list)
            for p, rel, st in cst[t]:
                if split.get(p) == "calib":
                    by[rel].append(st)
            cals[t] = {}
            for rel, sts in by.items():
                ok = [s for s in sts if not s["failed"]]
                dm = max((max(s["deltas"]) for s in ok if s["deltas"]), default=0.0)
                cals[t][rel] = {"eps": 1.5 * dm}
        cflag = {t: {(p, rel): flag("margin", st, cals[t][rel]) for p, rel, st in cst[t]
                     if split.get(p) == "eval" and rel in cals[t]} for t in cruns}
        fa = sum(v for t in cflag for v in cflag[t].values())
        n = sum(len(cflag[t]) for t in cflag)
        folds[name] = {"clean_fa": fa, "clean_n": n, "cals": cals, "cflag": cflag}
    out = {k: {"clean_fa": v["clean_fa"], "clean_n": v["clean_n"],
               "rate_pct": round(100 * v["clean_fa"] / v["clean_n"], 2)} for k, v in folds.items()}

    def kills_on(fold, pidset):
        cals, cflag = folds[fold]["cals"], folds[fold]["cflag"]
        k, det, ctl_k = 0, 0, 0
        for tag in mruns:
            _, eng, mut, model, q = tag.split("/")
            ctag = f"{eng}/{model}/{q}"
            nn = sum(1 for p, rel, st in mst[tag] if p in pidset and rel in cals[ctag]
                     and flag("margin", st, cals[ctag][rel]) and not cflag[ctag].get((p, rel), False))
            if A.MUT_CLASS[mut][0] == "control":
                ctl_k += nn >= 1
            else:
                k += nn >= 1; det += nn
        return {"real_kills": k, "real_det": det, "control_kills": ctl_k}
    Bp = {p for p in run_pids if FOLDS["B"](p)}
    Cp = {p for p in run_pids if FOLDS["C"](p)}
    out["kills_on_C_prompts"] = {"calib_B": kills_on("B", Cp), "calib_A": kills_on("A", Cp)}
    out["kills_on_B_prompts"] = {"calib_C": kills_on("C", Bp), "calib_A": kills_on("A", Bp)}
    out["kills_on_BC_prompts_calib_A"] = kills_on("A", Bp | Cp)
    R["folds"] = out

    # --- epsilon bootstrap ---------------------------------------------------------------------
    rng = random.Random(4101)
    cells = []
    for t in sorted(cruns):
        by = defaultdict(dict)
        for p, rel, st in cst[t]:
            if base_split.get(p) == "calib" and not st["failed"]:
                by[rel][p] = max(st["deltas"], default=0.0)
        for rel, d in sorted(by.items()):
            vals = list(d.values())
            top = max(vals)
            if top <= 0:
                continue
            bs = [max(vals[rng.randrange(len(vals))] for _ in vals) for _ in range(2000)]
            s = sorted(vals, reverse=True)
            cells.append({"config": t, "rel": rel, "eps": round(1.5 * top, 4),
                          "p2.5_over_eps": round(quant(bs, 0.025) / top, 3),
                          "second_over_max": round(s[1] / top, 3) if len(s) > 1 else None})
    r = [c["p2.5_over_eps"] for c in cells]
    s2 = [c["second_over_max"] for c in cells if c["second_over_max"] is not None]
    R["eps_bootstrap"] = {"n_cells": len(cells), "p2.5_over_eps_median": quant(r, 0.5), "p2.5_over_eps_min": min(r),
                          "second_over_max_median": quant(s2, 0.5),
                          "cells_max_over_1p5x_second": sum(1 for x in s2 if x < 1 / 1.5), "cells": cells}

    os.makedirs(f"{rd}/summary", exist_ok=True)
    json.dump(R, open(f"{rd}/summary/r3_extra.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in R.items() if k != "eps_bootstrap"}, indent=1))
    print({k: v for k, v in R["eps_bootstrap"].items() if k != "cells"})


if __name__ == "__main__":
    main()
