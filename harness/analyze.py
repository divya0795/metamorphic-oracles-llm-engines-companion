"""Compute every number reported in the paper from the raw run records.

  analyze.py clean    <results_dir>           RQ1: calibration + false alarms (writes clean_*.csv/json)
  analyze.py mutants  <results_dir>           RQ2: mutation kills per oracle and relation
  analyze.py hist     <results_dir>           RQ3: historical bugs, buggy vs fixed version
  analyze.py cost     <results_dir>           RQ4: seconds and tokens per relation

Calibration: for each (engine/model/quantization) tag and relation, eps_r = KAPPA * the
largest log-probability gap on clean pairs of the calibration split (oracle.calibrate).
False alarms are counted on the evaluation split only.
"""
import csv, glob, json, os, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
import oracle  # noqa: E402

KAPPA = 1.5
RELS = ["rep", "batch", "prefix", "chunk", "spec", "cont", "backend"]
ORACLES = ["exact", "textsim", "fixedtol", "margin"]


def split_of(prompts_path):
    return {p["pid"]: p["split"] for p in map(json.loads, open(prompts_path))}


def pairs(runs):
    """runs: {(pid, rel): rec}. Yields (pid, rel, stats) for every follow-up with a source."""
    for (pid, rel), F in runs.items():
        if rel == "src":
            continue
        S = runs.get((pid, "src"))
        if S is not None:
            yield pid, rel, oracle.pair_stats(S, F)


def calib_and_eval(runs, split, kappa=KAPPA):
    cal_stats, ev = defaultdict(list), []
    for pid, rel, st in pairs(runs):
        if split.get(pid) == "calib":
            cal_stats[rel].append(st)
        else:
            ev.append((pid, rel, st))
    return oracle.calibrate(cal_stats, kappa), ev


def cmd_clean(rd, prompts):
    split = split_of(prompts)
    runs = oracle.load_runs(sorted(glob.glob(f"{rd}/clean/*.jsonl")))
    rows, cals, kappa_rows = [], {}, []
    for tag in sorted(runs):
        cal, ev = calib_and_eval(runs[tag], split)
        cals[tag] = cal
        by = defaultdict(list)
        for pid, rel, st in ev:
            by[rel].append(st)
        for rel in RELS:
            sts = by.get(rel, [])
            if not sts or rel not in cal:
                continue
            v = [oracle.verdicts(s, cal[rel]) for s in sts]
            ok = [s for s in sts if not s["failed"]]
            flips = [s for s in ok if s["d"] is not None]
            rows.append({
                "tag": tag, "relation": rel, "n_eval": len(sts),
                "flip_rate": round(len(flips) / max(len(ok), 1), 4),
                "median_first_div": (sorted(s["d"] for s in flips)[len(flips) // 2] if flips else ""),
                "max_delta_eval": round(max((max(s["deltas"]) for s in ok), default=0.0), 6),
                "eps": round(cal[rel]["eps"], 6), "n_calib": cal[rel]["n_pairs"],
                "calib_flips": cal[rel]["n_flips"],
                **{f"fa_{o}": sum(x[o] for x in v) for o in ORACLES},
                "fa_margin_envelope": sum(x["margin_reason"] == "envelope" for x in v),
                "fa_margin_flip": sum(x["margin_reason"] == "confident_flip" for x in v),
            })
        for k in (1.0, 1.25, 1.5, 2.0, 3.0):
            calk, evk = calib_and_eval(runs[tag], split, kappa=k)
            fa = sum(oracle.verdicts(st, calk[rel])["margin"] for _, rel, st in evk if rel in calk)
            kappa_rows.append({"tag": tag, "kappa": k, "n_eval_pairs": len(evk), "fa_margin": fa})
    os.makedirs(f"{rd}/summary", exist_ok=True)
    write_csv(f"{rd}/summary/clean_false_alarms.csv", rows)
    write_csv(f"{rd}/summary/clean_kappa_sweep.csv", kappa_rows)
    json.dump(cals, open(f"{rd}/summary/calibration.json", "w"), indent=1)
    tot = defaultdict(lambda: [0, 0])
    for r in rows:
        for o in ORACLES:
            tot[o][0] += r[f"fa_{o}"]
            tot[o][1] += r["n_eval"]
    for o in ORACLES:
        print(f"{o:9s} false alarms {tot[o][0]:5d} / {tot[o][1]} = {tot[o][0] / max(tot[o][1], 1):.3%}")
    return rows


def eval_flags(runs, cal, split):
    """{(pid, rel): verdicts} for the evaluation pairs of one run set."""
    out = {}
    for pid, rel, st in pairs(runs):
        if split.get(pid) == "calib" or rel not in cal:
            continue
        v = oracle.verdicts(st, cal[rel])
        v["failed"] = st["failed"]
        v["d"] = None if st["failed"] else st["d"]
        out[(pid, rel)] = v
    return out


def clean_cals(rd, split):
    runs = oracle.load_runs(sorted(glob.glob(f"{rd}/clean/*.jsonl")))
    cals = {tag: calib_and_eval(runs[tag], split)[0] for tag in runs}
    return runs, cals


MUT_CLASS = {}


def mutant_classes():
    here = os.path.join(os.path.dirname(__file__), "..", "mutants")
    sys.path.insert(0, here)
    import mlx_mutants, llamacpp_mutants  # noqa: E402
    for m in mlx_mutants.MUTANTS + llamacpp_mutants.MUTANTS:
        MUT_CLASS[m[0]] = (m[1], m[2], m[5])


def cmd_mutants(rd, prompts):
    """A mutant is killed by an oracle if some evaluation pair (pid, relation) is flagged on the
    mutant build but not on the clean build of the same configuration (same prompts, same
    epsilon from the clean calibration pairs). Raw flag counts are reported too."""
    split = split_of(prompts)
    mutant_classes()
    cruns, cals = clean_cals(rd, split)
    base = {tag: eval_flags(cruns[tag], cals[tag], split) for tag in cruns}
    mruns = oracle.load_runs(sorted(glob.glob(f"{rd}/mutants/*.jsonl")))
    rows, kill = [], []
    for tag in sorted(mruns):
        _, eng, mut, model, q = tag.split("/")
        ctag = f"{eng}/{model}/{q}"
        cal, b = cals[ctag], base[ctag]
        fl = eval_flags(mruns[tag], cal, split)
        krow = {"engine": eng, "mutant": mut, "class": MUT_CLASS[mut][0], "model": model,
                "n_pairs": len(fl), "n_failed": sum(v["failed"] for v in fl.values())}
        for o in ORACLES:
            diff = [k for k, v in fl.items() if v[o] and not b.get(k, {}).get(o, False)]
            krow[f"flag_{o}"] = sum(v[o] for v in fl.values())
            krow[f"diff_{o}"] = len(diff)
            krow[f"killed_{o}"] = int(len(diff) > 0)
            krow[f"rels_{o}"] = " ".join(sorted({r for _, r in diff}))
        kill.append(krow)
        for rel in RELS:
            ks = [k for k in fl if k[1] == rel]
            if not ks:
                continue
            r = {"engine": eng, "mutant": mut, "model": model, "relation": rel, "n": len(ks),
                 "failed": sum(fl[k]["failed"] for k in ks)}
            for o in ORACLES:
                r[f"flag_{o}"] = sum(fl[k][o] for k in ks)
                r[f"clean_{o}"] = sum(b.get(k, {}).get(o, False) for k in ks)
                r[f"diff_{o}"] = sum(fl[k][o] and not b.get(k, {}).get(o, False) for k in ks)
            rows.append(r)
    os.makedirs(f"{rd}/summary", exist_ok=True)
    write_csv(f"{rd}/summary/mutant_kills.csv", kill)
    write_csv(f"{rd}/summary/mutant_relations.csv", rows)
    for eng in ("mlx", "llamacpp"):
        ks = [k for k in kill if k["engine"] == eng]
        real = [k for k in ks if k["class"] != "control"]
        ctrl = [k for k in ks if k["class"] == "control"]
        line = " ".join(f"{o}={sum(k[f'killed_{o}'] for k in real)}/{len(real)}"
                        f"(ctrl {sum(k[f'killed_{o}'] for k in ctrl)}/{len(ctrl)})" for o in ORACLES)
        print(f"{eng:8s} kills (mutant x model) {line}")
    return kill


# replay -> (relation that exposes it, reference tree for calibration and false alarms)
HIST = {"A1": ("spec", "fix"), "A5": ("batch", "rel"), "B1": ("backend", "fix2"), "B5": ("backend", "fix")}


def cmd_hist(rd, prompts):
    """Per bug and configuration: epsilon from the reference (fixed) tree's calibration pairs;
    detection = evaluation pairs flagged on each tree, for the bug's relation and for rep."""
    split = split_of(prompts)
    runs = oracle.load_runs(sorted(glob.glob(f"{rd}/hist/*.jsonl")))
    rows = []
    for tag in sorted(runs):
        _, bug, tree, model, q = tag.split("/")
        rel, ref = HIST[bug]
        rtag = f"hist/{bug}/{ref}/{model}/{q}"
        cal = calib_and_eval(runs[rtag], split)[0]
        fl = eval_flags(runs[tag], cal, split)
        for r in (rel, "rep"):
            ks = [k for k in fl if k[1] == r]
            if not ks:
                continue
            row = {"bug": bug, "tree": tree, "reference": ref, "model": model, "quant": q,
                   "relation": r, "n": len(ks), "eps": round(cal[r]["eps"], 6),
                   "failed": sum(fl[k]["failed"] for k in ks),
                   "flips": sum(fl[k]["d"] is not None for k in ks)}
            for o in ORACLES:
                row[f"flag_{o}"] = sum(fl[k][o] for k in ks)
            row["margin_envelope"] = sum(fl[k]["margin_reason"] == "envelope" for k in ks)
            row["margin_flip"] = sum(fl[k]["margin_reason"] == "confident_flip" for k in ks)
            row["margin_failed"] = sum(fl[k]["margin_reason"] == "failed" for k in ks)
            rows.append(row)
    os.makedirs(f"{rd}/summary", exist_ok=True)
    write_csv(f"{rd}/summary/hist.csv", rows)
    for r in rows:
        if r["relation"] != "rep":
            print(f"{r['bug']} {r['tree']:4s} {r['model']:22s} {r['quant']:5s} {r['relation']:7s} n={r['n']:3d} "
                  f"eps={r['eps']:.3f} " + " ".join(f"{o}={r[f'flag_{o}']}" for o in ORACLES))
    return rows


def cmd_cost(rd, prompts):
    """Seconds per run by engine/model/relation (clean runs), and the oracle's own time."""
    import time
    runs = oracle.load_runs(sorted(glob.glob(f"{rd}/clean/*.jsonl")))
    rows = []
    for tag in sorted(runs):
        by = defaultdict(list)
        for (pid, rel), r in runs[tag].items():
            by[rel].append(r["seconds"])
        src = sum(by["src"]) / max(len(by["src"]), 1)
        t0 = time.perf_counter()
        n = sum(1 for _ in pairs(runs[tag]))
        ot = (time.perf_counter() - t0) / max(n, 1)
        for rel in ["src"] + RELS:
            if by.get(rel):
                m = sum(by[rel]) / len(by[rel])
                rows.append({"tag": tag, "relation": rel, "n": len(by[rel]), "mean_s": round(m, 4),
                             "ratio_to_src": round(m / src, 3) if src else "",
                             "oracle_ms_per_pair": round(ot * 1000, 3)})
    os.makedirs(f"{rd}/summary", exist_ok=True)
    write_csv(f"{rd}/summary/cost.csv", rows)
    for r in rows:
        print(f"{r['tag']:40s} {r['relation']:8s} n={r['n']:4d} {r['mean_s']:7.3f}s x{r['ratio_to_src']} oracle {r['oracle_ms_per_pair']} ms")
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    cmd, rd = sys.argv[1], sys.argv[2]
    prompts = os.path.join(os.path.dirname(__file__), "..", "data", "prompts.jsonl")
    {"clean": cmd_clean, "mutants": cmd_mutants, "hist": cmd_hist, "cost": cmd_cost}[cmd](rd, prompts)
