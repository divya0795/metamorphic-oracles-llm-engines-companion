"""Every number the paper reports, from the raw run records, in one JSON file.

  paper_numbers.py <results_dir> [out.json]

Adds to analyze.py (same calibration, same verdicts):
  - false-alarm rates per oracle, per relation and per engine, with 95% intervals from a
    bootstrap that resamples prompts (a prompt's pairs across relations and configurations are
    correlated, so the prompt is the unit), 2,000 resamples, seed 4101;
  - the gap at the first divergent token on clean flips vs on mutant and bug pairs;
  - an ablation of the margin oracle: envelope test only, confident-flip test only, both;
  - a text-similarity baseline re-thresholded so that its clean false-alarm rate on the
    evaluation split is at most the margin oracle's (a generous, eval-tuned baseline);
  - mutation kills under each variant, and replay detection under each variant.
"""
import glob, json, os, random, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
import analyze as A  # noqa: E402
import oracle  # noqa: E402

B, SEED = 2000, 4101


def boot_rate(flags_by_pid, B=B, seed=SEED):
    """flags_by_pid: pid -> (n_flagged, n_pairs). Rate and 95% percentile CI over prompts."""
    pids = sorted(flags_by_pid)
    tot = sum(v[1] for v in flags_by_pid.values())
    rate = sum(v[0] for v in flags_by_pid.values()) / max(tot, 1)
    rng = random.Random(seed)
    rs = []
    for _ in range(B):
        f = n = 0
        for _ in pids:
            a, b = flags_by_pid[pids[rng.randrange(len(pids))]]
            f += a; n += b
        rs.append(f / max(n, 1))
    rs.sort()
    return {"rate": round(rate, 5), "lo": round(rs[int(0.025 * B)], 5), "hi": round(rs[int(0.975 * B) - 1], 5),
            "flagged": sum(v[0] for v in flags_by_pid.values()), "n": tot}


def variants(st, cal_rel, sim_thr=None):
    v = oracle.verdicts(st, cal_rel)
    out = {o: v[o] for o in A.ORACLES}
    if st["failed"]:
        out.update(env_only=True, flip_only=True, textsim_matched=True)
        return out
    eps = max(cal_rel["eps"], 1e-6)
    out["env_only"] = max(st["deltas"], default=0.0) > eps
    out["flip_only"] = st["d"] is not None and st["gap"] is not None and st["gap"] > 2 * eps
    out["textsim_matched"] = st["sim"] < (sim_thr if sim_thr is not None else cal_rel["sim_min"])
    return out


VARS = A.ORACLES + ["env_only", "flip_only", "textsim_matched"]


def eval_pairs(runs, cal, split):
    out = {}
    for pid, rel, st in A.pairs(runs):
        if split.get(pid) == "calib" or rel not in cal:
            continue
        out[(pid, rel)] = st
    return out


def main():
    rd = sys.argv[1]
    outp = sys.argv[2] if len(sys.argv) > 2 else f"{rd}/summary/paper_numbers.json"
    prompts = os.path.join(os.path.dirname(__file__), "..", "data", "prompts.jsonl")
    split = A.split_of(prompts)
    cruns = oracle.load_runs(sorted(glob.glob(f"{rd}/clean/*.jsonl")))
    cals = {t: A.calib_and_eval(cruns[t], split)[0] for t in cruns}
    cev = {t: eval_pairs(cruns[t], cals[t], split) for t in cruns}
    R = {"configs": sorted(cruns), "calibration": cals}

    # --- matched text-similarity threshold: largest t with clean eval FA <= margin FA ---------
    allsims, n_all, fa_margin = [], 0, 0
    for t in cruns:
        for k, st in cev[t].items():
            n_all += 1
            v = oracle.verdicts(st, cals[t][k[1]])
            fa_margin += v["margin"]
            if not st["failed"]:
                allsims.append(st["sim"])
    allsims.sort()
    sim_thr = allsims[fa_margin] if fa_margin < len(allsims) else 0.0  # flags < thr: at most fa_margin pairs
    R["textsim_matched_threshold"] = sim_thr

    # --- RQ1: clean false alarms ---------------------------------------------------------------
    def fa_table(select):
        acc = {o: defaultdict(lambda: [0, 0]) for o in VARS}
        for t in cruns:
            for (pid, rel), st in cev[t].items():
                if not select(t, rel):
                    continue
                v = variants(st, cals[t][rel], sim_thr)
                for o in VARS:
                    acc[o][pid][0] += v[o]; acc[o][pid][1] += 1
        return {o: boot_rate(dict(acc[o])) for o in VARS if acc[o]}

    R["fa_overall"] = fa_table(lambda t, r: True)
    R["fa_by_engine"] = {e: fa_table(lambda t, r, e=e: t.startswith(e + "/")) for e in ("mlx", "llamacpp")}
    R["fa_by_relation"] = {rel: fa_table(lambda t, r, rel=rel: r == rel) for rel in A.RELS}
    R["fa_by_engine_relation"] = {f"{e}/{rel}": fa_table(lambda t, r, e=e, rel=rel: t.startswith(e + "/") and r == rel)
                                  for e in ("mlx", "llamacpp") for rel in A.RELS
                                  if any(t.startswith(e + "/") and k[1] == rel for t in cruns for k in cev[t])}
    # flip rate and gaps of clean flips
    flips, gaps = defaultdict(lambda: [0, 0]), []
    for t in cruns:
        for (pid, rel), st in cev[t].items():
            if st["failed"]:
                continue
            e = t.split("/")[0]
            flips[f"{e}/{rel}"][1] += 1
            if st["d"] is not None:
                flips[f"{e}/{rel}"][0] += 1
                eps = cals[t][rel]["eps"]
                gaps.append({"gap": st["gap"], "eps": eps, "gap_over_eps": st["gap"] / eps if eps else None})
    R["clean_flip_rate"] = {k: round(a / b, 4) for k, (a, b) in flips.items()}
    R["clean_flips_n"] = len(gaps)
    R["clean_flips_gap_le_2eps"] = sum(g["gap"] <= 2 * g["eps"] for g in gaps)
    R["clean_flips_gap_quantiles"] = quant([g["gap"] for g in gaps])
    R["eps_range"] = {e: [round(min(c[r]["eps"] for t, c in cals.items() if t.startswith(e + "/") for r in c), 4),
                          round(max(c[r]["eps"] for t, c in cals.items() if t.startswith(e + "/") for r in c), 4)]
                      for e in ("mlx", "llamacpp")}
    R["eps_by_relation"] = {f"{e}/{r}": [round(min(c[r]["eps"] for t, c in cals.items() if t.startswith(e + "/") and r in c), 4),
                                         round(max(c[r]["eps"] for t, c in cals.items() if t.startswith(e + "/") and r in c), 4)]
                            for e in ("mlx", "llamacpp") for r in A.RELS
                            if any(t.startswith(e + "/") and r in c for t, c in cals.items())}
    R["clean_calib_failed"] = sum(c[r]["n_failed"] for c in cals.values() for r in c)
    R["clean_eval_failed"] = sum(st["failed"] for t in cev for st in cev[t].values())

    # kappa sweep (overall margin FA)
    ks = {}
    for kappa in (1.0, 1.25, 1.5, 2.0, 3.0):
        f = n = 0
        for t in cruns:
            calk = A.calib_and_eval(cruns[t], split, kappa=kappa)[0]
            for (pid, rel), st in cev[t].items():
                f += oracle.verdicts(st, calk[rel])["margin"]; n += 1
        ks[str(kappa)] = {"fa": f, "n": n, "rate": round(f / n, 5)}
    R["kappa_sweep_fa"] = ks

    # --- RQ2: mutants ---------------------------------------------------------------------------
    A.mutant_classes()
    mruns = oracle.load_runs(sorted(glob.glob(f"{rd}/mutants/*.jsonl")))
    base = {}
    for t in cruns:
        base[t] = {k: variants(st, cals[t][k[1]], sim_thr) for k, st in cev[t].items()}
    kills = []
    mgaps = []
    for tag in sorted(mruns):
        _, eng, mut, model, q = tag.split("/")
        ct = f"{eng}/{model}/{q}"
        row = {"engine": eng, "mutant": mut, "class": A.MUT_CLASS[mut][0], "model": model}
        mp = eval_pairs(mruns[tag], cals[ct], split)
        vs = {k: variants(st, cals[ct][k[1]], sim_thr) for k, st in mp.items()}
        row["n_pairs"] = len(vs)
        row["n_failed"] = sum(st["failed"] for st in mp.values())
        for o in VARS:
            diff = [k for k, v in vs.items() if v[o] and not base[ct].get(k, {}).get(o, False)]
            row[f"diff_{o}"] = len(diff)
            row[f"killed_{o}"] = int(bool(diff))
        for k, st in mp.items():
            e_ = cals[ct][k[1]]["eps"]
            if not st["failed"] and st["d"] is not None and not (base[ct].get(k, {}).get("exact")) and e_ > 0:
                mgaps.append(st["gap"] / e_)
        kills.append(row)
    R["mutant_rows"] = kills
    summ = {}
    for eng in ("mlx", "llamacpp"):
        for grp, sel in (("real", lambda k: k["class"] != "control"), ("control", lambda k: k["class"] == "control")):
            ks_ = [k for k in kills if k["engine"] == eng and sel(k)]
            summ[f"{eng}/{grp}"] = {"n": len(ks_), **{o: sum(k[f"killed_{o}"] for k in ks_) for o in VARS}}
    R["mutant_summary"] = summ
    R["mutant_new_flip_gap_over_eps_quantiles"] = quant(mgaps)

    # --- RQ3: replays -------------------------------------------------------------------------
    hruns = oracle.load_runs(sorted(glob.glob(f"{rd}/hist/*.jsonl")))
    hrows = []
    for tag in sorted(hruns):
        _, bug, tree, model, q = tag.split("/")
        rel, ref = A.HIST[bug]
        cal = A.calib_and_eval(hruns[f"hist/{bug}/{ref}/{model}/{q}"], split)[0]
        ev = {k: st for k, st in eval_pairs(hruns[tag], cal, split).items() if k[1] in (rel, "rep")}
        for r in (rel, "rep"):
            sts = [st for k, st in ev.items() if k[1] == r]
            if not sts:
                continue
            vs = [variants(st, cal[r]) for st in sts]
            row = {"bug": bug, "tree": tree, "model": model, "quant": q, "relation": r, "n": len(sts),
                   "eps": round(cal[r]["eps"], 4), "failed": sum(st["failed"] for st in sts),
                   "flips": sum((not st["failed"]) and st["d"] is not None for st in sts)}
            for o in VARS:
                row[o] = sum(v[o] for v in vs)
            if r != "rep":
                late = [st for k, st in ev.items() if k[1] == r and k[0] % 2 == 1]
                row["odd_pid_margin"] = sum(variants(st, cal[r])["margin"] for st in late)
            hrows.append(row)
    R["hist_rows"] = hrows
    # B5: how far the bug moves the CPU run itself (bug tree vs fix tree, same prompt and build
    # options); a tester never has this pair, it only sizes the fault against the envelope.
    b5 = {}
    for model in sorted({k.split("/")[3] for k in hruns if k.startswith("hist/B5/")}):
        b, f = hruns[f"hist/B5/bug/{model}/Q8_0"], hruns[f"hist/B5/fix/{model}/Q8_0"]
        for rel in ("src", "backend"):
            sts = [oracle.pair_stats(f[(pid, r)], x) for (pid, r), x in b.items()
                   if r == rel and split.get(pid) == "eval" and (pid, r) in f]
            ok = [st for st in sts if not st["failed"]]
            b5[f"{model}/{rel}"] = {"n": len(sts), "token_diff": sum(st["d"] is not None for st in ok),
                                    "max_delta": round(max((max(st["deltas"]) for st in ok), default=0.0), 4)}
    R["b5_bug_vs_fix"] = b5

    # --- RQ4: cost ------------------------------------------------------------------------------
    cost = defaultdict(lambda: defaultdict(list))
    for t in cruns:
        e = t.split("/")[0]
        for (pid, rel), r in cruns[t].items():
            cost[e][rel].append(r["seconds"])
    R["cost_mean_seconds"] = {e: {rel: round(sum(v) / len(v), 4) for rel, v in d.items()} for e, d in cost.items()}
    R["records"] = {"clean": sum(len(v) for v in cruns.values()), "mutants": sum(len(v) for v in mruns.values()),
                    "hist": sum(len(v) for v in hruns.values())}
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    json.dump(R, open(outp, "w"), indent=1, default=str)
    print(json.dumps({k: R[k] for k in ("records", "textsim_matched_threshold", "fa_overall", "mutant_summary",
                                        "clean_flips_n", "clean_flips_gap_le_2eps", "kappa_sweep_fa")}, indent=1))


def quant(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return {}
    q = lambda p: round(xs[min(int(p * len(xs)), len(xs) - 1)], 4)
    return {"n": len(xs), "p10": q(.1), "p50": q(.5), "p90": q(.9), "p99": q(.99), "max": round(xs[-1], 4)}


if __name__ == "__main__":
    main()
