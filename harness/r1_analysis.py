"""Analyses added in revision round 1, from the same run records and calibration as analyze.py.

  r1_analysis.py <results_dir>       writes <results_dir>/summary/r1_extra.json

  topk     practitioner baseline: the rule of vLLM's tests/models/utils.py::check_logprobs_close
           (default near_tie_tol=0): walk to the first divergent token d and require each run's
           token there to be in the other run's top-k list; no numeric comparison, stop at d.
  gtol     one global log-probability tolerance tau for every engine, configuration and
           relation (Delta_i > tau, or a flip with gap > 2 tau), with tau the smallest value whose
           clean false-alarm count does not exceed the margin oracle's (tuned in hindsight on the
           evaluation pairs, like textsim_matched). gtol_env: the same without the flip rule.
  head     margin oracle with Delta restricted to tokens whose source log-probability is > -4.

Also: build-level verdicts on clean builds and on replicate builds (unexecuted mutants), kills
under a >= 2-pair rule, the flip-rule identity (a flip whose two tokens are listed in both runs
cannot exceed 2*eps without the envelope firing), paired bootstrap over prompts of detection
differences, exact sign tests on kills, and the bfloat16 resolution check over all MLX files.
"""
import glob, json, math, os, random, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(__file__))
import analyze as A  # noqa: E402
import oracle  # noqa: E402
import paper_numbers as P  # noqa: E402

HEAD = -4.0
UNEXECUTED = {("mlx", "M10_rope_decode", "Qwen2.5-1.5B-Instruct"),
              ("mlx", "M11_rope_shift_global", "Qwen2.5-1.5B-Instruct"),
              ("llamacpp", "L08_kq_scale_shared", "Qwen2.5-1.5B-Instruct")}
EQUIV_OR_UNEXEC = UNEXECUTED | {("mlx", "M06_spec_draft_rewind", "Qwen2.5-1.5B-Instruct"),
                                ("mlx", "M06_spec_draft_rewind", "SmolLM2-360M-Instruct"),
                                ("mlx", "M11_rope_shift_global", "SmolLM2-360M-Instruct")}


def ext(S, F):
    st = oracle.pair_stats(S, F)
    if st["failed"]:
        return st
    d = st["d"]
    last = d if d is not None else len(S["tokens"]) - 1
    dh = []
    for i in range(last + 1):
        ms = dict(zip(S["top_ids"][i], S["top_lp"][i])); ms.setdefault(S["tokens"][i], S["chosen_lp"][i])
        mf = dict(zip(F["top_ids"][i], F["top_lp"][i])); mf.setdefault(F["tokens"][i], F["chosen_lp"][i])
        c = [t for t in set(ms) & set(mf) if ms[t] > HEAD]
        dh.append(max(abs(ms[t] - mf[t]) for t in c) if c else 0.0)
    st["deltas_head"] = dh
    if d is not None:
        ks, kf = set(S["top_ids"][d]), set(F["top_ids"][d])
        s, f = S["tokens"][d], F["tokens"][d]
        st["topk_ok"] = (s in kf) and (f in ks)
        st["both_listed"] = s in ks and s in kf and f in ks and f in kf
    return st


def pairs_ext(runs):
    for pid, rel, F in ((p, r, F) for (p, r), F in runs.items()):
        if rel == "src":
            continue
        S = runs.get((pid, "src"))
        if S is not None:
            yield pid, rel, ext(S, F)


def calib(runs, split, kappa=1.5):
    by = defaultdict(list)
    for pid, rel, st in pairs_ext(runs):
        if split.get(pid) == "calib":
            by[rel].append(st)
    cal = {}
    for rel, sts in by.items():
        ok = [s for s in sts if not s["failed"]]
        dm = max((max(s["deltas"]) for s in ok if s["deltas"]), default=0.0)
        dh = max((max(s["deltas_head"]) for s in ok if s["deltas_head"]), default=0.0)
        cal[rel] = {"eps": kappa * dm, "eps_head": kappa * dh,
                    "sim_min": min((s["sim"] for s in ok), default=1.0)}
    return cal


def flag(o, st, c, tau=None, sim_thr=None, kscale=1.0):
    if st["failed"]:
        return True
    d = st["d"]
    if o == "exact":
        return d is not None
    if o == "textsim_matched":
        return st["sim"] < sim_thr
    if o == "topk":
        return d is not None and not st["topk_ok"]
    if o in ("margin", "head"):
        e = max(kscale * (c["eps"] if o == "margin" else c["eps_head"]), 1e-6)
        dl = st["deltas"] if o == "margin" else st["deltas_head"]
        return max(dl, default=0.0) > e or (d is not None and st["gap"] is not None and st["gap"] > 2 * e)
    if o in ("gtol", "gtol_env"):
        if max(st["deltas"], default=0.0) > tau:
            return True
        return o == "gtol" and d is not None and st["gap"] is not None and st["gap"] > 2 * tau
    raise ValueError(o)


OR = ["exact", "textsim_matched", "topk", "gtol", "gtol_env", "head", "margin"]


def sign_test(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main():
    rd = sys.argv[1]
    prompts = os.path.join(os.path.dirname(__file__), "..", "data", "prompts.jsonl")
    split = A.split_of(prompts)
    A.mutant_classes()
    R = {}
    cruns = oracle.load_runs(sorted(glob.glob(f"{rd}/clean/*.jsonl")))
    cals = {t: calib(cruns[t], split) for t in cruns}
    cev = {t: {(p, r): st for p, r, st in pairs_ext(cruns[t]) if split.get(p) != "calib" and r in cals[t]}
           for t in cruns}
    sim_thr = json.load(open(f"{rd}/summary/paper_numbers.json"))["textsim_matched_threshold"]
    fa_margin = sum(flag("margin", st, cals[t][k[1]]) for t in cev for k, st in cev[t].items())

    # global tau: smallest tau with clean FA <= margin's
    def fa_tau(o, tau):
        return sum(flag(o, st, None, tau=tau) for t in cev for st in cev[t].values())
    taus = {}
    for o in ("gtol", "gtol_env"):
        lo, hi = 0.0, 16.0
        for _ in range(40):
            mid = (lo + hi) / 2
            if fa_tau(o, mid) <= fa_margin:
                hi = mid
            else:
                lo = mid
        taus[o] = round(hi, 4)
    R["gtol_tau"] = taus
    kw = lambda o: {"tau": taus.get(o), "sim_thr": sim_thr}

    # --- clean false alarms per oracle (pair level, bootstrap over prompts) and build level ---
    fa = {}
    for o in OR:
        acc = defaultdict(lambda: [0, 0])
        for t in cev:
            for (pid, rel), st in cev[t].items():
                acc[pid][0] += flag(o, st, cals[t][rel], **kw(o)); acc[pid][1] += 1
        fa[o] = P.boot_rate(dict(acc))
    R["fa_overall"] = fa
    R["fa_by_engine"] = {}
    for e in ("mlx", "llamacpp"):
        R["fa_by_engine"][e] = {o: sum(flag(o, st, cals[t][k[1]], **kw(o)) for t in cev if t.startswith(e + "/")
                                       for k, st in cev[t].items()) for o in OR}
    R["fa_by_relation"] = {rel: {o: sum(flag(o, st, cals[t][k[1]], **kw(o)) for t in cev for k, st in cev[t].items()
                                         if k[1] == rel) for o in OR} for rel in A.RELS}
    R["build_red_clean"] = {o: sum(any(flag(o, st, cals[t][k[1]], **kw(o)) for k, st in cev[t].items()) for t in cev)
                            for o in OR} | {"n_builds": len(cev)}
    acl = {t: A.eval_flags(cruns[t], A.calib_and_eval(cruns[t], split)[0], split) for t in cruns}
    R["build_red_clean_analyze"] = {o: sum(any(v[o] for v in acl[t].values()) for t in acl) for o in A.ORACLES}
    # per-build flag counts for the margin oracle
    R["clean_build_margin_flags"] = {t: sum(flag("margin", st, cals[t][k[1]]) for k, st in cev[t].items()) for t in cev}

    # --- flip identity on clean flips ---
    fl = [st for t in cev for st in cev[t].values() if not st["failed"] and st["d"] is not None]
    R["clean_flips"] = {"n": len(fl), "both_listed": sum(s["both_listed"] for s in fl),
                        "topk_ok": sum(s["topk_ok"] for s in fl)}

    # --- mutants ---
    mruns = oracle.load_runs(sorted(glob.glob(f"{rd}/mutants/*.jsonl")))
    base = {t: {k: {o: flag(o, st, cals[t][k[1]], **kw(o)) for o in OR} for k, st in cev[t].items()} for t in cev}
    rows, mflips, detpid = [], [], {o: defaultdict(lambda: defaultdict(int)) for o in OR}
    for tag in sorted(mruns):
        _, eng, mut, model, q = tag.split("/")
        ctag = f"{eng}/{model}/{q}"
        cls = "control" if A.MUT_CLASS[mut][0] == "control" else "real"
        row = {"engine": eng, "mutant": mut, "model": model, "class": cls}
        sts = {(p, r): st for p, r, st in pairs_ext(mruns[tag]) if split.get(p) != "calib" and r in cals[ctag]}
        for o in OR:
            diff = [k for k, st in sts.items() if flag(o, st, cals[ctag][k[1]], **kw(o)) and not base[ctag].get(k, {}).get(o, False)]
            row[f"diff_{o}"] = len(diff)
            row[f"killed_{o}"] = int(len(diff) >= 1)
            row[f"killed2_{o}"] = int(len(diff) >= 2)
            for p, _ in diff:
                detpid[o][f"{eng}/{cls}"][p] += 1
        for k, st in sts.items():
            if not st["failed"] and st["d"] is not None and not base[ctag].get(k, {}).get("exact") \
                    and cals[ctag][k[1]]["eps"] > 0:
                mflips.append(st)
        rows.append(row)
    R["mutant_rows"] = rows
    summ = {}
    for g in ("mlx/real", "llamacpp/real", "mlx/control", "llamacpp/control"):
        rs = [r for r in rows if f"{r['engine']}/{r['class']}" == g]
        summ[g] = {"n": len(rs), **{o: sum(r[f"killed_{o}"] for r in rs) for o in OR},
                   **{f"{o}_k2": sum(r[f"killed2_{o}"] for r in rs) for o in OR},
                   **{f"det_{o}": sum(r[f"diff_{o}"] for r in rs) for o in OR}}
    R["mutant_summary"] = summ
    eq = [r for r in rows if (r["engine"], r["mutant"], r["model"]) in EQUIV_OR_UNEXEC]
    R["equiv_or_unexecuted_kills"] = {o: sum(r[f"killed_{o}"] for r in eq) for o in OR} | {"n": len(eq)}
    un = [r for r in rows if (r["engine"], r["mutant"], r["model"]) in UNEXECUTED]
    R["replicate_builds"] = {o: [r[f"diff_{o}"] for r in un] for o in OR} | {"rows": [f"{r['engine']}/{r['mutant']}/{r['model']}" for r in un]}
    R["mutant_new_flips"] = {"n": len(mflips), "both_listed": sum(s["both_listed"] for s in mflips),
                             "topk_ok": sum(s["topk_ok"] for s in mflips)}

    # --- operating curves: clean FA vs real kills / detections / control kills -----------------
    msts = {}
    for tag in mruns:
        ctag = "/".join(tag.split("/")[i] for i in (1, 3, 4))
        msts[tag] = (ctag, {(p, r): st for p, r, st in pairs_ext(mruns[tag]) if split.get(p) != "calib" and r in cals[ctag]})

    def curve_point(o, **k):
        fa = sum(flag(o, st, cals[t][key[1]], **k) for t in cev for key, st in cev[t].items())
        out = {"fa": fa, "real_kills": 0, "real_kills2": 0, "real_det": 0, "control_kills": 0}
        for tag, (ctag, sts) in msts.items():
            mut = tag.split("/")[2]
            n = sum(1 for key, st in sts.items() if flag(o, st, cals[ctag][key[1]], **k)
                    and not (key in cev[ctag] and flag(o, cev[ctag][key], cals[ctag][key[1]], **k)))
            if A.MUT_CLASS[mut][0] == "control":
                out["control_kills"] += n >= 1
            else:
                out["real_kills"] += n >= 1; out["real_kills2"] += n >= 2; out["real_det"] += n
        return out
    cur = {"margin": {}, "head": {}, "gtol": {}, "textsim_matched": {}}
    for kap in (1.0, 1.25, 1.5, 2.0, 3.0):
        cur["margin"][kap] = curve_point("margin", kscale=kap / 1.5)
        cur["head"][kap] = curve_point("head", kscale=kap / 1.5)
    for tau in (0.25, 0.5, 1.0, 1.5, 2.125, 3.0, 4.0):
        cur["gtol"][tau] = curve_point("gtol", tau=tau)
    for thr in (0.1, 0.15, 0.2, 0.234375, 0.3, 0.4, 0.5):
        cur["textsim_matched"][thr] = curve_point("textsim_matched", sim_thr=thr)
    cur["topk"] = {"-": curve_point("topk")}
    R["operating_curves"] = cur
    print(json.dumps(cur, indent=0))
    real = [r for r in rows if r["class"] == "real"]
    R["sign_tests"] = {}
    for o in ("textsim_matched", "topk", "exact", "gtol", "head"):
        b = sum(r["killed_margin"] and not r[f"killed_{o}"] for r in real)
        c = sum(r[f"killed_{o}"] and not r["killed_margin"] for r in real)
        R["sign_tests"][o] = {"margin_only": b, "other_only": c, "p_two_sided": round(sign_test(b, c), 4)}
    # paired bootstrap over prompts of (margin - other) detections on real mutants
    # resample only the evaluation prompts that were actually run (present in the clean records)
    pids = sorted({p for t in cev for (p, _r) in cev[t]})
    R["det_diff_boot_n_prompts"] = len(pids)
    rng = random.Random(4101)
    R["det_diff_boot"] = {}
    for g in ("mlx/real", "llamacpp/real"):
        for o in ("textsim_matched", "topk", "exact", "gtol"):
            dm, do = detpid["margin"][g], detpid[o][g]
            obs = sum(dm.values()) - sum(do.values())
            bs = []
            for _ in range(2000):
                s = 0
                for _ in pids:
                    p = pids[rng.randrange(len(pids))]
                    s += dm.get(p, 0) - do.get(p, 0)
                bs.append(s)
            bs.sort()
            R["det_diff_boot"][f"{g}/margin-{o}"] = {"diff": obs, "lo": bs[50], "hi": bs[1949]}

    # --- replays under the new oracles (eps from the reference tree, as in analyze.py hist) ---
    hruns = oracle.load_runs(sorted(glob.glob(f"{rd}/hist/*.jsonl")))
    hrows = []
    for tag in sorted(hruns):
        _, bug, tree, model, q = tag.split("/")
        rel, ref = A.HIST[bug]
        cal = calib(hruns[f"hist/{bug}/{ref}/{model}/{q}"], split)
        sts = [(p, st) for p, r, st in pairs_ext(hruns[tag]) if r == rel and split.get(p) != "calib"]
        row = {"bug": bug, "tree": tree, "model": model, "quant": q, "n": len(sts)}
        for o in OR:
            row[o] = sum(flag(o, st, cal[rel], **kw(o)) for _, st in sts)
            row[o + "_odd"] = sum(flag(o, st, cal[rel], **kw(o)) for p, st in sts if p % 2 == 1)
            row[o + "_even"] = sum(flag(o, st, cal[rel], **kw(o)) for p, st in sts if p % 2 == 0)
        # A5: even-pid prompts flagged on both the bug tree and the fix commit (non-crashing runs)
        hrows.append(row)
    R["hist_rows"] = hrows
    hc = []
    for tag in sorted(hruns):
        _, bug, tree, model, q = tag.split("/")
        rel = A.HIST[bug][0]
        eng = "llamacpp" if bug.startswith("B") else "mlx"
        ctag = f"{eng}/{model}/{q}"
        if ctag not in cals or rel not in cals[ctag]:
            continue
        sts = [(p, st) for p, r, st in pairs_ext(hruns[tag]) if r == rel and split.get(p) != "calib"]
        hc.append({"bug": bug, "tree": tree, "model": model, "quant": q, "eps_clean": round(cals[ctag][rel]["eps"], 4),
                   **{o: sum(flag(o, st, cals[ctag][rel], **kw(o)) for _, st in sts) for o in ("margin", "head")},
                   "margin_odd": sum(flag("margin", st, cals[ctag][rel]) for p, st in sts if p % 2 == 1)})
    R["hist_clean_eps"] = hc
    a5 = {}
    for model in sorted({k.split("/")[3] for k in hruns if k.startswith("hist/A5/")}):
        for q in ("q4", "q8"):
            cal = calib(hruns[f"hist/A5/rel/{model}/{q}"], split)
            fb = {p for p, r, st in pairs_ext(hruns[f"hist/A5/bug/{model}/{q}"]) if r == "batch" and split.get(p) != "calib" and p % 2 == 0 and flag("margin", st, cal["batch"])}
            ff = {p for p, r, st in pairs_ext(hruns[f"hist/A5/fix/{model}/{q}"]) if r == "batch" and split.get(p) != "calib" and p % 2 == 0 and not st["failed"] and flag("margin", st, cal["batch"])}
            a5[f"{model}/{q}"] = {"even_bug": len(fb), "even_fix": len(ff), "even_both": len(fb & ff)}
    R["a5_even"] = a5

    # --- bfloat16 resolution over all MLX clean files ---
    tot = mult = 0
    for f in glob.glob(f"{rd}/clean/mlx_*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            for row in r.get("top_lp", []):
                for v in row:
                    if -16 < v < -8:
                        tot += 1; mult += abs(v * 16 - round(v * 16)) < 1e-6
    R["mlx_bf16_check"] = {"values": tot, "multiple_of_1_16": mult}
    tot = mult = 0
    for f in glob.glob(f"{rd}/clean/llamacpp_*.jsonl"):
        for line in open(f):
            r = json.loads(line)
            for row in r.get("top_lp", []):
                for v in row:
                    if -16 < v < -8:
                        tot += 1; mult += abs(v * 16 - round(v * 16)) < 1e-6
    R["llamacpp_bf16_check"] = {"values": tot, "multiple_of_1_16": mult}
    secs = 0.0
    for f in glob.glob(f"{rd}/*/*.jsonl"):
        for line in open(f):
            secs += json.loads(line).get("seconds") or 0.0
    R["summed_run_seconds"] = round(secs)
    # head-only bounds (MLX) vs full bounds
    R["eps_head_vs_full"] = {t: {r: [round(c["eps"], 4), round(c["eps_head"], 4)] for r, c in cals[t].items()} for t in cals}

    os.makedirs(f"{rd}/summary", exist_ok=True)
    json.dump(R, open(f"{rd}/summary/r1_extra.json", "w"), indent=1)
    print(json.dumps({k: R[k] for k in ("gtol_tau", "build_red_clean", "clean_flips", "mutant_summary",
                                        "equiv_or_unexecuted_kills", "replicate_builds", "mutant_new_flips",
                                        "sign_tests", "det_diff_boot", "a5_even", "mlx_bf16_check",
                                        "llamacpp_bf16_check", "summed_run_seconds", "hist_clean_eps")}, indent=1))
    print({o: (fa[o]["flagged"], fa[o]["rate"], fa[o]["lo"], fa[o]["hi"]) for o in OR})


if __name__ == "__main__":
    main()
