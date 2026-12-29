"""Test oracles for metamorphic relations over greedy inference runs.

A *pair* is a source run S and a follow-up run F of the same prompt (records written by
run_mlx.py / run_llamacpp.py). Each run has, per generated position i: the chosen token,
its log-probability and the top-K (id, log-probability) list.

Positions 0..d share the same context, where d is the first position whose tokens differ
(d = T-1 when the runs agree everywhere), so their log-probabilities are comparable.

  Delta_i  = max |lp_S(t) - lp_F(t)| over tokens t listed in both top-K lists at i
  gap_S(d) = lp_S(s_d) - lp_S(f_d): how far the follow-up's token f_d trailed the source's
             token s_d in the source run (if f_d is not in S's top-K, the smallest listed
             log-probability bounds it)

Oracles (each returns True for "defect"):
  exact    any token differs, or a run failed
  textsim  token-level ROUGE-L F1 below a threshold calibrated on clean runs (the minimum
           similarity observed in calibration)
  fixedtol exact, plus any Delta_i (i < d) above a fixed tolerance (default 0.01 nats)
  margin   (ours) any Delta_i (i <= d) above eps_r, or a flip with gap_S(d) > 2 * eps_r, where
           eps_r = kappa * (largest Delta seen on clean calibration pairs of relation r).
           Two log-probabilities that each move by at most eps can swap order only if they
           were within 2 * eps of each other, so the flip threshold follows from eps_r.
A run that failed (exception, wrong length, NaN log-probabilities) is a defect under every
oracle.
"""
import json
from collections import defaultdict


def first_div(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None


def _lp_map(ids, lps):
    return dict(zip(ids, lps))


def pair_stats(S, F):
    """Per-pair quantities used by every oracle."""
    T = len(S["tokens"])
    if F.get("error") or len(F["tokens"]) != T or S.get("error"):
        return {"failed": True}
    if any(x != x for x in F["chosen_lp"]) or any(x != x for x in S["chosen_lp"]):
        return {"failed": True}  # NaN log-probabilities: a numerical failure
    d = first_div(S["tokens"], F["tokens"])
    last = d if d is not None else T - 1
    deltas = []
    for i in range(last + 1):
        ms = _lp_map(S["top_ids"][i], S["top_lp"][i])
        mf = _lp_map(F["top_ids"][i], F["top_lp"][i])
        ms.setdefault(S["tokens"][i], S["chosen_lp"][i])
        mf.setdefault(F["tokens"][i], F["chosen_lp"][i])
        common = set(ms) & set(mf)
        deltas.append(max(abs(ms[t] - mf[t]) for t in common) if common else 0.0)
    gap = None
    if d is not None:
        ms = _lp_map(S["top_ids"][d], S["top_lp"][d])
        s_lp = S["chosen_lp"][d]
        f_tok = F["tokens"][d]
        f_lp = ms.get(f_tok, min(S["top_lp"][d]) if S["top_lp"][d] else s_lp)
        gap = s_lp - f_lp
    return {"failed": False, "d": d, "deltas": deltas, "gap": gap,
            "sim": rouge_l(S["tokens"], F["tokens"])}


def rouge_l(a, b):
    if not a and not b:
        return 1.0
    n, m = len(a), len(b)
    prev = [0] * (m + 1)
    for i in range(n):
        cur = [0] * (m + 1)
        for j in range(m):
            cur[j + 1] = prev[j] + 1 if a[i] == b[j] else max(prev[j + 1], cur[j])
        prev = cur
    l = prev[m]
    if l == 0:
        return 0.0
    p, r = l / m, l / n
    return 2 * p * r / (p + r)


def calibrate(stats_by_rel, kappa=1.5):
    """stats_by_rel: relation -> list of pair_stats from clean calibration pairs."""
    cal = {}
    for rel, sts in stats_by_rel.items():
        ok = [s for s in sts if not s["failed"]]
        dmax = max((max(s["deltas"]) for s in ok if s["deltas"]), default=0.0)
        smin = min((s["sim"] for s in ok), default=1.0)
        cal[rel] = {"delta_max": dmax, "eps": kappa * dmax, "kappa": kappa, "sim_min": smin,
                    "n_pairs": len(ok), "n_flips": sum(s["d"] is not None for s in ok),
                    "n_failed": len(sts) - len(ok)}
    return cal


def verdicts(st, cal_rel, fixed_tol=0.01, eps_floor=1e-6):
    if st["failed"]:
        return {"exact": True, "textsim": True, "fixedtol": True, "margin": True,
                "margin_reason": "failed"}
    d, deltas, gap = st["d"], st["deltas"], st["gap"]
    exact = d is not None
    textsim = st["sim"] < cal_rel["sim_min"]
    pre = deltas[:d] if d is not None else deltas
    fixedtol = exact or (max(pre, default=0.0) > fixed_tol)
    eps = max(cal_rel["eps"], eps_floor)
    reason = None
    if max(deltas, default=0.0) > eps:
        reason = "envelope"
    elif d is not None and gap is not None and gap > 2 * eps:
        reason = "confident_flip"
    return {"exact": exact, "textsim": textsim, "fixedtol": fixedtol,
            "margin": reason is not None, "margin_reason": reason}


def load_runs(paths):
    runs = defaultdict(dict)  # (tag-without-device) -> {(pid, relation): rec}
    for p in paths:
        for line in open(p):
            r = json.loads(line)
            rel = r["relation"]
            if r.get("device") == "cpu" and rel == "src":
                rel = "backend"
            key = r["tag"].replace("/cpu", "")
            runs[key][(r["pid"], rel)] = r
    return runs
