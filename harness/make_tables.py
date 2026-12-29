"""LaTeX rows for the paper's result tables, from summary/paper_numbers.json.

  make_tables.py <results_dir>     prints the rows; they are pasted into body.tex verbatim.
"""
import json, sys
from collections import defaultdict

R = json.load(open(f"{sys.argv[1]}/summary/paper_numbers.json"))
O = ["exact", "textsim", "fixedtol", "textsim_matched", "margin"]
pct = lambda x: f"{100 * x:.1f}"


def fa_cell(d):
    return f"{d['flagged']} ({pct(d['rate'])})"


print("% Table: clean false alarms by relation (pairs flagged, % of n)")
for rel in ["rep", "batch", "prefix", "chunk", "spec", "cont", "backend"]:
    d = R["fa_by_relation"][rel]
    n = d["margin"]["n"]
    print(f"{rel} & {n} & " + " & ".join(fa_cell(d[o]) for o in O) + r" \\")
d = R["fa_overall"]
print(f"All & {d['margin']['n']} & " + " & ".join(fa_cell(d[o]) for o in O) + r" \\")
print("% 95% CI (prompt bootstrap): " + "; ".join(f"{o} [{pct(d[o]['lo'])}, {pct(d[o]['hi'])}]" for o in O))
for e in ("mlx", "llamacpp"):
    x = R["fa_by_engine"][e]
    print(f"% {e}: " + "; ".join(f"{o} {x[o]['flagged']}/{x[o]['n']} = {pct(x[o]['rate'])} [{pct(x[o]['lo'])}, {pct(x[o]['hi'])}]" for o in O))

print("\n% Table: mutants (models killed out of 2; pairs detected beyond the clean build, summed over models)")
rows = defaultdict(list)
for r in R["mutant_rows"]:
    rows[(r["engine"], r["mutant"], r["class"])].append(r)
tot = defaultdict(lambda: defaultdict(int))
for (eng, mut, cls), rs in sorted(rows.items(), key=lambda x: (x[0][0] != "mlx", x[0][1])):
    k = {o: sum(r[f"killed_{o}"] for r in rs) for o in O}
    dd = {o: sum(r[f"diff_{o}"] for r in rs) for o in O}
    fail = sum(r["n_failed"] for r in rs)
    grp = "control" if cls == "control" else "real"
    for o in O:
        tot[(eng, grp)][o] += dd[o]
    mid = mut.split("_")[0]
    print(f"{mid} & {cls} & {fail} & " + " & ".join(f"{k[o]}" for o in O) + " & "
          + " & ".join(f"{dd[o]}" for o in ("exact", "textsim_matched", "margin")) + r" \\")
for (eng, grp), v in sorted(tot.items()):
    print(f"% total detections {eng}/{grp}: " + ", ".join(f"{o}={v[o]}" for o in O))
print("% kills: " + json.dumps(R["mutant_summary"]))

print("\n% Table: replays (ranges over configurations)")
g = defaultdict(list)
for h in R["hist_rows"]:
    if h["relation"] != "rep":
        g[(h["bug"], h["tree"])].append(h)
rng = lambda xs: f"{min(xs)}" if min(xs) == max(xs) else f"{min(xs)}--{max(xs)}"
for (bug, tree), hs in sorted(g.items()):
    print(f"{bug} & {tree} & {len(hs)} & {hs[0]['relation']} & {rng([h['failed'] for h in hs])} & "
          + " & ".join(rng([h[o] for h in hs]) for o in ("exact", "textsim", "fixedtol", "margin")) + r" \\")
print("% A1/A5 odd-pid margin: " + str([(h['bug'], h['tree'], h['model'][:6], h['quant'], h['odd_pid_margin'])
                                       for h in R["hist_rows"] if h['bug'] in ('A5',) and h['relation'] != 'rep']))
print("% rep detections in replays: " + str([(h['bug'], h['tree'], h['margin']) for h in R['hist_rows'] if h['relation'] == 'rep']))


# --- revision-1 tables (need summary/r1_extra.json from r1_analysis.py) ------------------------
import os  # noqa: E402
if os.path.exists(f"{sys.argv[1]}/summary/r1_extra.json"):
    X = json.load(open(f"{sys.argv[1]}/summary/r1_extra.json"))
    O2 = ["exact", "textsim", "fixedtol", "textsim_matched", "topk", "gtol", "margin"]
    print("\n% R1 Table 2: clean false alarms (pairs flagged) incl. top-k and global tau")
    for rel in ["rep", "batch", "prefix", "chunk", "spec", "cont", "backend"]:
        d, x = R["fa_by_relation"][rel], X["fa_by_relation"][rel]
        cell = lambda o: d[o]["flagged"] if o in d else x[o]
        print(f"{rel} & {d['margin']['n']} & " + " & ".join(str(cell(o)) for o in O2) + r" \\")
    d, x = R["fa_overall"], X["fa_overall"]
    get = lambda o: d[o] if o in d else x[o]
    print("All & 6240 & " + " & ".join(str(get(o)["flagged"]) for o in O2) + r" \\")
    print(r"\% & & " + " & ".join(pct(get(o)["rate"]) if get(o)["rate"] >= 0.001 else f"{100 * get(o)['rate']:.2f}" for o in O2) + r" \\")
    print(r"95\% CI & & " + " & ".join(f"{pct(get(o)['lo'])}--{pct(get(o)['hi'])}" for o in O2) + r" \\")
    print("% build-level red clean configs: " + json.dumps(X["build_red_clean"]))

    print("\n% R1 Table 3: kills (of 2) E Tm K tau M; detections E Tm K tau M")
    O3 = ["exact", "textsim_matched", "topk", "gtol", "margin"]
    fails = defaultdict(int)
    for r in R["mutant_rows"]:
        fails[(r["engine"], r["mutant"])] += r["n_failed"]
    rows = defaultdict(list)
    for r in X["mutant_rows"]:
        rows[(r["engine"], r["mutant"])].append(r)
    for (eng, mut), rs in sorted(rows.items(), key=lambda x: (x[0][0] != "mlx", x[0][1])):
        print(f"{mut.split('_')[0]} & {fails[(eng, mut)]} & " + " & ".join(str(sum(r[f'killed_{o}'] for r in rs)) for o in O3)
              + " & " + " & ".join(str(sum(r[f'diff_{o}'] for r in rs)) for o in O3) + r" \\")
    print("% summary: " + json.dumps(X["mutant_summary"]))

    print("\n% R1 Table 4: replays Fail, Exact, Text sim. (calibrated), Top-k, tau, Margin")
    g = defaultdict(list)
    for h in R["hist_rows"]:
        if h["relation"] != "rep":
            g[(h["bug"], h["tree"])].append(h)
    g2 = defaultdict(list)
    for h in X["hist_rows"]:
        g2[(h["bug"], h["tree"])].append(h)
    for (bug, tree), hs in sorted(g.items()):
        xs = g2[(bug, tree)]
        print(f"{bug} & {tree} & {len(hs)} & {rng([h['failed'] for h in hs])} & {rng([h['exact'] for h in hs])} & "
              f"{rng([h['textsim'] for h in hs])} & " + " & ".join(rng([h[o] for h in xs]) for o in ("topk", "gtol", "margin")) + r" \\")
    print("% odd-pid (late join) flags: " + str([(h["bug"], h["tree"], h["model"][:6], h["quant"], h["topk_odd"], h["gtol_odd"], h["margin_odd"]) for h in X["hist_rows"] if h["bug"] == "A5"]))
