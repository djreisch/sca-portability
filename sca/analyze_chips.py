"""Summarise results/chips.json (13-chip study) -> printed tables + results/chips_summary.json.
N = mean over 8 bytes of N_GE=1 (failed byte = 2000 cap), then mean over 3 seeds."""
import json, os
import numpy as np

import paths

RES = paths.RESULTS
CAP, SEEDS = 2000, (0, 1, 2)
CHIP = {1: "avr", 2: "avr2", 3: "avr3", **{n: f"avr{n}" for n in range(4, 14)}}
E, S = [1, 2, 4, 5, 6, 7, 8], [3, 9, 10, 11, 12, 13]

d = json.load(open(os.path.join(RES, "chips.json")))
cfg = d["_configs"]


def cell(c, name, chip):
    """(mean N over seeds, failed bytes over seeds) for model `name` attacking `chip`."""
    v, f = [], 0
    for s in SEEDS:
        r = d.get(f"{c}/{name}/mlp/s{s}")
        if r is None:
            continue
        n = r[f"{c}@{CHIP[chip]}"]["n_ge1"]
        v.append(np.mean([CAP if x is None else x for x in n])); f += sum(x is None for x in n)
    return (float(np.mean(v)), f) if v else (None, 0)


out = {}
for c in ("speck", "simon"):
    print(f"\n===== {c.upper()}  13x13 (rows: trained on, cols: attacked; N_bar, '*' = some byte failed)")
    print("     " + "".join(f"{t:>6d}" for t in CHIP))
    M = np.zeros((13, 13)); F = np.zeros((13, 13), int)
    for i, a in enumerate(CHIP):
        row = []
        for j, b in enumerate(CHIP):
            m, f = cell(c, f"single_{a}", b); M[i, j], F[i, j] = m, f
            row.append(f"{m:5.0f}{'*' if f else ' '}")
        print(f"{a:>4d} " + "".join(row))
    diag = np.diag(M)
    off = lambda rows, cols: [M[i - 1, j - 1] for i in rows for j in cols if i != j]
    grp = {"diag": float(np.median(diag)),
           "E->E": float(np.median(off(E, E))), "S->S": float(np.median(off(S, S))),
           "E->S": float(np.median(off(E, S))), "S->E": float(np.median(off(S, E))),
           "->3 (from others)": float(np.median([M[i - 1, 2] for i in CHIP if i != 3])),
           "3-> (to others)": float(np.median([M[2, j - 1] for j in CHIP if j != 3])),
           "S\\3 -> S\\3": float(np.median(off([9, 10, 11, 12, 13], [9, 10, 11, 12, 13]))),
           "E -> S\\3": float(np.median(off(E, [9, 10, 11, 12, 13]))),
           "S\\3 -> E": float(np.median(off([9, 10, 11, 12, 13], E)))}
    print("median N by block:", {k: round(v) for k, v in grp.items()})

    # diversity: N on held-out chips (not in training set), pool = all but #3; plus #3 separately
    print("\nk-chip models (10k total): median N over held-out chips of the pool, and on chip #3")
    div = {}
    for k in (1, 2, 4, 8):
        names = [f"single_{n}" for n in CHIP if n != 3] if k == 1 else [f"k{k}_r{r}" for r in range(4)]
        held, on3, fl = [], [], 0
        for nm in names:
            tr = cfg[nm]
            for b in CHIP:
                if b in tr:
                    continue
                m, f = cell(c, nm, b)
                (on3 if b == 3 else held).append(m)
                if b != 3:
                    fl += f
        div[k] = dict(held_median=float(np.median(held)), held_mean=float(np.mean(held)),
                      held_max=float(np.max(held)), chip3_median=float(np.median(on3)), n=len(held), fail_bytes=fl)
        print(f"  k={k}: held-out median {np.median(held):6.0f} mean {np.mean(held):6.0f} max {np.max(held):6.0f}"
              f"  (n={len(held)}, failed bytes {fl})   chip#3 median {np.median(on3):6.0f}")
    print("\nper-subset (k>1): chips -> held-out mean / chip3")
    for k in (2, 4, 8):
        for r in range(4):
            nm = f"k{k}_r{r}"; tr = cfg[nm]
            h = [cell(c, nm, b)[0] for b in CHIP if b not in tr and b != 3]
            print(f"  {nm}: {tr}  held-out mean {np.mean(h):6.0f} max {np.max(h):6.0f}  #3 {cell(c, nm, 3)[0]:6.0f}")

    print("\ngroup models: N on each chip")
    gm = {}
    for g in ("groupE", "groupS", "groupES"):
        vals = {b: cell(c, g, b) for b in CHIP}
        gm[g] = {b: v[0] for b, v in vals.items()}
        print(f"  {g:8s} " + " ".join(f"{b}:{v[0]:.0f}{'*' if v[1] else ''}" for b, v in vals.items()))
    out[c] = dict(matrix=M.tolist(), fails=F.tolist(), blocks=grp, diversity=div, groups=gm)

json.dump(out, open(os.path.join(RES, "chips_summary.json"), "w"), indent=1)
