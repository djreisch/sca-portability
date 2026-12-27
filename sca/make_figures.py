"""Paper figures, LaTeX tables and a plain-text summary from studies/speck-simon/results/*.json (run_study.py).

  python make_figures.py            # summary + figures + tables
  python make_figures.py summary    # just print the numbers

Per run, a key byte's cost is N_GE=1 (attack traces until its mean rank stays at 1; bytes not recovered
within 2,000 traces count as 2,000 and are flagged). A run's score N-bar is the mean over the 8 bytes;
tables report mean +- std of N-bar over the 3 seeds, and how many of the 3x8 byte attacks failed.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import paths

RES, OUT = paths.RESULTS, paths.PAPER
FIG, TAB = os.path.join(OUT, "figures"), os.path.join(OUT, "tables")

CAP = 2000
SEEDS = (0, 1, 2)
# fixed categorical order (validated: blue, orange, aqua, yellow pass CVD all-pairs). GRU and GP-CNN never share
# a figure, so they share slot 4. Every series also gets its own marker (secondary encoding for print / CVD).
COL = {"mlp": "#2a78d6", "cnn": "#eb6834", "zaid": "#1baf7a", "zaidds": "#1baf7a", "gru": "#eda100",
       "gpcnn": "#eda100", "gpcnn_d5": "#eda100", "cpa": "#52514e"}
MRK = {"mlp": "o", "cnn": "s", "zaid": "^", "zaidds": "^", "gru": "D", "gpcnn": "D", "gpcnn_d5": "D", "cpa": "x"}
SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
NAME = {"mlp": "MLP", "cnn": "CNN", "zaid": "Zaid-CNN", "zaidds": "Zaid-CNN (desync)", "gru": "GRU",
        "gpcnn": "GP-CNN", "cpa": "CPA"}
CIPH = {"speck": "SPECK32/64", "simon": "SIMON32/64"}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": "#888",
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.4,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
                     "legend.frameon": False, "legend.fontsize": 6.5, "savefig.bbox": "tight"})

_cache = {}


def J(stage):
    if stage not in _cache:
        _cache[stage] = json.load(open(os.path.join(RES, stage + ".json")))
    return _cache[stage]


# ---------------------------------------------------------------- aggregation
def nbar(n_ge1):
    return float(np.mean([CAP if x is None else x for x in n_ge1]))


def fails(n_ge1):
    return sum(x is None for x in n_ge1)


def entry(r, tag=None):
    """The summarize() dict of a result: r[tag] for DL runs, r itself for CPA / zero-shot."""
    return r if tag is None or "n_ge1" in r else r[tag]


def agg(stage, pattern, tag=None, seeds=SEEDS):
    """pattern contains {s}; returns dict(mean, std, fail, n, vals, entries) over the seeds present."""
    res = J(stage)
    rs = [res[pattern.format(s=s)] for s in seeds if pattern.format(s=s) in res]
    es = [entry(r, tag) for r in rs if tag is None or "n_ge1" in r or tag in r]     # skip runs lacking this set
    if not es:
        return None
    v = np.array([nbar(e["n_ge1"]) for e in es])
    return dict(mean=v.mean(), std=v.std(ddof=1) if len(v) > 1 else 0.0, fail=sum(fails(e["n_ge1"]) for e in es),
                n=len(es) * 8, vals=v, entries=es)


def fmt(a, tex=False):
    if a is None:
        return "--"
    pm = r"$\pm$" if tex else "+-"
    s = f"{a['mean']:.0f}" + (f"{pm}{a['std']:.0f}" if len(a["vals"]) > 1 else "")   # no +-0 for one CPA run
    if a["fail"]:
        s += (rf"$^{{{a['fail']}}}$" if tex else f" [{a['fail']}/{a['n']} fail]")
    return s


def cpa_main(c):
    """Main-stage CPA is one deterministic run (shuffled subsets), stored without a seed suffix."""
    return _cpa1("main", f"{c}/cpa")


# AVR cross-device stage: attack sets (chips 1-3, plus re-seated controls) and profiling sets
AVR_ATT = {"avr": "chip 1", "avr1b": "chip 1 re-seat A", "avr1c": "chip 1 re-seat B", "avr1d": "chip 1, soldered headers", "avr2": "chip 2",
           "avr2b": "chip 2 re-seated", "avr3": "chip 3", "avr3b": "chip 3 re-seated"}
AVR_CHIPS = {"avr": "chip 1", "avr2": "chip 2", "avr3": "chip 3"}          # one capture session per chip
AVR_TRAIN = {"avr1_30k": "chip 1", "avr2_30k": "chip 2", "avr3_30k": "chip 3",
             "mix_15k+15k": "chips 1+2", "mix13_15k+15k": "chips 1+3", "mix23_15k+15k": "chips 2+3",
             "mix123_10kx3": "chips 1+2+3", "cm0_30k": "Cortex-M0"}
AVR_HELDOUT = {"mix_15k+15k": "avr3", "mix13_15k+15k": "avr2", "mix23_15k+15k": "avr"}  # chip never profiled
AVR_ADAPT = {"": "avr2", "3": "avr3"}                                   # key suffix -> target chip
AVR_SHORT = {"avr": "1", "avr1b": "1A", "avr1c": "1B", "avr1d": "1C", "avr2": "2", "avr2b": "2A", "avr3": "3", "avr3b": "3A"}
AVR_SET_CHIP = {"avr": 1, "avr1b": 1, "avr1c": 1, "avr1d": 1, "avr2": 2, "avr2b": 2, "avr3": 3, "avr3b": 3}
AVR_TRAIN_CHIPS = {"avr1_30k": {1}, "avr2_30k": {2}, "avr3_30k": {3}, "mix_15k+15k": {1, 2},
                   "mix13_15k+15k": {1, 3}, "mix23_15k+15k": {2, 3}, "mix123_10kx3": {1, 2, 3}, "cm0_30k": set()}


def _cpa1(stage, key):
    """A single CPA run stored without a seed suffix (None if absent)."""
    e = J(stage).get(key)
    if e is None:
        return None
    return dict(mean=nbar(e["n_ge1"]), std=0.0, fail=fails(e["n_ge1"]), n=8, vals=np.array([nbar(e["n_ge1"])]),
                entries=[e])


def ge_curve(e, cpa=False):
    """(x, mean-rank-over-bytes) for one summarize()/cpa_run() entry."""
    g = np.array(e["ge_mean_curve"])
    x = np.array(e["n_list"]) if cpa else np.arange(1, len(g) + 1)
    return x, g


def mean_curve(a, cpa=False):
    xs, gs = zip(*[ge_curve(e, cpa) for e in a["entries"]])
    G = np.stack(gs)
    return xs[0], G.mean(0), G.min(0), G.max(0)


# ---------------------------------------------------------------- summary
def summary():
    P = print
    P("=== main (clean, 30k profiling; N-bar mean+-std over 3 seeds) ===")
    for c in CIPH:
        P(f"  {c:6s} CPA {fmt(cpa_main(c))}")
        for arch in ["mlp", "cnn", "zaid", "gru"]:
            for lab in ["hw", "id"]:
                a = agg("main", f"{c}/{arch}/{lab}/s{{s}}", c)
                r0 = J("main")[f"{c}/{arch}/{lab}/s0"]
                be = [J("main")[f"{c}/{arch}/{lab}/s{s}"]["best_epoch"] for s in SEEDS]
                P(f"  {c:6s} {arch:5s} {lab}  {fmt(a):24s} params={r0['params']:>9,}  best_ep={be}  "
                  f"seeds={np.round(a['vals']).astype(int).tolist()}")
    P("\n=== noise (HW labels) ===")
    for c in CIPH:
        for lv in (0.005, 0.01, 0.02):
            row = [f"cpa {fmt(agg('noise', f'{c}/{lv}/cpa/s{{s}}'))}"]
            row += [f"{arch} {fmt(agg('noise', f'{c}/{lv}/{arch}/s{{s}}', c))}" for arch in ["mlp", "cnn", "zaid"]]
            P(f"  {c:6s} sigma={lv:<6} " + " | ".join(row))
    P("\n=== desync (HW labels) ===")
    for c in CIPH:
        for d in (5, 10, 25):
            row = [f"cpa {fmt(agg('desync', f'{c}/{d}/cpa/s{{s}}'))}"]
            row += [f"{arch} {fmt(agg('desync', f'{c}/{d}/{arch}/s{{s}}', c))}"
                    for arch in ["mlp", "cnn", "zaidds", "gpcnn"]]
            P(f"  {c:6s} d={d:<3} " + " | ".join(row))
    P("\n=== transfer SPECK -> SIMON (HW) ===")
    for arch in ["cnn", "gpcnn"]:
        P(f"  {arch}: source(speck) {fmt(agg('transfer', f'{arch}/source/s{{s}}', 'speck'))}   "
          f"zero-shot(simon) {fmt(agg('transfer', f'{arch}/zeroshot/s{{s}}'))}")
        for n in (1000, 2000, 5000, 10000):
            row = [f"{m} {fmt(agg('transfer', f'{arch}/{m}/{n}/s{{s}}', 'simon'))}"
                   for m in ["scratch", "finetune", "headonly"]]
            P(f"    n={n:<6} " + " | ".join(row))
    P("\n=== joint SPECK+SIMON model vs single-cipher models (HW) ===")
    for arch in ["mlp", "cnn"]:
        for n in (2000, 5000, 30000):
            row = []
            for c in CIPH:
                row.append(f"{c}: joint {fmt(agg('joint', f'{arch}/{n}/joint/s{{s}}', c))} "
                           f"single {fmt(agg('joint', f'{arch}/{n}/{c}/s{{s}}', c))}")
            P(f"  {arch} n={n:<6} " + " || ".join(row))
    P("\n=== session (HW): train on ... , attack S1 (7 Nov) | S2 (16 Nov) ===")
    for c in CIPH:
        for name in ["s1_30k", "s2_30k", "mix_15k+15k", "mix_30k+30k", "s2_60k", "s2_100k", "mix_30k+100k"]:
            row = []
            for arch in ["mlp", "cnn", "zaid"]:
                k = f"{c}/{name}/{arch}/s{{s}}"
                row.append(f"{arch} {fmt(agg('session', k, c + '@cm0'))} | {fmt(agg('session', k, c + '@cm0s2'))}")
            P(f"  {c:6s} {name:13s} " + "  ||  ".join(row))
        for n in (500, 1000, 2000, 5000):
            row = [f"{arch} adapt {fmt(agg('session', f'{c}/adapt/{n}/{arch}/s{{s}}', c + '@cm0s2'))} "
                   f"scratch {fmt(agg('session', f'{c}/scratch/{n}/{arch}/s{{s}}', c + '@cm0s2'))}"
                   for arch in ["mlp", "cnn", "zaid"]]
            P(f"  {c:6s} S2 n={n:<5} " + "  ||  ".join(row))
    if os.path.exists(os.path.join(RES, "avr.json")):
        P("\n=== AVR cross-device (HW): train on ..., attack " + " | ".join(AVR_ATT.values()) + " ===")
        for c in CIPH:
            P(f"  {c:6s} CPA  " + " | ".join(fmt(_cpa1('avr', f'{c}/cpa@{a}')) for a in AVR_ATT))
            for name in AVR_TRAIN:
                for arch in ["mlp", "cnn", "zaid"]:
                    k = f"{c}/{name}/{arch}/s{{s}}"
                    P(f"  {c:6s} {name:12s} {arch:5s} " + " | ".join(fmt(agg('avr', k, f'{c}@{a}')) for a in AVR_ATT))
            for sfx, tgt in AVR_ADAPT.items():
                for n in (500, 1000, 2000, 5000):
                    row = [f"{arch} adapt {fmt(agg('avr', f'{c}/adapt{sfx}/{n}/{arch}/s{{s}}', f'{c}@{tgt}'))} "
                           f"scratch {fmt(agg('avr', f'{c}/scratch{sfx}/{n}/{arch}/s{{s}}', f'{c}@{tgt}'))}"
                           for arch in ["mlp", "cnn", "zaid"]]
                    P(f"  {c:6s} {AVR_CHIPS[tgt]} n={n:<5} " + "  ||  ".join(row))
    P("\n=== attribution: correlation of mean |grad| map with |CPA corr| (per head, mean over heads) ===")
    at = J("attrib")
    for c in CIPH:
        cp = np.array(at[f"{c}/cpa"])
        for arch in ["mlp", "cnn", "zaid"]:
            g = np.array(at[f"{c}/{arch}"])
            r = [np.corrcoef(g[t], cp[t])[0, 1] for t in range(8)]
            pk = [int(abs(np.argmax(g[t]) - np.argmax(cp[t]))) for t in range(8)]
            P(f"  {c:6s} {arch:5s} corr={np.mean(r):.2f} (min {np.min(r):.2f})  |peak offset| per head={pk}")


# ---------------------------------------------------------------- figures
def _save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200)
    plt.close(fig)


def _nax(ax, ylabel=True):
    ax.set_yscale("log")
    ax.set_ylim(40, 2600)
    ax.axhline(CAP, color="#bbb", lw=0.6, ls=":")
    ax.set_yticks([50, 100, 200, 500, 1000, 2000])
    ax.set_yticklabels(["50", "100", "200", "500", "1k", "2k"])
    ax.minorticks_off()
    if ylabel:
        ax.set_ylabel(r"$\bar N_{\mathrm{GE}=1}$ (attack traces)")


def _line(ax, xs, aggs, key, label, ls="-", color=None, marker=None, dx=1.0):
    xs = [x for x, a in zip(xs, aggs) if a]
    aggs = [a for a in aggs if a]
    m = np.array([a["mean"] for a in aggs]); s = np.array([a["std"] for a in aggs])
    ax.errorbar(np.array(xs) * dx, m, yerr=s, color=color or COL[key], marker=marker or MRK[key], ms=3.5,
                ls=ls, lw=1.2, capsize=1.5, elinewidth=0.7, label=label)


def fig_leakage():
    """CPA correlation per round at the true key. The only figure that needs the raw traces (data/)."""
    import common
    import cpa
    fig, axes = plt.subplots(2, 1, figsize=(3.3, 2.6), sharex=True)
    for ax, c in zip(axes, ["speck", "simon"]):
        A = common.load(c, "attack")
        X = A["traces"][:3000, :300]
        rks = common.round_keys(c, A["key"][:1])[0]
        u = common.u_bytes(c, A["pt"][:3000], np.tile(rks, (3000, 1)))
        kb = common.key_bytes(rks[None])[0]
        for r in range(4):
            corr = np.max([cpa.cpa_corr(X, u[:, 2 * r + b])[kb[2 * r + b]] for b in range(2)], axis=0)
            ax.plot(corr, lw=0.9, color=["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"][r], label=f"round {r+1}")
        ax.set_ylabel("correlation"); ax.set_title(CIPH[c], fontsize=8, loc="left"); ax.set_ylim(-0.45, 0.85); ax.set_xlim(0, 300)
    axes[1].set_xlabel("sample (1 sample / target clock cycle)")
    axes[1].legend(ncol=1, loc="upper right", fontsize=6)
    _save(fig, "leakage")


def fig_main():
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 1.9), sharey=True)
    archs = ["mlp", "cnn", "zaid", "gru"]
    for ax, c in zip(axes, CIPH):
        for i, arch in enumerate(archs):
            for j, lab in enumerate(["hw", "id"]):
                a = agg("main", f"{c}/{arch}/{lab}/s{{s}}", c)
                x = i + (j - 0.5) * 0.3
                ax.errorbar(x, a["mean"], yerr=a["std"], marker=MRK[arch], ms=5, color=COL[arch], capsize=2,
                            mfc=COL[arch] if lab == "hw" else "white", mew=1.1, ls="none")
                ax.scatter(x + 0.02 + 0.06 * np.arange(3) - 0.06, a["vals"], s=3, color="#777", zorder=3, lw=0)
        cp = cpa_main(c)
        ax.axhline(cp["mean"], color=COL["cpa"], ls="--", lw=0.9)
        ax.text(3.45, cp["mean"] * 1.07, "CPA", fontsize=6.5, color="#444", ha="right")
        ax.set_xticks(range(len(archs))); ax.set_xticklabels([NAME[a] for a in archs])
        ax.set_xlim(-0.5, 3.5); ax.set_title(CIPH[c], fontsize=8, loc="left"); ax.grid(axis="x", visible=False)
        _nax(ax, ylabel=(c == "speck"))
    from matplotlib.lines import Line2D
    axes[1].legend(handles=[Line2D([], [], marker="o", color="#555", ls="none", label="HW labels (9 classes)"),
                            Line2D([], [], marker="o", color="#555", mfc="white", ls="none",
                                   label="ID labels (256 classes)"),
                            Line2D([], [], marker=".", color="#777", ls="none", label="individual seeds")],
                   loc="lower right")
    _save(fig, "main")


def fig_perturb(stage, levels, archs, xlabel, fname, xfmt=str):
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 1.9), sharey=True)
    for ax, c in zip(axes, CIPH):
        _line(ax, levels, [agg(stage, f"{c}/{l}/cpa/s{{s}}") for l in levels], "cpa", "CPA", ls="--")
        for k, arch in enumerate(archs):
            _line(ax, levels, [agg(stage, f"{c}/{l}/{arch}/s{{s}}", c) for l in levels], arch, NAME[arch],
                  dx=1 + 0.03 * (k - 1.5))
        ax.set_xscale("log"); ax.set_xticks(levels); ax.set_xticklabels([xfmt(l) for l in levels]); ax.minorticks_off()
        ax.set_xlabel(xlabel); ax.set_title(CIPH[c], fontsize=8, loc="left"); _nax(ax, ylabel=(c == "speck"))
        ax.set_xticks(levels); ax.set_xticklabels([xfmt(l) for l in levels])
    axes[0].legend(loc="lower left", ncol=3)
    _save(fig, fname)


def fig_transfer():
    res = J("transfer")
    variants = [v for v in ["cnn", "gpcnn_d5"] if f"{v}/finetune/10000/s0" in res]
    sizes = [1000, 2000, 5000, 10000]
    fig, axes = plt.subplots(1, len(variants), figsize=(3.4 * len(variants), 1.9), sharey=True, squeeze=False)
    for ax, v in zip(axes[0], variants):
        for k, (m, lab, mk) in enumerate([("scratch", "from scratch", "o"), ("finetune", "fine-tune all", "s"),
                                          ("headonly", "fine-tune heads only", "^")]):
            _line(ax, sizes, [agg("transfer", f"{v}/{m}/{n}/s{{s}}", "simon") for n in sizes], "mlp", lab,
                  color=SLOT[k], marker=mk, dx=1 + 0.03 * (k - 1))
        ax.set_xscale("log"); ax.set_xticks(sizes); ax.set_xticklabels(["1k", "2k", "5k", "10k"]); ax.minorticks_off()
        ax.set_xlabel("SIMON profiling traces")
        ax.set_title(f"{NAME['gpcnn'] + ' (shift aug.)' if v == 'gpcnn_d5' else NAME[v]}: SPECK $\\to$ SIMON",
                     fontsize=8, loc="left")
        _nax(ax, ylabel=(v == variants[0]))
    axes[0][0].legend(loc="lower left")
    _save(fig, "transfer")


def fig_joint():
    sizes = [2000, 5000, 30000]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 1.9), sharey=True)
    for ax, c in zip(axes, CIPH):
        for arch in ["mlp", "cnn"]:
            _line(ax, sizes, [agg("joint", f"{arch}/{n}/{c}/s{{s}}", c) for n in sizes], arch,
                  f"{NAME[arch]}, single cipher", dx=0.97)
            _line(ax, sizes, [agg("joint", f"{arch}/{n}/joint/s{{s}}", c) for n in sizes], arch,
                  f"{NAME[arch]}, joint", ls="--", dx=1.03)
        ax.set_xscale("log"); ax.set_xticks(sizes); ax.set_xticklabels(["2k", "5k", "30k"]); ax.minorticks_off()
        ax.set_xlabel("profiling traces per cipher"); ax.set_title(CIPH[c], fontsize=8, loc="left")
        _nax(ax, ylabel=(c == "speck"))
    axes[1].legend(loc="lower left", ncol=2, fontsize=6)
    _save(fig, "joint")


def fig_adapt():
    sizes = [500, 1000, 2000, 5000]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 1.9), sharey=True)
    for ax, c in zip(axes, CIPH):
        for k, arch in enumerate(["mlp", "cnn", "zaid"]):
            _line(ax, sizes, [agg("session", f"{c}/scratch/{n}/{arch}/s{{s}}", c + "@cm0s2") for n in sizes], arch,
                  f"{NAME[arch]} scratch", ls=":", dx=1 + 0.03 * (k - 1))
            _line(ax, sizes, [agg("session", f"{c}/adapt/{n}/{arch}/s{{s}}", c + "@cm0s2") for n in sizes], arch,
                  f"{NAME[arch]} adapted", dx=1 + 0.03 * (k - 1))
        ref = agg("session", f"{c}/s2_30k/mlp/s{{s}}", c + "@cm0s2")
        ax.axhline(ref["mean"], color="#777", lw=0.8, ls="--")
        ax.text(470, ref["mean"] * 1.08, "MLP trained on 30k session-2 traces", fontsize=6, color="#444", ha="left")
        ax.set_xscale("log"); ax.set_xticks(sizes); ax.set_xticklabels(["500", "1k", "2k", "5k"]); ax.minorticks_off()
        ax.set_xlabel("session-2 profiling traces"); ax.set_title(CIPH[c], fontsize=8, loc="left")
        _nax(ax, ylabel=(c == "speck"))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(0.5, -0.1), fontsize=6.5, columnspacing=1.2)
    _save(fig, "adapt")


def _nax_avr(ax, lo, hi=CAP, ylabel=True):
    """Log axis for the AVR results (far fewer traces than the Cortex-M0); range fitted to [lo, hi]."""
    ax.set_yscale("log")
    lo_lim, hi_lim = lo * 0.75, (2600 if hi >= CAP * 0.9 else hi * 1.4)
    ticks = [t for t in (5, 10, 20, 50, 100, 200, 500, 1000, 2000) if lo_lim <= t <= hi_lim]
    ax.set_ylim(lo_lim, hi_lim)
    if hi_lim > CAP:
        ax.axhline(CAP, color="#bbb", lw=0.6, ls=":")
    ax.set_yticks(ticks); ax.set_yticklabels([f"{t // 1000}k" if t >= 1000 else str(t) for t in ticks])
    ax.minorticks_off()
    if ylabel:
        ax.set_ylabel(r"$\bar N_{\mathrm{GE}=1}$ (attack traces)")


def fig_avr(arch="mlp"):
    """Portability matrix: rows = profiling set, columns = attack set, colour/number = N-bar (one architecture).
    Outlined cells: the attacked chip is part of the profiling set."""
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle
    trains = [t for t in AVR_TRAIN if t != "cm0_30k"]
    atts = list(AVR_ATT)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.5), sharey=True, gridspec_kw={"wspace": 0.06})
    norm = LogNorm(10, CAP)
    for ax, c in zip(axes, CIPH):
        M = np.full((len(trains), len(atts)), np.nan)
        for i, t in enumerate(trains):
            for j, a in enumerate(atts):
                r = agg("avr", f"{c}/{t}/{arch}/s{{s}}", f"{c}@{a}")
                if r is None:
                    continue
                M[i, j] = r["mean"]
                txt = "fail" if r["fail"] == r["n"] else f"{r['mean']:.0f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.5,
                        color="white" if r["mean"] > 150 else "black")
                if AVR_SET_CHIP[a] in AVR_TRAIN_CHIPS[t]:
                    ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="black", lw=0.9))
        im = ax.imshow(M, cmap="YlOrRd", norm=norm, aspect="auto")
        ax.set_xticks(range(len(atts))); ax.set_xticklabels([AVR_SHORT[a] for a in atts], fontsize=7)
        ax.set_yticks(range(len(trains))); ax.set_yticklabels([AVR_TRAIN[t] for t in trains], fontsize=7)
        ax.tick_params(length=0); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("attack set (chip; A/B = re-seated)", fontsize=7)
        ax.set_title(f"{CIPH[c]}, {NAME[arch]}", fontsize=8, loc="left")
    axes[0].set_ylabel("profiling set", fontsize=7)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015)
    cb.set_ticks([10, 20, 50, 100, 200, 500, 1000, 2000]); cb.set_ticklabels(["10", "20", "50", "100", "200", "500", "1k", "2k"])
    cb.ax.tick_params(labelsize=6); cb.ax.minorticks_off()
    cb.set_label(r"$\bar N_{\mathrm{GE}=1}$", fontsize=7)
    _save(fig, "avr")


def fig_avr_adapt():
    sizes = [500, 1000, 2000, 5000]
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 3.4), sharey=True, sharex=True, gridspec_kw={"hspace": 0.35})
    lo = 1e9
    for row, (sfx, tgt) in enumerate(AVR_ADAPT.items()):
        for col, c in enumerate(CIPH):
            ax = axes[row, col]
            for k, arch in enumerate(["mlp", "cnn", "zaid"]):
                sc = [agg("avr", f"{c}/scratch{sfx}/{n}/{arch}/s{{s}}", f"{c}@{tgt}") for n in sizes]
                ad = [agg("avr", f"{c}/adapt{sfx}/{n}/{arch}/s{{s}}", f"{c}@{tgt}") for n in sizes]
                lo = min([lo] + [a["mean"] for a in sc + ad if a])
                _line(ax, sizes, sc, arch, f"{NAME[arch]} scratch", ls=":", dx=1 + 0.03 * (k - 1))
                _line(ax, sizes, ad, arch, f"{NAME[arch]} adapted", dx=1 + 0.03 * (k - 1))
            ref = agg("avr", f"{c}/avr1_30k/cnn/s{{s}}", f"{c}@{tgt}")
            if ref:
                ax.axhline(ref["mean"], color="#777", lw=0.8, ls="--")
                if ref["mean"] < CAP * 0.9:
                    ax.text(560, ref["mean"] / 1.12, "CNN, 30k chip-1 traces, not adapted", fontsize=6,
                            color="#444", ha="left", va="top")
            ax.set_xscale("log"); ax.set_xticks(sizes); ax.set_xticklabels(["500", "1k", "2k", "5k"])
            ax.minorticks_off()
            if row == 1:
                ax.set_xlabel("profiling traces from the target chip")
            ax.set_title(f"{CIPH[c]}, target {AVR_CHIPS[tgt]}", fontsize=8, loc="left")
    for row in range(2):
        for col in range(2):
            _nax_avr(axes[row, col], max(2, lo), ylabel=(col == 0))
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 0.01), fontsize=6.5, columnspacing=1.2)
    _save(fig, "avr_adapt")


def fig_attrib(heads=(0, 1)):
    at = J("attrib")
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 2.9), sharex=True, gridspec_kw={"hspace": 0.45})
    for row, c in enumerate(CIPH):
        cp = np.array(at[f"{c}/cpa"])
        for col, t in enumerate(heads):
            ax = axes[row, col]
            ref = cp[t] / cp[t].max()
            ax.fill_between(np.arange(len(ref)), ref, color="#ccc", lw=0, label="|CPA correlation|")
            for arch in ["mlp", "cnn", "zaid"]:
                g = np.array(at[f"{c}/{arch}"][t]); g = g / g.max()
                ax.plot(g, color=COL[arch], lw=0.9, label=f"{NAME[arch]} saliency")
            ax.set_xlim(30, 140); ax.set_ylim(0, 1.05); ax.set_yticks([0, 1])
            ax.set_title(f"{CIPH[c]}, round 1 key byte {t}", fontsize=7.5, loc="left")
            if row == 1:
                ax.set_xlabel("sample (1 per target clock cycle)")
    axes[0, 1].legend(loc="upper right", fontsize=6)
    fig.supylabel("normalised", fontsize=8, x=0.06)
    _save(fig, "attrib")


# ---------------------------------------------------------------- tables
def _wtab(name, cols, head, rows, caption, label, star=False, pos="t"):
    os.makedirs(TAB, exist_ok=True)
    env = "table*" if star else "table"
    tex = (f"\\begin{{{env}}}[{pos}]\n  \\centering\n  \\small\n  \\setlength{{\\tabcolsep}}{{4pt}}\n"
           f"  \\begin{{tabular}}{{@{{}}{cols}@{{}}}}\n    \\toprule\n    {head} \\\\\n    \\midrule\n"
           + "\n".join("    " + r for r in rows) + "\n    \\bottomrule\n  \\end{tabular}\n"
           f"  \\caption{{{caption}}}\n  \\label{{{label}}}\n\\end{{{env}}}\n")
    open(os.path.join(TAB, name + ".tex"), "w").write(tex)


def table_main():
    rows = []
    for c in CIPH:
        rows.append(rf"\multicolumn{{4}}{{@{{}}l}}{{\textit{{{CIPH[c]}}}}} \\")
        rows.append(rf"CPA (HW) & -- & \multicolumn{{2}}{{c}}{{{fmt(cpa_main(c), True)}}} \\")
        best = min(agg("main", f"{c}/{a}/{l}/s{{s}}", c)["mean"] for a in ["mlp", "cnn", "zaid", "gru"]
                   for l in ["hw", "id"])
        for arch in ["mlp", "cnn", "zaid", "gru"]:
            cells = []
            for lab in ["hw", "id"]:
                a = agg("main", f"{c}/{arch}/{lab}/s{{s}}", c)
                s = fmt(a, True)
                cells.append(rf"\textbf{{{s}}}" if a["mean"] == best else s)
            p = J("main")[f"{c}/{arch}/hw/s0"]["params"] / 1e3
            rows.append(f"{NAME[arch]} & {p:.0f}k & " + " & ".join(cells) + r" \\")
        rows.append(r"\midrule")
    _wtab("main", "lrrr", r"Model & Params (HW) & HW labels & ID labels", rows[:-1],
          r"Clean traces, 30k profiling traces. $\bar N_{\mathrm{GE}=1}$: attack traces until a key byte stays at "
          r"rank 1, averaged over the 8 round-key bytes; mean $\pm$ std over 3 training seeds. Superscript: number "
          r"of the 24 byte attacks (8 bytes $\times$ 3 seeds) not recovered within 2{,}000 traces (counted as "
          r"2{,}000). CPA has no training seed: one run, superscript out of 8 bytes.", "tab:main")


def table_fullkey():
    res = J("fullkey")
    ns = [50, 100, 200, 500, 1000, 2000]
    rows = []
    for c in ["speck", "simon"]:
        for m, lab in [("cpa", "CPA"), ("dl", "MLP-HW")]:
            rows.append(f"{CIPH[c]} & {lab} & " + " & ".join(f"{100*res[f'{c}/{m}/{n}']:.0f}" for n in ns) + r" \\")
    tex = r"""\begin{table}[t]
  \centering
  \small
  \setlength{\tabcolsep}{3.5pt}
  \begin{tabular}{@{}llrrrrrr@{}}
    \toprule
    & & \multicolumn{6}{c}{attack traces} \\
    \cmidrule(l){3-8}
    Cipher & Method & 50 & 100 & 200 & 500 & 1k & 2k \\
    \midrule
""" + "\n".join(rows) + r"""
    \bottomrule
  \end{tabular}
  \caption{End-to-end recovery of the full 64-bit master key (success rate in \%, 20 random attack subsets). Round keys are recovered sequentially, so errors propagate; for SPECK the key schedule is then inverted.}
  \label{tab:fullkey}
\end{table}
"""
    open(os.path.join(TAB, "fullkey.tex"), "w").write(tex)


def table_session():
    names = [("s1_30k", "S1 30k"), ("s2_30k", "S2 30k"), ("s2_100k", "S2 100k"), ("mix_15k+15k", "S1 15k + S2 15k"),
             ("mix_30k+30k", "S1 30k + S2 30k"), ("mix_30k+100k", "S1 30k + S2 100k")]
    rows = []
    for c in CIPH:
        rows.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{CIPH[c]}}}}} \\")
        for key, lab in names:
            cells = []
            for arch in ["mlp", "cnn"]:
                for att in ["cm0", "cm0s2"]:
                    cells.append(fmt(agg("session", f"{c}/{key}/{arch}/s{{s}}", f"{c}@{att}"), True))
            rows.append(f"{lab} & " + " & ".join(cells) + r" \\")
        rows.append(r"\midrule")
    _wtab("session", "lrrrr",
          r"Profiling set & \multicolumn{2}{c}{MLP} & \multicolumn{2}{c}{CNN} \\ \cmidrule(lr){2-3}\cmidrule(l){4-5}"
          r" & attack S1 & attack S2 & attack S1 & attack S2", rows[:-1],
          r"Cross-session portability on the same Cortex-M0. Sessions S1 and S2 were captured 9 days apart; the "
          r"Nano re-draws its ADC/target clock phase at every power-up. $\bar N_{\mathrm{GE}=1}$, mean $\pm$ std over "
          r"3 seeds, HW labels; superscript as in Table~\ref{tab:main}.", "tab:session", star=True)


def table_avr():
    atts = list(AVR_ATT)
    na = len(atts)

    def cell(a):
        if a is None:
            return "--"
        return r"$\times$" if a["fail"] == a["n"] else fmt(a, True)   # every byte attack failed

    head = (r"Profiling set & Model & " + " & ".join(AVR_SHORT[a] for a in atts))
    rows = []
    for c in CIPH:
        rows.append(rf"\multicolumn{{{na + 2}}}{{@{{}}l}}{{\textit{{{CIPH[c]}}}}} \\")
        rows.append(r"-- & CPA & " + " & ".join(cell(_cpa1("avr", f"{c}/cpa@{a}")) for a in atts) + r" \\")
        for name, lab in AVR_TRAIN.items():
            runs = [agg("avr", f"{c}/{name}/{arch}/s{{s}}", f"{c}@{a}") for arch in ["mlp", "cnn", "zaid"] for a in atts]
            if all(r and r["fail"] == r["n"] for r in runs):  # e.g. Cortex-M0 models: one line instead of three
                rows.append(f"{lab} & all & \\multicolumn{{{na}}}{{c}}{{every byte fails on every set "
                            f"({sum(r['fail'] for r in runs)}/{sum(r['n'] for r in runs)} byte attacks)}} \\\\")
                continue
            for k, arch in enumerate(["mlp", "cnn", "zaid"]):
                cells = [cell(agg("avr", f"{c}/{name}/{arch}/s{{s}}", f"{c}@{a}")) for a in atts]
                rows.append(f"{lab if k == 0 else ''} & {NAME[arch]} & " + " & ".join(cells) + r" \\")
        rows.append(r"\midrule")
    _wtab("avr", "ll" + "r" * na, head, rows[:-1],
          r"Cross-device portability on three ATmega328P chips. Attack sets: 1, 2, 3 = the session in which that "
          r"chip's profiling set was captured; 1A, 1B = chip 1 re-seated (twice); 1C = chip 1 after the Nano was rewired with soldered headers; 2A, 3A = chips 2 and 3 re-seated. "
          r"The Nano's clock phase was matched to chip 1 after every swap (chip 3: to its own first capture). Chip 3 runs with different fuse settings "
          r"(Section~\ref{sec:avr}). $\bar N_{\mathrm{GE}=1}$, mean $\pm$ std over 3 seeds, HW labels; superscript "
          r"as in Table~\ref{tab:main}; $\times$: every byte attack fails. CPA: one run, superscript out of 8.",
          "tab:avr", star=True, pos="p")


# ---------------------------------------------------------------- 13-chip study (run_study.py exp_chips)
CHIP = {1: "avr", 2: "avr2", 3: "avr3", **{n: f"avr{n}" for n in range(4, 14)}}
CHIP_ORDER = [1, 2, 4, 5, 6, 7, 8, 9, 10, 12, 11, 13, 3]   # external-clock fuses | stock fuses (two clusters) | Uno chip


def fig_chips():
    """13x13 portability matrix: rows = single-chip profiling set (10k traces), columns = attacked chip; MLP."""
    from matplotlib.colors import LogNorm
    n = len(CHIP_ORDER)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.0), sharey=True, gridspec_kw={"wspace": 0.05})
    norm = LogNorm(10, CAP)
    for ax, c in zip(axes, CIPH):
        M = np.full((n, n), np.nan)
        for i, a in enumerate(CHIP_ORDER):
            for j, b in enumerate(CHIP_ORDER):
                r = agg("chips", f"{c}/single_{a}/mlp/s{{s}}", f"{c}@{CHIP[b]}")
                M[i, j] = r["mean"]
                txt = "fail" if r["fail"] == r["n"] else f"{r['mean']:.0f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=4.6,
                        color="white" if r["mean"] > 150 else "black")
        im = ax.imshow(M, cmap="YlOrRd", norm=norm, aspect="auto")
        for k in (6.5, 11.5):
            ax.axhline(k, color="black", lw=0.7); ax.axvline(k, color="black", lw=0.7)
        ax.axhline(9.5, color="black", lw=0.4, ls=":"); ax.axvline(9.5, color="black", lw=0.4, ls=":")
        ax.set_xticks(range(n)); ax.set_xticklabels(CHIP_ORDER, fontsize=6.5)
        ax.set_yticks(range(n)); ax.set_yticklabels(CHIP_ORDER, fontsize=6.5)
        ax.tick_params(length=0); ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("attacked chip", fontsize=7)
        ax.set_title(f"{CIPH[c]}, MLP", fontsize=8, loc="left")
    axes[0].set_ylabel("profiled chip (10k traces)", fontsize=7)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015)
    cb.set_ticks([10, 20, 50, 100, 200, 500, 1000, 2000]); cb.set_ticklabels(["10", "20", "50", "100", "200", "500", "1k", "2k"])
    cb.ax.tick_params(labelsize=6); cb.ax.minorticks_off()
    cb.set_label(r"$\bar N_{\mathrm{GE}=1}$", fontsize=7)
    _save(fig, "chips")


def chips_diversity(c):
    """{k: (held-out N-bar values, chip-3 values)} over models trained on k chips of the 12-chip pool (all but #3)."""
    cfg = J("chips")["_configs"]
    out = {}
    for k in (1, 2, 4, 8):
        names = [f"single_{m}" for m in CHIP if m != 3] if k == 1 else [f"k{k}_r{r}" for r in range(4)]
        held, on3 = [], []
        for nm in names:
            for b in CHIP:
                if b in cfg[nm]:
                    continue
                v = agg("chips", f"{c}/{nm}/mlp/s{{s}}", f"{c}@{CHIP[b]}")["mean"]
                (on3 if b == 3 else held).append(v)
        out[k] = (np.array(held), np.array(on3))
    return out


def fig_chips_div():
    """N-bar on chips absent from the profiling set vs number of profiled chips (10k traces in total)."""
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9), sharey=True, gridspec_kw={"wspace": 0.08})
    rng = np.random.default_rng(0)
    ks = [1, 2, 4, 8]
    for ax, c in zip(axes, CIPH):
        d = chips_diversity(c)
        for x, k in enumerate(ks):
            h, t3 = d[k]
            ax.scatter(x + rng.uniform(-0.18, 0.18, len(h)), h, s=4, color=SLOT[0], alpha=0.35, lw=0)
            ax.scatter(x + 0.3 + rng.uniform(-0.04, 0.04, len(t3)), t3, s=7, color=SLOT[1], marker="s", alpha=0.8, lw=0)
        ax.plot(range(4), [np.median(d[k][0]) for k in ks], color=SLOT[0], marker="o", ms=3.5, lw=1.2,
                label="unseen chips, median")
        ax.plot(range(4), [d[k][0].max() for k in ks], color=SLOT[0], ls="--", lw=0.9, label="unseen chips, worst")
        ax.plot(np.arange(4) + 0.3, [np.median(d[k][1]) for k in ks], color=SLOT[1], marker="s", ms=3.5, lw=1.2,
                label="chip 3, median")
        _nax_avr(ax, 12, CAP, ylabel=ax is axes[0])
        ax.set_xticks(range(4)); ax.set_xticklabels(ks)
        ax.set_xlabel("chips in profiling set", fontsize=7)
        ax.set_title(CIPH[c], fontsize=8, loc="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=3, fontsize=5.5, handlelength=1.8,
               columnspacing=0.8)
    _save(fig, "chips_div")


def figures():
    if os.path.exists(os.path.join(paths.DATA, "speck_cm0_attack.npz")):
        fig_leakage()
    else:
        print("leakage figure skipped: it needs the traces in", paths.DATA)
    fig_main()
    fig_perturb("noise", [0.005, 0.01, 0.02], ["mlp", "cnn", "zaid"], r"Gaussian noise $\sigma$ (ADC units)",
                "noise")
    fig_perturb("desync", [5, 10, 25], ["mlp", "cnn", "zaidds", "gpcnn"], "maximum shift (samples)", "desync")
    fig_transfer()
    fig_joint()
    fig_adapt()
    fig_attrib()
    table_main()
    table_fullkey()
    table_session()
    if os.path.exists(os.path.join(RES, "avr.json")):
        fig_avr()
        fig_avr_adapt()
        table_avr()
    if os.path.exists(os.path.join(RES, "chips.json")):
        fig_chips()
        fig_chips_div()
    print("figures in", FIG, "\ntables in", TAB)


if __name__ == "__main__":
    if sys.argv[1:] == ["summary"]:
        summary()
    else:
        figures()
