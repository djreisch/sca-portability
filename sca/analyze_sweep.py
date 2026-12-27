"""How does a profiled attack degrade with the clock phase? Analyses the sets written by phase_sweep.py.

  python analyze_sweep.py chip1                       # models profiled on chip 1 (checkpoints/avr/speck_avr1_30k_*)
  python analyze_sweep.py chip1 --archs mlp --seeds 0

For every set: correlation and gain of its mean trace against the profiling set, and N (attack traces until the key
byte stays at rank 1, mean over the 8 bytes, capped at the set size) for each model. The sets use random keys, so
ranks are computed in key-offset space: guess g under key k is offset d = g ^ k, and d = 0 is the correct key.
Writes studies/phase-sweep/<name>.json and <name>.png.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

import common
import paths
import train as T

OUT = os.path.join(paths.ROOT, "studies", "phase-sweep")


def rank_curve(sc, n_shuffle=100):
    """common.key_rank_curve(sc, 0, len(sc), n_shuffle) on the GPU (same permutations, about the same numbers)."""
    rng = np.random.default_rng(0)
    N = len(sc)
    s = torch.tensor(sc, device=T.DEV, dtype=torch.float64)
    perms = torch.tensor(np.stack([rng.permutation(N) for _ in range(n_shuffle)]), device=T.DEV)
    total = torch.zeros(N, device=T.DEV, dtype=torch.float64)
    for p in perms.split(10):
        cum = s[p].cumsum(1)                                           # (10, N, 256)
        total += ((cum > cum[..., :1]).sum(-1) + 1).sum(0)
    return (total / n_shuffle).cpu().numpy()


def n_offset(model, ck, traces, v, n_shuffle=100):
    """Per-byte N on a random-key set (traces: float, v: (N, 8) true intermediates); failures count as the set size."""
    a, b = T.WINDOW
    logp = T.predict_logp(model, ((traces[:, a:b] - ck["mu"][0]) / ck["sd"][0]).astype(np.float32))
    ns = []
    for t in range(common.N_TARGETS):
        sc = common.guess_scores(logp[:, t], v[:, t], ck["label"])
        ns.append(common.traces_to_ge(rank_curve(sc, n_shuffle)))
    return [len(traces) if n is None else n for n in ns], sum(n is None for n in ns)


def plot(rows, archs, cap, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(archs), figsize=(3.6 * len(archs), 3.2), sharey=True, squeeze=False)
    for ax, arch in zip(axes[0], archs):
        r = np.array([[x["corr"], np.mean(x["N"][arch]), x["gain"]] for x in rows])
        s = ax.scatter(1 - r[:, 0], r[:, 1], c=r[:, 2], s=22, cmap="viridis", vmin=0, vmax=1.2)
        ax.axhline(cap, ls=":", c="grey", lw=1)
        ax.set(xscale="log", yscale="log", title=arch, xlabel="1 - correlation with profiling mean")
    axes[0, 0].set_ylabel("attack traces N (mean over bytes)")
    fig.colorbar(s, ax=axes[0].tolist(), label="gain")
    fig.savefig(path, dpi=160, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--models", default="avr1_30k", help="profiling set name in checkpoints/avr")
    ap.add_argument("--ref", default="avr", help="device name of the profiling set, for correlation and gain")
    ap.add_argument("--archs", nargs="+", default=["mlp", "cnn", "zaid"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(paths.DATA, "sweep", args.name, "draw_*.npz")))
    if not files:
        raise SystemExit(f"no sets for sweep '{args.name}'")
    cipher = str(np.load(files[0])["cipher"])
    ref = common.load(cipher, "profile", args.ref)["traces"][:5000].mean(0)
    ms = {(a, s): T.load_checkpoint(os.path.join(paths.CKPT, "avr", f"{cipher}_{args.models}_{a}_s{s}.pt"))
          for a in args.archs for s in args.seeds}

    rows, means, cap = [], {}, 0
    for f in files:
        with np.load(f) as z:
            d = {k: z[k] for k in z.files}
        if str(d["cipher"]) != cipher:
            raise SystemExit(f"{f} is {d['cipher']}, the sweep started with {cipher}")
        X = d["traces"].astype(np.float32) / 256
        m, v = X.mean(0), common.labels(cipher, d)
        cap = max(cap, len(X))
        row = dict(draw=int(d["draw"]), rep=int(d["rep"]), n=len(X), corr=float(np.corrcoef(m, ref)[0, 1]),
                   gain=float(np.polyfit(ref, m, 1)[0]), mean=float(m.mean()), N={}, failed={})
        for a in args.archs:
            res = [n_offset(*ms[a, s], X, v) for s in args.seeds]
            row["N"][a] = [float(np.mean(n)) for n, _ in res]          # one value per seed
            row["failed"][a] = [k for _, k in res]                     # bytes not recovered, of 8
        rows.append(row)
        means[row["draw"], row["rep"]] = m
        print(f"draw {row['draw']:3d} rep {row['rep']}  corr {row['corr']:.4f}  gain {row['gain']:.3f}  " +
              "  ".join(f"{a} {np.mean(row['N'][a]):6.0f} [{sum(row['failed'][a])}/{8 * len(args.seeds)}]"
                        for a in args.archs), flush=True)

    rep_corr = [float(np.corrcoef(means[d, 0], means[d, 1])[0, 1]) for d, r in means if r == 1 and (d, 0) in means]
    if rep_corr:
        print(f"same phase, repeated: corr {min(rep_corr):.5f}-{max(rep_corr):.5f} over {len(rep_corr)} pairs (noise floor)")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, args.name + ".json"), "w") as fh:
        json.dump(dict(cipher=cipher, models=args.models, ref=args.ref, seeds=args.seeds, repeat_corr=rep_corr, sets=rows),
                  fh, indent=1)
    plot(rows, args.archs, cap, os.path.join(OUT, args.name + ".png"))
    print("saved", os.path.join(OUT, args.name + ".json"))


if __name__ == "__main__":
    main()
