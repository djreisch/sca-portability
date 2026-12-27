"""SPECK/SIMON portability study: multi-seed training with model selection on validation key rank,
checkpoints, joint SPECK+SIMON model, cross-session / cross-device portability and attribution maps.

Results -> studies/speck-simon/results/<stage>.json, checkpoints -> checkpoints/<stage>/<key>.pt
Every stage is resumable: configurations already present in the JSON are skipped.

  python run_study.py main       # {mlp,cnn,zaid,gru} x {hw,id} x 3 seeds + CPA, clean traces
  python run_study.py noise      # Gaussian noise, {mlp,cnn,zaid} x 3 seeds + CPA per seed
  python run_study.py desync     # misalignment, {mlp,cnn,zaidds,gpcnn} x 3 seeds + CPA per seed
  python run_study.py transfer   # SPECK -> SIMON with cnn and position-independent gpcnn, 3 seeds
  python run_study.py joint      # one SPECK+SIMON model vs two single-cipher models, 3 seeds
  python run_study.py session    # cross-session (clock phase) portability, 30k..100k profiling traces
  python run_study.py avr        # cross-device: AVR chip #1 / chip #2 / re-seated chip #1, + Cortex-M0 -> AVR
  python run_study.py chips      # 13-chip study: single chips, k-chip mixes, fuse groups
  python run_study.py fullkey    # end-to-end 64-bit master-key recovery (MLP vs CPA)
  python run_study.py attrib     # gradient attribution maps of the main seed-0 checkpoints vs CPA

Environment: SEEDS (default "0,1,2"), CIPHERS (default "speck,simon"), EPOCHS (default 100).
"""
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

import common
import cpa
import paths
import train as T

RES, CKPT = paths.RESULTS, paths.CKPT
os.makedirs(RES, exist_ok=True)

SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]
CIPHERS = os.environ.get("CIPHERS", "speck,simon").split(",")
EPOCHS = int(os.environ.get("EPOCHS", "100"))
N_MAX = 2000
# training recipe: one-cycle LR over a fixed budget, keep the epoch with the best validation key rank
CFG = dict(epochs=EPOCHS, patience=EPOCHS, select="rank", sched="onecycle", lr=1e-3)


# ---------------------------------------------------------------- bookkeeping
def load(stage):
    p = os.path.join(RES, stage + ".json")
    return json.load(open(p)) if os.path.exists(p) else {}


def save(stage, obj):
    p = os.path.join(RES, stage + ".json")
    with open(p + ".tmp", "w") as f:
        json.dump(obj, f)
    os.replace(p + ".tmp", p)


def summarize(curves):
    return {"ge_mean_curve": curves.mean(0).tolist(),
            "n_ge1": [common.traces_to_ge(c) for c in curves],
            "curves": curves.tolist()}


def dl(stage, out, key, arch, label, prep, eval_preps=None, ckpt=True, **kw):
    """Train (unless `key` already done), evaluate on each attack set, checkpoint, store in out[key]."""
    if key in out:
        return None
    cfg = {**CFG, **kw}
    t0 = time.time()
    model, hist = T.train(arch, label, prep, verbose=False, **cfg)
    eval_preps = eval_preps or ([prep] if not isinstance(prep, list) else prep)
    res = {"arch": arch, "label": label, "hist": hist, "params": model.n_params,
           "train_time": model.train_time, "best_epoch": model.best_epoch}
    for i, ep in enumerate(eval_preps):
        off = i * common.N_TARGETS if isinstance(prep, list) else 0
        s = summarize(T.evaluate_dl(model, ep, label, n_max=N_MAX, head_offset=off))
        res[ep.tag] = s
    if ckpt:
        T.save_checkpoint(os.path.join(CKPT, stage, key.replace("/", "_") + ".pt"), model, arch, label, prep,
                          key=key)
    out[key] = res
    save(stage, out)
    n = {c: res[c]["n_ge1"] for c in res if isinstance(res[c], dict) and "n_ge1" in res[c]}
    print(f"[{stage}] {key:38s} params={model.n_params:>9,} best_ep={model.best_epoch:3d} "
          f"t={time.time() - t0:5.0f}s n_ge1={n}", flush=True)
    return model


def cpa_run(stage, out, key, prep):
    if key in out:
        return
    curves = T.evaluate_cpa(prep)
    ok = curves <= 1.0
    out[key] = {"n_list": T.CPA_N, "curves": curves.tolist(), "ge_mean_curve": curves.mean(0).tolist(),
                "n_ge1": [next((T.CPA_N[j] for j in range(len(T.CPA_N)) if ok[t, j:].all()), None)
                          for t in range(len(curves))]}
    save(stage, out)
    print(f"[{stage}] {key:38s} CPA n_ge1={out[key]['n_ge1']}", flush=True)


# ---------------------------------------------------------------- stages
def exp_main():
    out = load("main")
    for c in CIPHERS:
        prep = T.prepare(c)
        cpa_run("main", out, f"{c}/cpa", prep)
        for s in SEEDS:
            for arch in ["mlp", "cnn", "zaid", "gru"]:
                for label in ["hw", "id"]:
                    dl("main", out, f"{c}/{arch}/{label}/s{s}", arch, label, prep, seed=s)


def exp_noise(levels=(0.005, 0.01, 0.02)):
    out = load("noise")
    for c in CIPHERS:
        for lv in levels:
            for s in SEEDS:
                prep = T.prepare(c, noise=lv, seed=100 + s)          # fresh noise realisation per seed
                cpa_run("noise", out, f"{c}/{lv}/cpa/s{s}", prep)
                for arch in ["mlp", "cnn", "zaid"]:
                    dl("noise", out, f"{c}/{lv}/{arch}/s{s}", arch, "hw", prep, seed=s)


def exp_desync(levels=(5, 10, 25)):
    out = load("desync")
    for c in CIPHERS:
        for d in levels:
            for s in SEEDS:
                prep = T.prepare(c, desync=d, seed=200 + s)
                cpa_run("desync", out, f"{c}/{d}/cpa/s{s}", prep)
                for arch in ["mlp", "cnn", "zaidds", "gpcnn"]:
                    dl("desync", out, f"{c}/{d}/{arch}/s{s}", arch, "hw", prep, seed=s)


def exp_transfer(sizes=(1000, 2000, 5000, 10000), label="hw"):
    """Variants: (result-key prefix, arch, desync). On aligned traces GP-CNN does not train (validation
    accuracy stays at the HW majority class), so it is also run with 5-sample random-shift augmentation
    (`gpcnn_d5`; source and target attack sets are then shifted by up to 5 samples as well)."""
    out = load("transfer")
    for name, arch, d in [("cnn", "cnn", 0), ("gpcnn", "gpcnn", 0), ("gpcnn_d5", "gpcnn", 5)]:
        tgt_full = T.prepare("simon", desync=d, seed=300)
        for s in SEEDS:
            src = T.prepare("speck", desync=d, seed=300)
            key = f"{name}/source/s{s}"
            path = os.path.join(CKPT, "transfer", key.replace("/", "_") + ".pt")
            if key in out and os.path.exists(path):
                src_model, _ = T.load_checkpoint(path)
            else:
                out.pop(key, None)
                src_model = dl("transfer", out, key, arch, label, src, seed=s)
            zk = f"{name}/zeroshot/s{s}"
            if zk not in out:
                out[zk] = summarize(T.evaluate_dl(src_model, tgt_full, label, n_max=N_MAX))
                save("transfer", out)
                print(f"[transfer] {zk:38s} n_ge1={out[zk]['n_ge1']}", flush=True)
            for n in sizes:
                tgt = T.prepare("simon", n_prof=n, desync=d, seed=300)
                dl("transfer", out, f"{name}/scratch/{n}/s{s}", arch, label, tgt, seed=s, ckpt=False)
                dl("transfer", out, f"{name}/finetune/{n}/s{s}", arch, label, tgt, seed=s, ckpt=False,
                   init=copy.deepcopy(src_model), lr=3e-4)
                dl("transfer", out, f"{name}/headonly/{n}/s{s}", arch, label, tgt, seed=s, ckpt=False,
                   init=copy.deepcopy(src_model), freeze_trunk=True)


def exp_joint(sizes=(2000, 5000, 30000), label="hw"):
    out = load("joint")
    for arch in ["mlp", "cnn"]:
        for n in sizes:
            ps = [T.prepare("speck", n_prof=n), T.prepare("simon", n_prof=n)]
            for s in SEEDS:
                dl("joint", out, f"{arch}/{n}/joint/s{s}", arch, label, ps, seed=s, ckpt=(n == 30000))
                for p in ps:
                    dl("joint", out, f"{arch}/{n}/{p.cipher}/s{s}", arch, label, p, seed=s, ckpt=False)


def exp_session(archs=("mlp", "cnn", "zaid")):
    """Cross-session portability on the same Cortex-M0. Session 1 (cm0, 7 Nov, 30k profile) and session 2
    (cm0s2, 16 Nov, 100k profile) differ by the Nano's ADC/target clock phase, which is re-drawn whenever the
    board is power-cycled. Train on one session, the other or both; attack both sessions' fixed-key sets."""
    out = load("session")
    S1, S2 = "cm0", "cm0s2"
    for c in CIPHERS:
        configs = [                                                     # (name, profiling sets, n_prof each)
            ("s1_30k", [S1], 30000),
            ("s2_30k", [S2], 30000),
            ("mix_15k+15k", [S1, S2], 15000),                          # same budget as single-session
            ("mix_30k+30k", [S1, S2], 30000),
            ("s2_60k", [S2], 60000),
            ("s2_100k", [S2], 100000),                                 # full single-session set
            ("mix_30k+100k", [S1, S2], 100000),                        # everything (S1 only has 30k)
        ]
        for name, devs, n in configs:
            preps = [T.prepare(c, n_prof=n, device=devs, attack_device=a) for a in (S1, S2)]
            for s in SEEDS:
                for arch in archs:
                    dl("session", out, f"{c}/{name}/{arch}/s{s}", arch, "hw", preps[0], eval_preps=preps,
                       seed=s, ckpt=(s == 0))
        # few-shot adaptation: session-1 model fine-tuned on a small session-2 budget, vs scratch
        for arch in archs:
            for s in SEEDS:
                path = os.path.join(CKPT, "session", f"{c}_s1_30k_{arch}_s0.pt")
                for n in (500, 1000, 2000, 5000):
                    tgt = T.prepare(c, n_prof=n, device=S2)
                    key = f"{c}/adapt/{n}/{arch}/s{s}"
                    if key in out or not os.path.exists(path):
                        continue
                    src, _ = T.load_checkpoint(path)
                    dl("session", out, key, arch, "hw", tgt, seed=s, ckpt=False, init=src, lr=3e-4)
                    dl("session", out, f"{c}/scratch/{n}/{arch}/s{s}", arch, "hw", tgt, seed=s, ckpt=False)


def exp_avr(archs=("mlp", "cnn", "zaid")):
    """Cross-device portability on two ATmega328P chips (docs/datasets.md).
    avr = chip #1 (profiling + attack, one power-up), avr2 = chip #2 (new power-up, clock phase matched),
    avr1b = chip #1 re-seated (attack only; same-chip control for the replug / re-seat). cm0 = the Nano's
    Cortex-M0 (cross-architecture, zero-shot). Every model attacks all three AVR attack sets."""
    out = load("avr")
    for c in CIPHERS:
        # re-seated controls (b, c) and chip #3 (the Uno's own chip) are used once their captures exist
        attacks = [a for a in ("avr", "avr1b", "avr1c", "avr1d", "avr2", "avr2b", "avr3", "avr3b")
                   if os.path.exists(os.path.join(common.DATA_DIR, f"{c}_{a}_attack.npz"))]
        for a in attacks:
            prof = {"avr1b": "avr", "avr1c": "avr", "avr1d": "avr", "avr2b": "avr2", "avr3b": "avr3"}.get(a, a)  # CPA: any set
            cpa_run("avr", out, f"{c}/cpa@{a}", T.prepare(c, device=prof, attack_device=a))
        configs = [                                                     # (name, profiling sets, n_prof each)
            ("avr1_30k", ["avr"], 30000),
            ("avr2_30k", ["avr2"], 30000),
            ("mix_15k+15k", ["avr", "avr2"], 15000),                   # both chips, same total budget
            ("cm0_30k", ["cm0"], 30000),                               # other architecture
        ]
        if os.path.exists(os.path.join(common.DATA_DIR, f"{c}_avr3_profile.npz")):
            configs += [
                ("avr3_30k", ["avr3"], 30000),
                ("mix13_15k+15k", ["avr", "avr3"], 15000),             # leave-one-chip-out pairs
                ("mix23_15k+15k", ["avr2", "avr3"], 15000),
                ("mix123_10kx3", ["avr", "avr2", "avr3"], 10000),      # all three chips, same total budget
            ]
        for name, devs, n in configs:
            preps = [T.prepare(c, n_prof=n, device=devs, attack_device=a) for a in attacks]
            for s in SEEDS:
                for arch in archs:
                    key = f"{c}/{name}/{arch}/s{s}"
                    missing = [p for p in preps if key in out and p.tag not in out[key]]
                    path = os.path.join(CKPT, "avr", key.replace("/", "_") + ".pt")
                    if missing and os.path.exists(path):          # new attack set: evaluate the saved model
                        m, _ = T.load_checkpoint(path)
                        for p in missing:
                            out[key][p.tag] = summarize(T.evaluate_dl(m, p, "hw", n_max=N_MAX))
                            print(f"[avr] {key:38s} +{p.tag} n_ge1={out[key][p.tag]['n_ge1']}", flush=True)
                        save("avr", out)
                    elif missing:                                 # no checkpoint (older run): retrain
                        out.pop(key)
                    dl("avr", out, key, arch, "hw", preps[0], eval_preps=preps, seed=s)
        # few-shot adaptation to chip #2: chip-#1 model fine-tuned on a small chip-#2 budget, vs scratch
        for arch in archs:
            path = os.path.join(CKPT, "avr", f"{c}_avr1_30k_{arch}_s0.pt")
            if not os.path.exists(path):
                continue
            for tdev, sfx in (("avr2", ""), ("avr3", "3")):              # chip #2, then chip #3 if captured
                if not os.path.exists(os.path.join(common.DATA_DIR, f"{c}_{tdev}_profile.npz")):
                    continue
                for s in SEEDS:
                    for n in (500, 1000, 2000, 5000):
                        tgt = T.prepare(c, n_prof=n, device=tdev)
                        src, _ = T.load_checkpoint(path)
                        dl("avr", out, f"{c}/adapt{sfx}/{n}/{arch}/s{s}", arch, "hw", tgt, seed=s, ckpt=False,
                           init=src, lr=3e-4)
                        dl("avr", out, f"{c}/scratch{sfx}/{n}/{arch}/s{s}", arch, "hw", tgt, seed=s, ckpt=False)


CHIP = {1: "avr", 2: "avr2", 3: "avr3", **{n: f"avr{n}" for n in range(4, 14)}}
GROUP_E = [1, 2, 4, 5, 6, 7, 8]          # external-clock fuses (E0/D9/FF)
GROUP_S = [3, 9, 10, 11, 12, 13]         # stock Uno fuses (#3 = the Uno's own chip, the outlier)


def exp_chips(archs=("mlp",), budget=10000):
    """13-chip study (docs/datasets.md). Every model attacks all 13 chips' attack sets.
    A  single_<n>:  one chip, 10k profiling traces            -> 13x13 portability matrix
    B  k<k>_r<r>:   10k traces split evenly over k random chips from the 12-chip pool (all but #3),
                    k = 2, 4, 8, four random subsets each      -> does chip diversity help on unseen chips?
    C  groupE / groupS / groupES: 10k traces over chips 4-8, 9-13, 4-13 -> fuse-group transfer
    Validation (model selection) uses a split of the profiling set only."""
    out = load("chips")
    os.makedirs(os.path.join(CKPT, "chips"), exist_ok=True)
    rng = np.random.default_rng(566)             # arbitrary, but fixed: it defines the k-chip draws in chips.json
    pool = [n for n in CHIP if n != 3]
    configs = [(f"single_{n}", [n]) for n in CHIP]
    for k in (2, 4, 8):
        for r in range(4):
            configs.append((f"k{k}_r{r}", sorted(rng.choice(pool, k, replace=False).tolist())))
    configs += [("groupE", [4, 5, 6, 7, 8]), ("groupS", [9, 10, 11, 12, 13]), ("groupES", list(range(4, 14)))]
    out["_configs"] = {name: chips for name, chips in configs}
    save("chips", out)
    for c in CIPHERS:
        attacks = [CHIP[n] for n in CHIP if os.path.exists(os.path.join(common.DATA_DIR, f"{c}_{CHIP[n]}_attack.npz"))]
        for name, chips in configs:
            devs = [CHIP[n] for n in chips]
            if not all(os.path.exists(os.path.join(common.DATA_DIR, f"{c}_{d}_profile.npz")) for d in devs):
                continue
            preps = [T.prepare(c, n_prof=budget // len(devs), device=devs, attack_device=a) for a in attacks]
            for s in SEEDS:
                for arch in archs:
                    dl("chips", out, f"{c}/{name}/{arch}/s{s}", arch, "hw", preps[0], eval_preps=preps, seed=s)


def exp_fullkey(sizes=(50, 100, 200, 500, 1000, 2000), n_sets=20):
    """Success rate of recovering the whole 64-bit key, chaining the four round-key attacks. The MLP uses the
    default recipe of train.train (at most 40 epochs, early stopping on validation loss), not CFG."""
    out = load("fullkey")
    for c in CIPHERS:
        prep = T.prepare(c)
        model, _ = T.train("mlp", "hw", prep, verbose=False)
        for method in ("cpa", "dl"):
            for n in sizes:
                ok = [T.full_key_recovery(prep, n, method, model, "hw", seed=s)[1] for s in range(n_sets)]
                out[f"{c}/{method}/{n}"] = float(np.mean(ok))
                print(f"[fullkey] {c} {method} n={n}: success rate {np.mean(ok):.2f}", flush=True)
        save("fullkey", out)


def exp_attrib(archs=("mlp", "cnn", "zaid"), n=2000):
    """Mean |d log p(true class) / d x| over attack traces, per head (gradient saliency, Masure et al. 2019),
    alongside |CPA correlation| at the true key for the same target."""
    out = load("attrib")
    for c in CIPHERS:
        prep = T.prepare(c)
        X = torch.tensor(prep.Xa[:n], device=T.DEV, requires_grad=True)
        v = prep.ua[:n] ^ prep.true_kb[None, :]                           # true intermediate (n, 8)
        out[f"{c}/cpa"] = [np.abs(cpa.cpa_corr(prep.Xa_raw, prep.ua[:, t])[prep.true_kb[t]]).tolist()
                           for t in range(common.N_TARGETS)]
        for arch in archs:
            path = os.path.join(CKPT, "main", f"{c}_{arch}_hw_s0.pt")
            if not os.path.exists(path):
                print("missing", path); continue
            m, _ = T.load_checkpoint(path)
            cls = torch.tensor(common.HW[v], device=T.DEV)
            maps = []
            for t in range(common.N_TARGETS):
                X.grad = None
                logp = F.log_softmax(m(X)[:, t], -1)
                logp.gather(1, cls[:, t:t + 1]).sum().backward()
                maps.append(X.grad.abs().mean(0).cpu().numpy().tolist())
            out[f"{c}/{arch}"] = maps
            print(f"[attrib] {c}/{arch} done", flush=True)
        save("attrib", out)


if __name__ == "__main__":
    for stage in sys.argv[1:]:
        t0 = time.time()
        globals()["exp_" + stage]()
        print(f"== stage {stage} finished in {(time.time() - t0) / 60:.1f} min", flush=True)
