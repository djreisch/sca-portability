"""Train / evaluate profiled distinguishers and the CPA baseline.

Library entry points used by run_study.py:
  prepare(cipher, ...)             -> profiling + attack tensors for one condition
  train(arch, label_type, prep...) -> trained model + history
  evaluate_dl(model, prep, ...)    -> per-target guessing-entropy curves
  evaluate_cpa(prep, ...)          -> per-target CPA rank curves
  full_key_recovery(...)           -> sequential recovery of k0..k3 -> 64-bit master key
"""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import ciphers
import common
import cpa
import models

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WINDOW = (0, 300)          # samples 0..299 cover rounds 0-3 of both ciphers (+ margin for desync)


class Prep:
    pass


def prepare(cipher, n_prof=None, desync=0, noise=0.0, seed=0, device="cm0", attack_device=None):
    """device: capture set(s) for profiling -- a name ("cm0", "cm0s2", "avr") or a list of names, whose
    profiling traces are concatenated (n_prof is then taken from *each*). attack_device: set used for the
    attack traces (default: the first profiling set). Standardisation always uses the profiling statistics,
    so a cross-session / cross-device attack sees exactly what a deployed model would."""
    rng = np.random.default_rng(seed)
    devs = device if isinstance(device, (list, tuple)) else [device]
    Ps = [common.load(cipher, "profile", d) for d in devs]
    if n_prof:
        Ps = [{k: v[:n_prof] for k, v in P_.items()} for P_ in Ps]
    P = {k: np.concatenate([P_[k] for P_ in Ps]) for k in Ps[0]}
    A = common.load(cipher, "attack", attack_device or devs[0])
    a, b = WINDOW
    p = Prep()
    p.cipher, p.desync, p.noise = cipher, desync, noise
    p.tag = cipher if attack_device is None and len(devs) == 1 and devs[0] == "cm0" else \
        f"{cipher}@{attack_device or devs[0]}"                         # result key in run_study
    p.Xp = P["traces"][:, a:b].astype(np.float32)
    p.yp = common.labels(cipher, P)                                   # (N, 8) identity labels
    Xa = A["traces"][:, a:b].astype(np.float32)
    Xa = common.add_noise(common.desync(Xa, desync, rng), noise, rng)  # fixed perturbation of attack set
    p.Xa_raw = Xa
    # standardisation statistics from the profiling set only, computed under the same perturbation
    # distribution the model sees (otherwise shifted clock spikes land tens of sigmas from the mean)
    Xs = common.add_noise(common.desync(p.Xp, desync, rng), noise, rng) if (desync or noise) else p.Xp
    p.mu, p.sd = Xs.mean(0), Xs.std(0) + 1e-6
    p.Xa = (Xa - p.mu) / p.sd
    rks = common.round_keys(cipher, A["key"][:1])[0]
    p.true_rks = rks
    p.true_kb = common.key_bytes(rks[None, :])[0]                      # (8,)
    p.ua = common.u_bytes(cipher, A["pt"], np.tile(rks, (len(Xa), 1)))  # u under the true earlier keys
    p.pt_a, p.master = A["pt"], A["key"][0]
    return p


def _augment(x, desync, noise_std):
    """On-the-fly augmentation (on GPU): random right shift (Cagli et al., 2017) + Gaussian noise."""
    if desync > 0:
        B, L = x.shape
        s = torch.randint(0, desync + 1, (B, 1), device=x.device)
        idx = (torch.arange(L, device=x.device)[None, :] - s).clamp_min(0)
        x = torch.gather(x, 1, idx)
    if noise_std is not None:
        x = x + torch.randn_like(x) * noise_std
    return x


HW_T = torch.tensor(common.HW, device=DEV, dtype=torch.long)


@torch.no_grad()
def val_log_rank(logp, v, label_type, chunk=300):
    """Validation key-rank metric that works on the random-key profiling set.

    For every trace the score of a key *offset* d is logp[L(v ^ d)], where v is the true intermediate;
    d = 0 is the correct key. Summing over traces with different keys is valid in offset space.
    Returns the mean log2-rank of d = 0 over n = 1..chunk accumulated traces (averaged over disjoint
    chunks and targets): an area-under-the-GE-curve proxy, 0 = perfect from the first trace.
    logp: (N, T, C) log-probs, v: (N, T) identity labels."""
    N, T, _ = logp.shape
    chunk = max(10, min(chunk, N // 3))
    n = (N // chunk) * chunk
    cls = v[:n, :, None] ^ torch.arange(256, device=logp.device)       # (n, T, 256)
    if label_type == "hw":
        cls = HW_T[cls]
    s = logp[:n].gather(2, cls).reshape(-1, chunk, T, 256).cumsum(1)
    rank = (s > s[..., :1]).sum(-1) + 1                                # (K, chunk, T)
    return rank.float().log2().mean().item()


def train(arch, label_type, prep, epochs=40, bs=256, lr=1e-3, val_frac=0.1, init=None, seed=0,
          patience=8, verbose=True, freeze_trunk=False, select="loss", sched="plateau"):
    """Train a multi-head distinguisher.

    prep: one Prep, or a list of Preps for a *joint* model (one trunk, N_TARGETS heads per prep; each
          trace only trains the heads of its own cipher). All preps must share desync/noise.
    select: "loss"  -> keep the epoch with lowest validation loss, early stop on it (default)
            "rank"  -> keep the epoch with lowest validation key rank (val_log_rank), early stop on it
    sched:  "plateau" (ReduceLROnPlateau, default) or "onecycle" (one-cycle over `epochs`).
    """
    torch.manual_seed(seed)
    preps = prep if isinstance(prep, (list, tuple)) else [prep]
    P0 = preps[0]
    assert all(p.desync == P0.desync and p.noise == P0.noise for p in preps)
    nT = common.N_TARGETS
    n_classes = 9 if label_type == "hw" else 256
    X = torch.tensor(np.concatenate([p.Xp for p in preps]), device=DEV)
    V = torch.tensor(np.concatenate([p.yp for p in preps]), device=DEV, dtype=torch.long)   # identity labels
    Y = HW_T[V] if label_type == "hw" else V
    cid = torch.cat([torch.full((len(p.Xp),), i, device=DEV, dtype=torch.long) for i, p in enumerate(preps)])
    MU = torch.tensor(np.stack([p.mu for p in preps]), device=DEV)
    SD = torch.tensor(np.stack([p.sd for p in preps]), device=DEV)
    head_idx = cid[:, None] * nT + torch.arange(nT, device=DEV)        # (N, nT) which heads each trace uses
    noise_std = torch.tensor(P0.noise, device=DEV) if P0.noise > 0 else None

    def norm(x, idx):
        return (x - MU[cid[idx]]) / SD[cid[idx]]

    def fwd(m, xb, idx):
        out = m(xb)                                                    # (B, nT*len(preps), C)
        return out if len(preps) == 1 else out.gather(1, head_idx[idx][..., None].expand(-1, -1, out.shape[-1]))

    gen = torch.Generator(device=DEV).manual_seed(seed)
    perm = torch.randperm(len(X), device=DEV, generator=gen)
    n_val = int(len(X) * val_frac)
    vi, ti = perm[:n_val], perm[n_val:]
    Xv = X[vi]
    if P0.desync or P0.noise:                                          # fixed perturbation, like the attack set
        Xv = _augment(Xv, P0.desync, noise_std)
    Xv = norm(Xv, vi)

    model = init if init is not None else models.build(arch, X.shape[1], nT * len(preps), n_classes)
    model = model.to(DEV)
    if freeze_trunk:
        for n_, p_ in model.named_parameters():
            p_.requires_grad = n_.startswith("out.")
    opt = torch.optim.Adam([p_ for p_ in model.parameters() if p_.requires_grad], lr=lr)
    steps = (len(ti) + bs - 1) // bs
    if sched == "onecycle":
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps)
    else:
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    best, best_state, best_ep, bad, hist = 1e9, None, 0, 0, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        order = ti[torch.randperm(len(ti), device=DEV)]
        tot = 0.0
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            xb = norm(_augment(X[idx], P0.desync, noise_std), idx)
            loss = F.cross_entropy(fwd(model, xb, idx).reshape(-1, n_classes), Y[idx].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
            if sched == "onecycle":
                sch.step()
            tot += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            lv_logits = torch.cat([fwd(model, Xv[i:i + 2048], vi[i:i + 2048]) for i in range(0, len(Xv), 2048)])
            lv = F.cross_entropy(lv_logits.reshape(-1, n_classes), Y[vi].reshape(-1)).item()
            acc = (lv_logits.argmax(-1) == Y[vi]).float().mean().item()
            rk = val_log_rank(F.log_softmax(lv_logits, -1), V[vi], label_type)
        tr = tot / len(ti)
        hist.append((tr, lv, acc, rk))
        if sched != "onecycle":
            sch.step(lv)
        if verbose:
            print(f"  [{arch}/{label_type}] ep {ep:3d} train {tr:.4f} val {lv:.4f} acc {acc:.3f} "
                  f"log2rank {rk:.3f}", flush=True)
        crit = lv if select == "loss" else rk + 1e-3 * lv                 # loss breaks ties at rank 0
        if crit < best - 1e-4:
            best, bad, best_ep = crit, 0, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.train_time = time.time() - t0
    model.best_epoch = best_ep
    model.n_params = sum(p_.numel() for p_ in model.parameters())
    return model, hist


def save_checkpoint(path, model, arch, label_type, prep, **meta):
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    preps = prep if isinstance(prep, (list, tuple)) else [prep]
    torch.save({"state": model.state_dict(), "arch": arch, "label": label_type, "L": preps[0].Xp.shape[1],
                "n_heads": common.N_TARGETS * len(preps), "ciphers": [p.cipher for p in preps],
                "mu": [p.mu for p in preps], "sd": [p.sd for p in preps],
                "desync": preps[0].desync, "noise": preps[0].noise, **meta}, path)


def load_checkpoint(path):
    ck = torch.load(path, map_location=DEV, weights_only=False)
    m = models.build(ck["arch"], ck["L"], ck["n_heads"], 9 if ck["label"] == "hw" else 256).to(DEV)
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck


@torch.no_grad()
def predict_logp(model, X):
    model.eval()
    Xt = torch.tensor(X, device=DEV)
    out = [F.log_softmax(model(Xt[i:i + 4096]), -1).cpu().numpy() for i in range(0, len(Xt), 4096)]
    return np.concatenate(out)                                         # (N, 8, C)


def evaluate_dl(model, prep, label_type, n_max=500, n_shuffle=100, head_offset=0):
    """head_offset: index of this cipher's first head in a joint model (cipher_index * N_TARGETS)."""
    logp = predict_logp(model, prep.Xa)[:, head_offset:head_offset + common.N_TARGETS]
    curves = []
    for t in range(common.N_TARGETS):
        sc = common.guess_scores(logp[:, t], prep.ua[:, t], label_type)
        curves.append(common.key_rank_curve(sc, prep.true_kb[t], n_max, n_shuffle))
    return np.array(curves)                                            # (8, n_max)


CPA_N = [1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 50, 70, 100, 150, 200, 300, 400, 500, 700, 1000, 1500, 2000]


def evaluate_cpa(prep, n_list=CPA_N, n_shuffle=20, targets=range(common.N_TARGETS)):
    return np.array([cpa.cpa_rank_curve(prep.Xa_raw, prep.ua[:, t], prep.true_kb[t], n_list, n_shuffle)
                     for t in targets])


def full_key_recovery(prep, n_traces, method="cpa", model=None, label_type="id", seed=0):
    """Sequentially recover k0..k3 using only n_traces attack traces (earlier recovered keys feed later u)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(prep.Xa))[:n_traces]
    pt = prep.pt_a[idx]
    rec = np.zeros(4, dtype=np.int64)
    logp = predict_logp(model, prep.Xa[idx]) if method == "dl" else None
    for r in range(4):
        rks = np.tile(rec, (n_traces, 1))
        u = common.u_bytes(prep.cipher, pt, rks)
        word = 0
        for b in range(2):
            t = 2 * r + b
            if method == "cpa":
                g, _ = cpa.cpa_recover(prep.Xa_raw[idx], u[:, t])
            else:
                g = int(common.guess_scores(logp[:, t], u[:, t], label_type).sum(0).argmax())
            word |= g << (8 * b)
        rec[r] = word
    master = ciphers.speck_invert_schedule(rec) if prep.cipher == "speck" else \
        np.array([b for w in rec for b in (w & 0xFF, w >> 8)], dtype=np.uint8)
    return master, bool(np.array_equal(master, prep.master))
