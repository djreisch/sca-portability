"""Shared data handling, leakage labels, trace perturbations and guessing-entropy evaluation.

Target intermediates: for round r in 0..3 and byte b in {0,1}, the new left word after the key XOR,
    v_{r,b} = u_{r,b} XOR k_{r,b},
where u is the key-independent part of round r (SPECK: (x>>>7)+y ; SIMON: y ^ f(x)) computed from the
plaintext and the (known / previously recovered) round keys k_0..k_{r-1}. Recovering k_0..k_3 yields
the full 64-bit master key for both ciphers.
"""
import numpy as np

import ciphers
import paths

N_TARGETS = 8                  # (round, byte) pairs: index = 2*r + b
HW = ciphers.HW
DATA_DIR = paths.DATA


def load(cipher, mode, device="cm0"):
    d = np.load(f"{DATA_DIR}/{cipher}_{device}_{mode}.npz")
    return {k: d[k] for k in ("traces", "pt", "key", "ct")}


def round_keys(cipher, keys):
    exp = ciphers.speck_expand if cipher == "speck" else ciphers.simon_expand
    return np.array([exp(k)[:4] for k in keys], dtype=np.int64)        # (N,4)


def u_values(cipher, pt, rks, upto=4):
    """u_{r} words (N, upto) given round keys rks (N,4) for the earlier rounds."""
    rnd = ciphers.speck_round if cipher == "speck" else ciphers.simon_round
    x, y = ciphers.block_words(pt)
    out = []
    for r in range(upto):
        out.append(ciphers.key_independent_part(cipher, x, y))
        if r < upto - 1:
            x, y = rnd(x, y, rks[:, r])
    return np.stack(out, 1)


def u_bytes(cipher, pt, rks):
    """(N, 8) key-independent bytes, index 2*r+b."""
    u = u_values(cipher, pt, rks)
    return np.stack([(u[:, t // 2] >> (8 * (t % 2))) & 0xFF for t in range(N_TARGETS)], 1)


def key_bytes(rks):
    """(N, 8) round-key bytes k_{r,b}, index 2*r+b."""
    return np.stack([(rks[:, t // 2] >> (8 * (t % 2))) & 0xFF for t in range(N_TARGETS)], 1)


def labels(cipher, data):
    """Identity labels (N,8) of the target intermediates under the true keys."""
    rks = round_keys(cipher, data["key"])
    return u_bytes(cipher, data["pt"], rks) ^ key_bytes(rks)


# ---------------- trace perturbations (ablations) ----------------
def desync(traces, max_shift, rng):
    """Shift each trace right by s ~ U[0, max_shift] (edge padded), like ASCAD's desync sets."""
    if max_shift <= 0:
        return traces
    out = np.empty_like(traces)
    s = rng.integers(0, max_shift + 1, len(traces))
    for i, si in enumerate(s):
        out[i, si:] = traces[i, : traces.shape[1] - si]
        out[i, :si] = traces[i, 0]
    return out


def add_noise(traces, sigma, rng):
    return traces if sigma <= 0 else traces + rng.normal(0, sigma, traces.shape).astype(traces.dtype)


# ---------------- guessing entropy ----------------
def key_rank_curve(scores_per_trace, true_key, n_max, n_shuffle=100, rng=None):
    """scores_per_trace: (N, 256) per-trace log-likelihood (or score) of each key guess.
    Returns mean rank (1 = correct key ranked first) after n = 1..n_max traces, averaged over shuffles."""
    rng = rng or np.random.default_rng(0)
    N = scores_per_trace.shape[0]
    n_max = min(n_max, N)
    ranks = np.zeros((n_shuffle, n_max))
    for s in range(n_shuffle):
        idx = rng.permutation(N)[:n_max]
        cum = np.cumsum(scores_per_trace[idx], axis=0)                # (n_max, 256)
        ranks[s] = (cum > cum[:, [true_key]]).sum(1) + 1
    return ranks.mean(0)


def guess_scores(logp, u, label_type):
    """Per-trace log-likelihood for each key guess g: logp[n, L(u_n ^ g)].
    logp: (N, C) log-probabilities over leakage classes; u: (N,) key-independent byte."""
    g = np.arange(256)
    v = u[:, None] ^ g[None, :]                                      # (N, 256)
    cls = HW[v] if label_type == "hw" else v
    return np.take_along_axis(logp, cls, axis=1)


def traces_to_ge(curve, thresh=1.0):
    """Smallest number of traces after which mean rank stays <= thresh (None if never)."""
    ok = curve <= thresh
    if not ok[-1]:
        return None
    bad = np.nonzero(~ok)[0]
    return 1 if len(bad) == 0 else int(bad[-1] + 2)
