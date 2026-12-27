"""Classical Correlation Power Analysis baseline (Hamming-weight model).

Per target (round r, byte b) and key guess g, hypothesis h_n = HW(u_n ^ g); score = max over samples of the
*signed* Pearson correlation. (With an XOR target, HW(u ^ ~g) = 8 - HW(u ^ g), so |corr| cannot separate a
key byte from its complement; the sign does.)
"""
import numpy as np

from common import HW


def cpa_corr(traces, u, n=None):
    """Correlation matrix (256, S) between HW(u^g) and traces[:n]."""
    T = traces[:n].astype(np.float64)
    u = u[:n]
    H = HW[u[:, None] ^ np.arange(256)[None, :]].astype(np.float64)   # (n,256)
    Tc = T - T.mean(0)
    Hc = H - H.mean(0)
    num = Hc.T @ Tc
    den = np.sqrt((Hc ** 2).sum(0)[:, None] * (Tc ** 2).sum(0)[None, :]) + 1e-12
    return num / den


def cpa_rank_curve(traces, u, true_key, n_list, n_shuffle=20, rng=None):
    """Mean rank of the true key byte vs number of traces (incremental CPA over random subsets)."""
    rng = rng or np.random.default_rng(0)
    out = np.zeros((n_shuffle, len(n_list)))
    for s in range(n_shuffle):
        idx = rng.permutation(len(traces))[: max(n_list)]
        T, uu = traces[idx], u[idx]
        for j, n in enumerate(n_list):
            if n < 3:
                out[s, j] = 128.5
                continue
            score = cpa_corr(T, uu, n).max(1)
            out[s, j] = (score > score[true_key]).sum() + 1
    return out.mean(0)


def cpa_recover(traces, u):
    score = cpa_corr(traces, u).max(1)
    return int(score.argmax()), score
