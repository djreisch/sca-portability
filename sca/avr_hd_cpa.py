"""High-byte CPA puzzle on the AVR: HW(v_hi) vs Hamming-distance HW(v_hi ^ v_lo), with final ranks and
the identity of the winning (ghost) key under the plain HW model."""
import numpy as np
import common, cpa

HWv = common.HW
WIN = slice(0, 300)
NS = 20


def rank_at(T, u, true_k, n, rng):
    """mean rank of true_k over NS subsets of n traces."""
    ranks = []
    for _ in range(NS):
        idx = rng.permutation(len(T))[:n]
        score = cpa.cpa_corr(T[idx], u[idx].astype(np.uint8)).max(1)
        ranks.append(int((score > score[true_k]).sum()) + 1)
    return np.mean(ranks)


def first_rank1(T, u, true_k, rng, ns_list=(100, 200, 500, 1000, 2000, 5000, 10000)):
    for n in ns_list:
        if rank_at(T, u, true_k, n, rng) <= 1.0:
            return n
    return None


for cipher in ("speck", "simon"):
    d = common.load(cipher, "attack", "avr")
    T = d["traces"][:, WIN].astype(np.float64)
    rks = common.round_keys(cipher, d["key"])
    u = common.u_bytes(cipher, d["pt"], rks)
    v = u ^ common.key_bytes(rks)
    kb = common.key_bytes(rks)[0]
    print(f"\n=== {cipher.upper()}  (chip-1 AVR attack set, 10k traces, window 0:300) ===")
    for r in range(4):
        rng = np.random.default_rng(1)
        tlo, thi = 2 * r, 2 * r + 1
        # low byte, plain HW
        lo_rank = rank_at(T, u[:, tlo], kb[tlo], 10000, np.random.default_rng(1))
        lo_n1 = first_rank1(T, u[:, tlo], kb[tlo], np.random.default_rng(1))
        # high byte, plain HW: final rank + which key wins + its HD from true
        score_hw = np.abs(cpa.cpa_corr(T, u[:, thi].astype(np.uint8))).max(1)  # unsigned, to see ghost
        top = int(score_hw.argmax())
        hd_top = int(HWv[top ^ int(kb[thi])])
        hi_rank_hw = rank_at(T, u[:, thi], kb[thi], 10000, np.random.default_rng(1))
        # high byte, Hamming-distance HW(v_hi ^ v_lo) = CPA on u' = u_hi ^ v_lo
        u_hd = (u[:, thi] ^ v[:, tlo]).astype(np.uint8)
        hi_rank_hd = rank_at(T, u_hd, kb[thi], 10000, np.random.default_rng(1))
        hi_n1_hd = first_rank1(T, u_hd, kb[thi], np.random.default_rng(1))
        print(f" round {r}:")
        print(f"   low  byte  HW:  rank@10k={lo_rank:4.1f}  rank1@{lo_n1}")
        print(f"   high byte  HW:  rank@10k={hi_rank_hw:4.1f}  (ghost key HD{hd_top} from true)  <- fails")
        print(f"   high byte  HD:  rank@10k={hi_rank_hd:4.1f}  rank1@{hi_n1_hd}")
