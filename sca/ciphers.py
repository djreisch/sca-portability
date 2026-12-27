"""Reference SPECK32/64 and SIMON32/64 in numpy (vectorised over blocks).

Byte conventions match the firmware (firmware/simpleserial-speck-simon):
  block bytes [x_lo, x_hi, y_lo, y_hi], key bytes [K0_lo, K0_hi, ..., K3_hi], K0 = round key 0.
"""
import numpy as np

M16 = 0xFFFF
SPECK_ROUNDS, SIMON_ROUNDS = 22, 32
Z0 = "11111010001001010110000111001101111101000100101011000011100110"


def ror(x, r): return ((x >> r) | (x << (16 - r))) & M16
def rol(x, r): return ((x << r) | (x >> (16 - r))) & M16


def key_words(key):           # key: 8 bytes -> [K0, K1, K2, K3]
    k = np.asarray(key, dtype=np.int64)
    return [int(k[2 * i] | (k[2 * i + 1] << 8)) for i in range(4)]


def block_words(pt):          # pt: (N,4) uint8 -> x, y (int64 arrays)
    p = np.asarray(pt, dtype=np.int64)
    return p[:, 0] | (p[:, 1] << 8), p[:, 2] | (p[:, 3] << 8)


def words_to_block(x, y):
    return np.stack([x & 0xFF, x >> 8, y & 0xFF, y >> 8], axis=1).astype(np.uint8)


# ---------------- SPECK ----------------
def speck_expand(key):
    K = key_words(key)
    rk, l = [K[0]], K[1:]
    for i in range(SPECK_ROUNDS - 1):
        l.append(((rk[i] + ror(l[i], 7)) & M16) ^ i)
        rk.append(rol(rk[i], 2) ^ l[i + 3])
    return rk


def speck_invert_schedule(rk4):
    """Master key bytes from the first four round keys k0..k3 (full-key recovery)."""
    l3 = [rk4[i + 1] ^ rol(rk4[i], 2) for i in range(3)]          # l_{i+3}
    l = [rol(((l3[i] ^ i) - rk4[i]) & M16, 7) for i in range(3)]   # l_i
    words = [rk4[0]] + l
    return np.array([b for w in words for b in (w & 0xFF, w >> 8)], dtype=np.uint8)


def speck_round(x, y, k):
    x = ((ror(x, 7) + y) & M16) ^ k
    y = rol(y, 2) ^ x
    return x, y


def speck_encrypt(pt, key, rounds=SPECK_ROUNDS):
    x, y = block_words(pt)
    for k in speck_expand(key)[:rounds]:
        x, y = speck_round(x, y, k)
    return words_to_block(x, y)


# ---------------- SIMON ----------------
def simon_expand(key):
    rk = key_words(key)
    for i in range(4, SIMON_ROUNDS):
        t = ror(rk[i - 1], 3) ^ rk[i - 3]
        t ^= ror(t, 1)
        rk.append((~rk[i - 4] & M16) ^ t ^ int(Z0[(i - 4) % 62]) ^ 3)
    return rk


def simon_f(x):
    return (rol(x, 1) & rol(x, 8)) ^ rol(x, 2)


def simon_round(x, y, k):
    return y ^ simon_f(x) ^ k, x


def simon_encrypt(pt, key, rounds=SIMON_ROUNDS):
    x, y = block_words(pt)
    for k in simon_expand(key)[:rounds]:
        x, y = simon_round(x, y, k)
    return words_to_block(x, y)


# ---------------- leakage targets ----------------
def round_inputs(cipher, pt, rk_known):
    """State (x, y) entering round len(rk_known) (0-based), given recovered earlier round keys."""
    x, y = block_words(pt)
    rnd = speck_round if cipher == "speck" else simon_round
    for k in rk_known:
        x, y = rnd(x, y, k)
    return x, y


def key_independent_part(cipher, x, y):
    """u such that the round's new left word is x' = u ^ k (the leakage target)."""
    if cipher == "speck":
        return (ror(x, 7) + y) & M16
    return y ^ simon_f(x)


HW = np.array([bin(i).count("1") for i in range(256)], dtype=np.int64)


def self_test():
    key = [0x00, 0x01, 0x08, 0x09, 0x10, 0x11, 0x18, 0x19]
    sp = words_to_block(np.array([0x6574]), np.array([0x694C]))
    si = words_to_block(np.array([0x6565]), np.array([0x6877]))
    c1, c2 = speck_encrypt(sp, key), simon_encrypt(si, key)
    got1 = tuple(int(v[0]) for v in block_words(c1))
    got2 = tuple(int(v[0]) for v in block_words(c2))
    assert got1 == (0xA868, 0x42F2), ("SPECK", [hex(v) for v in got1])
    assert got2 == (0xC69B, 0xE9BB), ("SIMON", [hex(v) for v in got2])
    assert list(speck_invert_schedule(speck_expand(key)[:4])) == key
    z = int(Z0[::-1], 2)
    return z


if __name__ == "__main__":
    z = self_test()
    print("SPECK/SIMON test vectors OK; schedule inversion OK; Z0 as C uint64 = 0x%016X" % z)
