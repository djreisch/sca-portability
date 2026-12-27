#include "speck_simon.h"

#define ROR16(x, r) ((uint16_t)(((x) >> (r)) | ((x) << (16 - (r)))))
/* little-endian byte pair -> word; casts keep the shift unsigned on 16-bit-int targets (AVR) */
#define LE16(lo, hi) ((uint16_t)((uint16_t)(lo) | ((uint16_t)(hi) << 8)))
#define ROL16(x, r) ((uint16_t)(((x) << (r)) | ((x) >> (16 - (r)))))

/* ---------------- SPECK32/64: alpha = 7, beta = 2, m = 4 ---------------- */
void speck_expand(const uint8_t key[8], uint16_t rk[SPECK_ROUNDS])
{
    uint16_t l[SPECK_ROUNDS + 2];
    rk[0] = LE16(key[0], key[1]);
    l[0]  = LE16(key[2], key[3]);
    l[1]  = LE16(key[4], key[5]);
    l[2]  = LE16(key[6], key[7]);
    for (int i = 0; i < SPECK_ROUNDS - 1; i++) {
        l[i + 3]  = (uint16_t)((rk[i] + ROR16(l[i], 7)) ^ i);
        rk[i + 1] = (uint16_t)(ROL16(rk[i], 2) ^ l[i + 3]);
    }
}

void speck_encrypt(uint8_t block[4], const uint16_t rk[SPECK_ROUNDS])
{
    uint16_t x = LE16(block[0], block[1]);
    uint16_t y = LE16(block[2], block[3]);
    for (int i = 0; i < SPECK_ROUNDS; i++) {
        x = (uint16_t)((ROR16(x, 7) + y) ^ rk[i]);   /* round-1 target: x after key XOR */
        y = (uint16_t)(ROL16(y, 2) ^ x);
    }
    block[0] = x & 0xff; block[1] = x >> 8;
    block[2] = y & 0xff; block[3] = y >> 8;
}

/* ---------------- SIMON32/64: m = 4, z0 sequence ---------------- */
static const uint64_t Z0 = 0x19C3522FB386A45FULL; /* z0, bit i = z0[i] (62 bits) */

void simon_expand(const uint8_t key[8], uint16_t rk[SIMON_ROUNDS])
{
    for (int i = 0; i < 4; i++)
        rk[i] = LE16(key[2 * i], key[2 * i + 1]);
    for (int i = 4; i < SIMON_ROUNDS; i++) {
        uint16_t t = ROR16(rk[i - 1], 3) ^ rk[i - 3];
        t ^= ROR16(t, 1);
        rk[i] = (uint16_t)(~rk[i - 4] ^ t ^ ((Z0 >> ((i - 4) % 62)) & 1) ^ 3);
    }
}

void simon_encrypt(uint8_t block[4], const uint16_t rk[SIMON_ROUNDS])
{
    uint16_t x = LE16(block[0], block[1]);
    uint16_t y = LE16(block[2], block[3]);
    for (int i = 0; i < SIMON_ROUNDS; i++) {
        uint16_t t = x;
        /* round-1 target: new x = y ^ f(x) ^ k0 */
        x = (uint16_t)(y ^ (ROL16(x, 1) & ROL16(x, 8)) ^ ROL16(x, 2) ^ rk[i]);
        y = t;
    }
    block[0] = x & 0xff; block[1] = x >> 8;
    block[2] = y & 0xff; block[3] = y >> 8;
}
