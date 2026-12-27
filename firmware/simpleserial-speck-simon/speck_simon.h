#ifndef SPECK_SIMON_H
#define SPECK_SIMON_H
#include <stdint.h>

/* SPECK32/64 and SIMON32/64 (Beaulieu et al., 2013).
 * Byte conventions (shared with the Python side, sca/ciphers.py):
 *   block bytes: [x_lo, x_hi, y_lo, y_hi]      (x = left word, y = right word)
 *   key bytes:   [K0_lo, K0_hi, K1_lo, ..., K3_hi], K0 = first round key word
 */
#define SPECK_ROUNDS 22
#define SIMON_ROUNDS 32

void speck_expand(const uint8_t key[8], uint16_t rk[SPECK_ROUNDS]);
void speck_encrypt(uint8_t block[4], const uint16_t rk[SPECK_ROUNDS]);
void simon_expand(const uint8_t key[8], uint16_t rk[SIMON_ROUNDS]);
void simon_encrypt(uint8_t block[4], const uint16_t rk[SIMON_ROUNDS]);
#endif
