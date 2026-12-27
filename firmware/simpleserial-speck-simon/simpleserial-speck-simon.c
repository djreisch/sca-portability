/* SimpleSerial target running SPECK32/64 or SIMON32/64 for profiled SCA.
 *   'c' 1 byte : select cipher (0 = SPECK32/64, 1 = SIMON32/64)
 *   'k' 8 bytes: set key (round keys expanded here, outside the trigger window)
 *   'p' 4 bytes: encrypt block; trigger is high only during encryption; replies 'r' 4 bytes
 */
#include "hal.h"
#include <stdint.h>
#include "simpleserial.h"
#include "speck_simon.h"

static uint8_t  cipher = 0;
static uint8_t  key[8];
static uint16_t rk_speck[SPECK_ROUNDS];
static uint16_t rk_simon[SIMON_ROUNDS];

static uint8_t set_cipher(uint8_t *c, uint8_t len)
{
    cipher = c[0] ? 1 : 0;
    return 0x00;
}

static uint8_t set_key(uint8_t *k, uint8_t len)
{
    for (int i = 0; i < 8; i++) key[i] = k[i];
    speck_expand(key, rk_speck);
    simon_expand(key, rk_simon);
    return 0x00;
}

static uint8_t encrypt(uint8_t *pt, uint8_t len)
{
    uint8_t blk[4] = {pt[0], pt[1], pt[2], pt[3]};
    trigger_high();
    if (cipher == 0) speck_encrypt(blk, rk_speck);
    else             simon_encrypt(blk, rk_simon);
    trigger_low();
    simpleserial_put('r', 4, blk);
    return 0x00;
}

int main(void)
{
    platform_init();
    init_uart();
    trigger_setup();
    simpleserial_init();
    simpleserial_addcmd('c', 1, set_cipher);
    simpleserial_addcmd('k', 8, set_key);
    simpleserial_addcmd('p', 4, encrypt);
    while (1)
        simpleserial_get();
}
