/* Idle firmware for the ChipWhisperer-Nano's own STM32F030 target.
 * Flash this before using the Nano with an EXTERNAL target (e.g. the ATmega328P): it never initialises
 * any GPIO, so every pin stays in its reset state (input / high impedance) and the on-board chip does not
 * fight the external target on the shared UART, clock, reset and trigger lines.
 * Re-flash simpleserial-speck-simon-CWNANO.hex to go back to the on-board target.
 */
int main(void)
{
    for (;;) {
    }
}
