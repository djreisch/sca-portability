#!/bin/sh
# Flash one ATmega328P-PU at the Uno-as-ISP programming spot (Uno runs firmware/ArduinoISP_clk,
# D9 -> target pin 9 supplies the clock; 1 uF RESET-GND on the Uno). Writes the SPECK/SIMON CW304 firmware
# and the external-clock fuses used for chips 1, 2, 4-8 (lfuse 0xE0, hfuse 0xD9, efuse 0xFF).
#   sh flash_avr_isp.sh CHIP_NUMBER [COM6]      -> appends to avr_flash_log.txt
set -e
CHIP=${1:?chip number}
PORT=${2:-COM6}
HERE="$(cd "$(dirname "$0")" && pwd)"
AD="$LOCALAPPDATA/Arduino15/packages/arduino/tools/avrdude/8.0.0-arduino1"
HEXDIR="$HERE/../firmware/simpleserial-speck-simon"   # avrdude.exe needs a plain relative name, so cd there
LOG="$HERE/../avr_flash_log.txt"
AVR="$AD/bin/avrdude.exe -C $AD/etc/avrdude.conf -c stk500v1 -P $PORT -b 19200 -p m328p"
{
  echo "== chip #$CHIP  $(date '+%Y-%m-%d %H:%M')"
  echo "fuses before (lfuse hfuse efuse):"
  $AVR -U lfuse:r:-:h -U hfuse:r:-:h -U efuse:r:-:h 2>&1 | grep -E "^0x|rror"
  (cd "$HEXDIR" && $AVR -e -U flash:w:simpleserial-speck-simon-CW304.hex:i -U lfuse:w:0xE0:m -U hfuse:w:0xD9:m -U efuse:w:0xFF:m 2>&1) | grep -E "verified|rror|mismatch"
  echo "fuses after:"
  $AVR -U lfuse:r:-:h -U hfuse:r:-:h -U efuse:r:-:h 2>&1 | grep -E "^0x|rror"
} 2>&1 | tee -a "$LOG"
