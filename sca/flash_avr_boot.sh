#!/bin/sh
# Flash one ATmega328P-PU that still has the Uno (Optiboot) bootloader, sitting in the Uno's own socket.
# Keeps the stock Uno fuses (crystal oscillator, BOD 2.7 V, bootloader) - the stock-fuse group (#3, #9-#13).
# No capacitor on the Uno's RESET (the bootloader needs the auto-reset).
#   sh flash_avr_boot.sh CHIP_NUMBER [COM6]      -> appends to avr_flash_log.txt
set -e
CHIP=${1:?chip number}
PORT=${2:-COM6}
HERE="$(cd "$(dirname "$0")" && pwd)"
AD="$LOCALAPPDATA/Arduino15/packages/arduino/tools/avrdude/8.0.0-arduino1"
HEXDIR="$HERE/../firmware/simpleserial-speck-simon"   # avrdude.exe needs a plain relative name, so cd there
LOG="$HERE/../avr_flash_log.txt"
AVR="$AD/bin/avrdude.exe -C $AD/etc/avrdude.conf -c arduino -P $PORT -b 115200 -p m328p"
{
  echo "== chip #$CHIP  $(date '+%Y-%m-%d %H:%M')  (bootloader, stock fuses)"
  (cd "$HEXDIR" && $AVR -U flash:w:simpleserial-speck-simon-CW304.hex:i 2>&1) | grep -E "signature|verified|rror|mismatch"
} 2>&1 | tee -a "$LOG"
