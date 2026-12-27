# Hardware: building, wiring and flashing

The commands are for Windows PowerShell unless noted. The capture code itself is plain Python.

## Building the firmware

`firmware/simpleserial-speck-simon` runs SPECK32/64 or SIMON32/64, selected at runtime. Prebuilt `.hex` files are
included. To rebuild, put these in one folder whose path has no spaces, and point `SCA_TOOLCHAIN` at it (default
`%LOCALAPPDATA%\sca-toolchain`):

- `armgcc\`: the Arm GNU toolchain (14.2 was used)
- `chipwhisperer\`: a clone of [newaetech/chipwhisperer](https://github.com/newaetech/chipwhisperer) (only
  `firmware/mcu` is needed)

The script also expects GNU make from MSYS2 in `C:\msys64`, and avr-gcc from an Arduino IDE install for the AVR.

```powershell
cd firmware\simpleserial-speck-simon
powershell -ExecutionPolicy Bypass -File build.ps1                                      # Nano's own Cortex-M0
powershell -ExecutionPolicy Bypass -File build.ps1 -Platform CW304                      # ATmega328P, 7.5 MHz
powershell -ExecutionPolicy Bypass -File build.ps1 -Platform CWNANO -Src ..\nano-idle   # idle firmware
```

Rebuilding with another compiler version can change the instruction sequence, and with it the leakage.

## Cortex-M0: the Nano's on-board target

No wiring is needed.

```powershell
cd sca
python capture.py --program --mode smoke --n 10
python capture.py --cipher speck --mode profile --n 30000 --samples 1000 --seed 1 --out ..\data\speck_cm0_profile.npz
python capture.py --cipher speck --mode attack  --n 10000 --samples 1000 --seed 2 --out ..\data\speck_cm0_attack.npz
```

Repeat with `--cipher simon`. Byte conventions: block `[x_lo, x_hi, y_lo, y_hi]`, key `[K0_lo, K0_hi, ..., K3_hi]`
(K0 = first round key). Attack sets use the fixed test key `3a7c51e9d20b8f46`.

## ATmega328P on a breadboard

![Wiring between the ATmega328P-PU and the Nano's 20-pin header](images/avr_wiring.png)

Vector version: [avr_wiring.svg](../studies/speck-simon/paper/figures/avr_wiring.svg). Photo of the finished build:
[setup.jpg](../studies/speck-simon/paper/figures/setup.jpg).

The Nano supplies 3.3 V, a 7.5 MHz clock (into XTAL1), the UART and the trigger. Its own STM32 is parked with an idle
firmware so that it does not drive the shared lines. The UART runs at 38400 baud (actual 39062, +1.7 %).

| ATmega328P-PU pin | Connect to | Nano 20-pin |
|---|---|---|
| 7 VCC, 20 AVCC | 3.3 V through a 51 ohm shunt; Nano MEASURE on the chip side of the shunt | 3 or 18 (+3.3 V) |
| 8, 22 GND | GND | 2, 17 or 19 |
| 9 XTAL1 | clock out HS2 (7.5 MHz); no crystal | 6 |
| 2 RXD | UART TX from the Nano (TIO2) | 12 |
| 3 TXD | UART RX into the Nano (TIO1) | 10 |
| 23 PC0 | trigger input (TIO4) | 16 |
| 1 RESET | nRST, plus a 9.1 k pull-up to 3.3 V (10 k is fine) | 5 |

- Header numbering follows the
  [ChipWhisperer 20-pin connector docs](https://chipwhisperer.readthedocs.io/en/latest/Capture/20-pin-connector.html).
- MEASURE is the 3-pin footprint JP2 beside the J5 SMA: **pin 2 (middle) is the signal, pins 1 and 3 are GND**
  (schematic rev 04). Connect pin 2 to the chip side of the shunt and pin 1 or 3 to GND.
- The docs say to drive VREF (pin 8) with the I/O voltage. On rev 04 it has no net, so tying it to 3.3 V is optional.
- Leave Nano pins 1, 4, 7, 9, 11, 13, 14, 15 and 20 and AVR pins 10 and 21 unconnected.
- **Do not fit decoupling capacitors** on VCC or AVCC: they filter out the leakage.

### Programming with external-clock fuses (chips 1, 2, 4-8)

An Arduino Uno acts as the ISP programmer.

1. With no capacitor fitted, upload `firmware/ArduinoISP_clk/ArduinoISP_clk.ino` to the Uno. This is the stock
   ArduinoISP example plus an 8 MHz square wave on D9, with the heartbeat LED moved to D6. Chips sold "with Uno
   bootloader" expect a 16 MHz crystal, so they need an external clock before ISP works.
2. Put the new chip on a *separate* breadboard powered from the Uno: 5 V to pins 7 and 20, GND to 8 and 22, D13 to 19
   (SCK), D12 to 18 (MISO), D11 to 17 (MOSI), D10 to 1 (RESET), D9 to 9 (XTAL1). Fit a capacitor between the Uno's
   RESET and GND to stop it resetting when avrdude connects (1 uF works; 10 uF is usual).
   **Never connect this 5 V breadboard to the Nano's 3.3 V.**
3. In Git Bash, run `sh sca/flash_avr_isp.sh CHIP_NUMBER COMx`. It writes the firmware and sets lfuse 0xE0 (external
   clock, no /8 divider), hfuse 0xD9 (no bootloader) and efuse 0xFF (brown-out detector off), then reads them back.
   A fuse read of 00/00/00 means no clock or no contact. From now on the chip only runs with a clock on XTAL1.
4. Remove the capacitor before uploading anything to the Uno itself.

### Programming with the stock Uno fuses (chips 3, 9-13)

Put the chip in the **Uno's own socket**, remove the capacitor, and run `sh sca/flash_avr_boot.sh CHIP_NUMBER COMx`.
This uploads the same firmware through the bootloader and keeps the stock fuses. On the breadboard the chip is clocked by
driving XTAL1 with no crystal fitted; this worked on all six chips, but the datasheet does not guarantee it.
`capture.py --device avr` waits 3 s after reset so that the bootloader can hand over.

Both scripts look for avrdude in the Arduino IDE's package folder; edit the path if your version differs.

### Capturing

```powershell
cd sca
python capture.py --program-idle        # park the Nano's STM32 first, then wire up the AVR
python capture.py --device avr --cipher speck --mode smoke --n 10 --samples 1000
```

The first chip becomes the reference that later chips are phase-matched to:

```powershell
python capture.py --device avr --cipher speck --mode profile --n 30000 --samples 1000 --seed 21 --out ..\data\speck_avr_profile.npz
```

For further chips, use `capture_chip.ps1`, which phase-matches and then captures all four sets. Set `SCA_PYTHON` if
`python` is not the right interpreter.

```powershell
.\capture_chip.ps1 -Chip 4 -Group E                           # external-clock fuses
.\capture_chip.ps1 -Chip 9 -Group S -Thresh 0 -Tries 120      # stock fuses: adaptive match
```

To record one chip at many clock phases (see [datasets.md](datasets.md)), without phase matching first:

```powershell
python phase_sweep.py --name chip1 --draws 60 --n 1000
python analyze_sweep.py chip1
```

After a swap the Nano may take a few seconds to enumerate again; retry if it reports "Could not find ChipWhisperer".
To go back to the on-board target, disconnect the AVR and run `python capture.py --program --mode smoke --n 10`.

## External STM32F030F4P6 board (untested)

The Nano's target is an STM32F030F4P6, so the unchanged `CWNANO` hex should run on a cheap core board, which would allow
a cross-device study on the Cortex-M0. **The code below exists but has never been run on hardware.**

| STM32F030F4P6 pin (TSSOP-20) | Connect to | Nano 20-pin |
|---|---|---|
| 2 PF0/OSC_IN | clock out HS2 (7.5 MHz) | 6 |
| 18 PA10 (USART1 RX) | UART TX from the Nano (TIO2) | 12 |
| 17 PA9 (USART1 TX) | UART RX into the Nano (TIO1) | 10 |
| 13 PA7 | trigger input (TIO4) | 16 |
| 4 NRST | nRST | 5 |
| 15 VSS | GND | 2, 17 or 19 |
| 16 VDD, 5 VDDA | 3.3 V through a 51 ohm shunt; MEASURE on the chip side | 3 |
| 1 BOOT0 | GND to run; 3.3 V only while flashing | - |

Remove the board's crystal and load capacitors, its 3.3 V decoupling capacitors, and the regulator from the supply path.
Do not flash through the Nano: its programmer drives BOOT0 and nRST, which it shares with its own STM32. Use a 3.3 V
USB-serial adapter and `python flash_stm32_serial.py COMx` instead, then capture with `--device stm32ext`.
