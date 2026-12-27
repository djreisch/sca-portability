"""Capture SPECK32/64 / SIMON32/64 power traces from the ChipWhisperer-Nano (STM32F030 target).

Every returned ciphertext is checked against the Python reference implementation.

  python capture.py --program                     # flash firmware only
  python capture.py --cipher speck --n 30000 --mode profile --out ../data/speck_profile.npz
  python capture.py --cipher speck --n 5000  --mode attack  --out ../data/speck_attack.npz
  python capture.py --cipher speck --n 10 --mode smoke     # quick look (prints trace stats)

Profiling sets use a fresh random key per trace (as in ASCAD); attack sets use one fixed secret key.
"""
import argparse
import os
import time

import numpy as np
import chipwhisperer as cw

import ciphers

HERE = os.path.dirname(os.path.abspath(__file__))
FW = os.path.join(HERE, "..", "firmware")
HEX = os.path.join(FW, "simpleserial-speck-simon", "simpleserial-speck-simon-CWNANO.hex")
IDLE_HEX = os.path.join(FW, "nano-idle", "nano-idle-CWNANO.hex")   # parks the Nano's own STM32 (external targets)
ATTACK_KEY = bytes.fromhex("3a7c51e9d20b8f46")   # fixed "secret" key for attack sets


def connect():
    scope = cw.scope()
    target = cw.target(scope)
    scope.default_setup()
    return scope, target


def program(scope, hex_path=HEX):
    cw.program_target(scope, cw.programmers.STM32FProgrammer, hex_path)


def reset_avr(scope, target, wait=3.0):
    """Reset the external ATmega328P through nRST and wait for its firmware to start. A chip taken from an
    Arduino Uno keeps the Optiboot bootloader, which listens for ~1 s (16 MHz) = ~2 s (7.5 MHz) after an
    external reset before jumping to our firmware; commands sent earlier would go to the bootloader."""
    scope.io.nrst = "low"
    time.sleep(0.05)
    scope.io.nrst = "high_z"
    time.sleep(wait)
    target.flush()


def capture_one(scope, target, key, pt):
    scope.arm()
    target.simpleserial_write("p", bytearray(pt))
    if scope.capture():
        return None, None
    ct = target.simpleserial_read("r", 4)
    return np.array(scope.get_last_trace(), dtype=np.float32), ct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cipher", choices=["speck", "simon"], default="speck")
    ap.add_argument("--mode", choices=["profile", "attack", "smoke"], default="smoke")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--samples", type=int, default=0, help="ADC samples per trace (0 = keep default)")
    ap.add_argument("--out", default="")
    ap.add_argument("--program", action="store_true", help="flash SPECK/SIMON onto the Nano's STM32F030")
    ap.add_argument("--program-idle", action="store_true",
                    help="flash the idle firmware onto the Nano's STM32F030 (do this before wiring an external target)")
    ap.add_argument("--device", choices=["cm0", "avr", "stm32ext"], default="cm0",
                    help="target being captured; avr = external ATmega328P (flashed separately with avrdude); "
                         "stm32ext = external STM32F030F4P6 core board running the CWNANO hex "
                         "(flashed separately with flash_stm32_serial.py)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    scope, target = connect()
    try:
        if args.program_idle:
            program(scope, IDLE_HEX)
            print("Nano STM32 parked (idle firmware). Connect the external target now.")
            return
        if args.program:
            if args.device != "cm0":
                raise SystemExit("--program only flashes the Nano's STM32; flash external targets separately "
                                 "(AVR: avrdude, STM32 core board: flash_stm32_serial.py; see README)")
            program(scope)
            time.sleep(0.5)
        if args.device == "avr":
            reset_avr(scope, target)
        elif args.device == "stm32ext":
            reset_avr(scope, target, wait=0.3)    # same nRST pulse; no bootloader delay (BOOT0 must be 0)
        if args.mode == "smoke" and args.program and args.n == 0:
            return
        if args.samples:
            scope.adc.samples = args.samples
        print("scope:", type(scope).__name__, "samples =", scope.adc.samples, "clk =", getattr(scope.io, "clkout", "?"), "adc_clk =", getattr(scope.adc, "clk_freq", "?"))

        rng = np.random.default_rng(args.seed)
        enc = ciphers.speck_encrypt if args.cipher == "speck" else ciphers.simon_encrypt
        target.simpleserial_write("c", bytearray([0 if args.cipher == "speck" else 1]))
        target.simpleserial_wait_ack()

        N = args.n
        traces, pts, keys, cts = [], [], [], []
        key = ATTACK_KEY
        if args.mode == "attack":
            target.simpleserial_write("k", bytearray(key)); target.simpleserial_wait_ack()
        bad = 0
        t0 = time.time()
        while len(traces) < N:
            if args.mode != "attack":
                key = rng.integers(0, 256, 8, dtype=np.uint8).tobytes()
                target.simpleserial_write("k", bytearray(key)); target.simpleserial_wait_ack()
            pt = rng.integers(0, 256, 4, dtype=np.uint8)
            tr, ct = capture_one(scope, target, key, pt)
            if tr is None or ct is None:
                bad += 1
                continue
            ref = enc(pt[None, :], np.frombuffer(key, np.uint8))[0]
            if bytes(ct) != bytes(ref):
                bad += 1
                if bad < 5:
                    print("ciphertext mismatch", bytes(ct).hex(), bytes(ref).hex())
                continue
            traces.append(tr); pts.append(pt); keys.append(np.frombuffer(key, np.uint8)); cts.append(np.frombuffer(bytes(ct), np.uint8))
            if len(traces) % 2000 == 0:
                rate = len(traces) / (time.time() - t0)
                print(f"{len(traces)}/{N}  {rate:.0f} traces/s  rejects={bad}", flush=True)

        T = np.stack(traces)
        print(f"captured {T.shape}, rejects={bad}, mean={T.mean():.4f} std={T.std():.4f}, "
              f"min={T.min():.3f} max={T.max():.3f}, trig_count={getattr(scope.adc, 'trig_count', 'n/a')}")
        if args.out:
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            np.savez_compressed(args.out, traces=T, pt=np.stack(pts), key=np.stack(keys), ct=np.stack(cts),
                                cipher=args.cipher, mode=args.mode, device=args.device)
            print("saved", args.out)
    finally:
        scope.dis(); target.dis()


if __name__ == "__main__":
    main()
