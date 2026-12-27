"""Capture one ATmega328P at many clock phases, without touching the chip.

The Nano cannot set the phase between its ADC clock and the target clock, only re-draw it at random. This script
re-draws it --draws times and records a small random-key set at each phase, so that phase is the only thing that
changes. Every --repeat-every draws, a second set is recorded after an AVR reset but WITHOUT a new phase. These
repeats are the noise floor: differences between phases only mean something if they exceed it.

  python phase_sweep.py --name chip1 --draws 60 --n 1000

Writes data/sweep/<name>/draw_<i>_rep<j>.npz (traces as int8 = ADC value, i.e. float trace * 256). Running it again
with the same name adds draws. Analyse with analyze_sweep.py.
"""
import argparse
import glob
import os
import re
import time

import numpy as np

import capture
import ciphers
import paths

MAX_BAD = 50               # consecutive failed traces before a set is given up


def capture_set(scope, target, cipher, n, rng):
    """n verified random-key traces, or None if the target stops answering."""
    enc = ciphers.speck_encrypt if cipher == "speck" else ciphers.simon_encrypt
    capture.reset_avr(scope, target)
    target.simpleserial_write("c", bytearray([0 if cipher == "speck" else 1]))
    target.simpleserial_wait_ack()
    T, P, K, C = [], [], [], []
    bad = run = 0
    while len(T) < n:
        key = rng.integers(0, 256, 8, dtype=np.uint8)
        pt = rng.integers(0, 256, 4, dtype=np.uint8)
        target.simpleserial_write("k", bytearray(key.tobytes()))
        target.simpleserial_wait_ack()
        tr, ct = capture.capture_one(scope, target, key.tobytes(), pt)
        if tr is None or ct is None or bytes(ct) != bytes(enc(pt[None, :], key)[0]):
            bad += 1
            run += 1
            if run >= MAX_BAD:
                return None
            continue
        run = 0
        T.append(np.round(tr * 256).astype(np.int8))
        P.append(pt); K.append(key); C.append(np.frombuffer(bytes(ct), np.uint8))
    return dict(traces=np.stack(T), pt=np.stack(P), key=np.stack(K), ct=np.stack(C), rejects=bad)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="sweep name, e.g. chip1")
    ap.add_argument("--cipher", choices=["speck", "simon"], default="speck")
    ap.add_argument("--draws", type=int, default=60)
    ap.add_argument("--n", type=int, default=1000, help="traces per set")
    ap.add_argument("--repeat-every", type=int, default=5, help="repeat every k-th draw at the same phase (0 = never)")
    ap.add_argument("--seed", type=int, default=1000)
    args = ap.parse_args()

    out = os.path.join(paths.DATA, "sweep", args.name)
    os.makedirs(out, exist_ok=True)
    done = [int(re.search(r"draw_(\d+)_", os.path.basename(f)).group(1)) for f in glob.glob(os.path.join(out, "draw_*.npz"))]
    first = max(done) + 1 if done else 0
    if first:
        print(f"{out} has draws up to {first - 1}; adding to them")

    scope, target = capture.connect()
    t0, failed = time.time(), 0
    try:
        scope.adc.samples = 1000
        for d in range(first, first + args.draws):
            scope.reset_clock_phase()
            reps = 2 if args.repeat_every and (d - first) % args.repeat_every == 0 else 1
            for rep in range(reps):
                rng = np.random.default_rng([args.seed, d, rep])
                s = capture_set(scope, target, args.cipher, args.n, rng)
                if s is None:
                    failed += 1
                    print(f"draw {d} rep {rep}: target not answering, skipped", flush=True)
                    if failed >= 3:
                        raise SystemExit("three failed sets in a row: check the wiring and the firmware")
                    break
                failed = 0
                np.savez_compressed(os.path.join(out, f"draw_{d:03d}_rep{rep}.npz"), cipher=args.cipher, device="avr",
                                    name=args.name, draw=d, rep=rep, time=time.time(), **s)
                m = s["traces"].mean(0) / 256
                print(f"draw {d} rep {rep}: mean {m.mean():.3f} std {m.std():.3f} rejects {s['rejects']}  "
                      f"{(time.time() - t0) / 60:.1f} min", flush=True)
    finally:
        scope.dis(); target.dis()


if __name__ == "__main__":
    main()
