"""Re-draw the CW-Nano clock phase until the external AVR's mean SPECK trace matches a reference set.
usage: phase_match.py REF.npz THRESH MAX_TRIES [MIN_GAIN]
MIN_GAIN (default 0) rejects the neighbouring phase bin, which also reaches corr ~0.995 but with gain ~0.93
and a lower mean (seen on chips 1, 4, 7).
THRESH = 0: adaptive. Survey 30 draws, then accept the first draw within 0.002 of the survey's best (among draws
with gain >= MIN_GAIN). Used for stock-fuse chips, whose best reachable match to chip 1 varies per chip."""
import sys
import numpy as np
import capture

ref_path, thr, tries = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
min_gain = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
ref = np.load(ref_path)["traces"][:5000].mean(0)
scope, target = capture.connect()
scope.adc.samples = 1000
rng = np.random.default_rng(5)


def mean_trace(n=150):
    target.simpleserial_write("c", bytearray([0])); target.simpleserial_wait_ack()
    tr = []
    while len(tr) < n:
        key = rng.integers(0, 256, 8, dtype=np.uint8).tobytes()
        target.simpleserial_write("k", bytearray(key)); target.simpleserial_wait_ack()
        t, ct = capture.capture_one(scope, target, key, rng.integers(0, 256, 4, dtype=np.uint8))
        if t is not None and ct is not None:
            tr.append(t)
    return np.mean(tr, 0)


SURVEY, TOL = 30, 0.002      # THRESH = 0 -> adaptive: survey 30 draws, then accept within TOL of the survey's best
adaptive = thr <= 0
best = -1
best_ok = -1                 # best corr among draws whose gain passes MIN_GAIN
try:
    for i in range(tries):
        if i:
            scope.reset_clock_phase()
        capture.reset_avr(scope, target)
        m = mean_trace()
        r = np.corrcoef(m, ref)[0, 1]
        gain = np.polyfit(ref, m, 1)[0]          # ~1.0 good; <0.9 suggests a loose contact
        best = max(best, r)
        print(f"try {i}: corr {r:.5f}  gain {gain:.3f}  mean {m.mean():.3f}", flush=True)
        if r >= best:
            np.save(ref_path.replace(".npz", "") + "_lastbest_mean.npy", m)
        if adaptive:
            if i < SURVEY:
                if gain >= min_gain:
                    best_ok = max(best_ok, r)
                if i == SURVEY - 1:
                    thr = best_ok - TOL
                    print(f"survey done: best {best_ok:.5f} (gain >= {min_gain}); accepting corr >= {thr:.5f}", flush=True)
                continue
        if r >= thr and gain >= min_gain:
            print("MATCHED"); break
    else:
        print(f"no match; best {best:.5f}")
finally:
    scope.dis(); target.dis()
