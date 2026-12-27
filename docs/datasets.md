# Datasets and the clock phase

The traces are not in the repository (about 1.3 GB). This page documents what was captured, so that the results can be
interpreted and the captures repeated. The scripts expect the files in `data/`, or in the folder named by `SCA_DATA`.

## Format

`data/{cipher}_{device}_{profile|attack}.npz`, written by `sca/capture.py`:

| array | shape | content |
|---|---|---|
| `traces` | (N, 1000), float32 | power samples, one per target clock cycle, starting at the trigger |
| `pt`, `ct` | (N, 4), uint8 | plaintext and ciphertext, `[x_lo, x_hi, y_lo, y_hi]` |
| `key` | (N, 8), uint8 | `[K0_lo, K0_hi, ..., K3_hi]` |

Profiling sets use a fresh random key per trace. Attack sets use one fixed key and are never used for training.
Every ciphertext is checked against the Python reference ciphers. The experiments use samples 0-299, which cover
rounds 1-4.

## The clock phase

**This is the most important thing to know before capturing.** The Nano draws a random phase between its ADC clock and
the target clock when the board powers up, and again on `scope.reset_clock_phase()`. The phase then stays fixed while the
board stays plugged in, including across `capture.py` runs. It samples once per cycle, so another phase does not shift
the trace: it changes its shape. Two sessions with different phases correlate at only 0.3-0.5, against more than 0.9997
within a session, and a model trained on one fails on the other.

- Never mix a profiling set from one session with an attack set from another, unless that is the experiment.
- After any replug or chip swap, run `sca/phase_match.py`. It re-draws the phase until a 150-trace mean matches a
  reference set.
- **Check the gain as well as the correlation.** A loose breadboard contact once gave a correlation of 0.989 but only
  0.80x the amplitude. A neighbouring phase bin reaches a correlation of about 0.995 with a gain of about 0.93.
- Another chip tops out slightly below the reference chip itself (about 0.995-0.997 against 0.997 or better). Chips with
  stock Uno fuses reach only about 0.99. For those, a threshold of 0 selects an adaptive mode: survey 30 draws, then accept
  the first draw within 0.002 of the best one that passes the gain check.

The logs of every phase match and capture of chips 4-13, and of most earlier captures, are in
`studies/speck-simon/results/logs/`.

## Phase sweeps

`sca/phase_sweep.py` writes `data/sweep/<name>/draw_<i>_rep<j>.npz`: one chip, one seating, a new random phase per draw.
The keys are random, so the sets can be used for attacks (ranks in key-offset space) and for profiling. Traces are stored
as int8; divide by 256 to get the float scale of the other sets. `rep1` repeats a draw at the same phase and gives the
noise floor. The phase itself cannot be set or read, so each draw is described by its correlation and gain against a
reference set.

## Captures

| file prefix | captured | profiling | attack |
|---|---|---|---|
| `{speck,simon}_cm0_*`   | 2026-11-07 (session 1) | 30k random-key | 10k, key `3a7c51e9d20b8f46` |
| `{speck,simon}_cm0s2_*` | 2026-11-16 (session 2) | 100k random-key | 10k, same key |
| `{speck,simon}_avr_*`   | 2026-11-19, ATmega328P chip #1 (one power-up) | 30k random-key (seeds 21/23) | 10k, same key (seeds 22/24) |
| `{speck,simon}_avr2_*`  | 2026-11-19, chip #2 (new power-up, phase matched) | 30k random-key (seeds 31/33) | 10k, same key (seeds 32/34) |
| `{speck,simon}_avr1b_*` | 2026-11-19, chip #1 re-seated (control, phase matched) | none | 10k, same key (seeds 42/44) |
| `{speck,simon}_avr2b_*` | 2026-11-19, chip #2 re-seated (control, phase matched to `speck_avr2_profile`, corr 0.9968) | none | 10k, same key (seeds 52/54) |
| `{speck,simon}_avr1c_*` | 2026-11-20, chip #1 re-seated a second time (phase matched, corr 0.9990/0.9985, gain 1.03/1.02) | none | 10k, same key (seeds 62/64) |
| `{speck,simon}_avr3_*`  | 2026-11-20, chip #3 = the Uno's own ATmega (stock Uno fuses, Optiboot; best phase match to chip 1 only corr 0.95-0.96, gain 0.71-0.73) | 30k random-key (seeds 71/73) | 10k, same key (seeds 72/74) |
| `{speck,simon}_avr3b_*` | 2026-11-21, chip #3 re-seated (phase matched to `speck_avr3_profile`, corr 0.9971, gain 1.05 after 10 draws; vs chip #1 still corr 0.95-0.96, gain 0.74-0.76) | none | 10k, same key (seeds 82/84) |
| `{speck,simon}_avr1d_*` | 2026-11-23, chip #1 after the Nano was rewired with soldered headers (phase matched to chip 1) | none | 10k, same key (seeds 92/94) |
| `{speck,simon}_avr4_*` | 2026-11-23, chip #4 (external-clock fuses E0/D9/FF, ISP; vs chip 1 corr 0.9957, gain 1.05) | 10k random-key (seeds 141/143) | 10k, same key (seeds 142/144) |
| `{speck,simon}_avr5_*` | 2026-11-23, chip #5 (external-clock fuses E0/D9/FF, ISP; vs chip 1 corr 0.9954, gain 0.98) | 10k random-key (seeds 151/153) | 10k, same key (seeds 152/154) |
| `{speck,simon}_avr6_*` | 2026-11-23, chip #6 (external-clock fuses E0/D9/FF, ISP; vs chip 1 corr 0.9970, gain 0.99) | 10k random-key (seeds 161/163) | 10k, same key (seeds 162/164) |
| `{speck,simon}_avr7_*` | 2026-11-23, chip #7 (external-clock fuses E0/D9/FF, ISP; vs chip 1 corr 0.9962, gain 0.98) | 10k random-key (seeds 171/173) | 10k, same key (seeds 172/174) |
| `{speck,simon}_avr8_*` | 2026-11-23, chip #8 (external-clock fuses E0/D9/FF, ISP; vs chip 1 corr 0.9973, gain 0.99) | 10k random-key (seeds 181/183) | 10k, same key (seeds 182/184) |
| `{speck,simon}_avr9_*` | 2026-11-23, chip #9 (stock Uno fuses FF/DE/FD + Optiboot, adaptive match; vs chip 1 corr 0.9889, gain 1.03) | 10k random-key (seeds 191/193) | 10k, same key (seeds 192/194) |
| `{speck,simon}_avr10_*` | 2026-11-23, chip #10 (stock Uno fuses FF/DE/FD + Optiboot, adaptive match; vs chip 1 corr 0.9919, gain 1.02) | 10k random-key (seeds 201/203) | 10k, same key (seeds 202/204) |
| `{speck,simon}_avr11_*` | 2026-11-24, chip #11 (stock Uno fuses FF/DE/FD + Optiboot, adaptive match; vs chip 1 corr 0.9916, gain 0.97) | 10k random-key (seeds 211/213) | 10k, same key (seeds 212/214) |
| `{speck,simon}_avr12_*` | 2026-11-24, chip #12 (stock Uno fuses FF/DE/FD + Optiboot, adaptive match; vs chip 1 corr 0.9907, gain 1.00) | 10k random-key (seeds 221/223) | 10k, same key (seeds 222/224) |
| `{speck,simon}_avr13_*` | 2026-11-24, chip #13 (stock Uno fuses FF/DE/FD + Optiboot, adaptive match; vs chip 1 corr 0.9894, gain 0.96) | 10k random-key (seeds 231/233) | 10k, same key (seeds 232/234) |

On the AVR about 8-9 % of samples clip at the ADC's upper rail (periodic clock spikes; the leaky points are not clipped),
and 13.6-14.4 % on chip 3. A round lasts about 50 samples.

The captures of the ten new chips differ in mean level: 0.174-0.189 for the external-clock chips, 0.135-0.146 for chips
9, 10 and 12, 0.221-0.225 for chips 11 and 13, and 0.285 for chip 3. Models transfer within, but not between, the two
stock-fuse groups.
