# SPECK/SIMON portability study: findings

All numbers are N̄ (attack traces until a key byte stays at rank 1, averaged over the 8 round-key bytes; bytes not
recovered within 2,000 traces count as 2,000). Results are mean ± std over 3 training seeds. "[k fail]" is the
number of the 24 byte attacks (8 bytes × 3 seeds) that did not converge. The full numbers are in `results/summary.txt`
(regenerate with `python make_figures.py summary`). Figures and LaTeX tables are in `paper/`.

Training recipe: 100 epochs with one-cycle learning rate. Training keeps the epoch with the best
validation key rank, not the lowest validation loss.

## 1. Clean traces (Table `main`, Fig. `main`)

| | SPECK HW | SPECK ID | SIMON HW | SIMON ID |
|---|---|---|---|---|
| CPA | 950 [2/8 fail] | | 912 [2/8 fail] | |
| MLP | 262±23 | 600±56 | **100±3** | 111±3 |
| CNN | 357±43 | 1003±61 [6] | 116±10 | 431±64 |
| Zaid-CNN (86k params) | 292±40 | **177±21** | 178±19 | 108±11 |
| GRU | 616±33 | fails | 329±59 | 1772 [16] |

- **Best on SPECK: Zaid-CNN with ID labels (177±21), 33% fewer traces than MLP-HW.** ID labels can win if the
  model is small and well regularised. The large MLP and CNN with ID labels overfit.
- On SIMON, MLP-HW, MLP-ID and Zaid-ID are statistically tied (100–111).
- Best-epoch statistics: the CNN peaks at epochs 14–20, then overfits. Selecting on validation rank catches this.
  The GRU still improves at epoch 80–94, so it is under-trained even at 100 epochs.

## 2. Gaussian noise (Fig. `noise`)

- SIMON: DL beats CPA at every noise level (σ=0.01: MLP 326 vs CPA 675).
- **SPECK: at σ=0.01 CPA (519) beats every DL model (756–823), and at σ=0.02 they tie (~1,200), but DL fails on
  11–12 of 24 bytes vs 2 for CPA.** The models train for the full 100 epochs, so under-training is an unlikely
  cause. The DL advantage on SPECK comes from fine-grained near-miss key separation, and that is what the
  noise destroys first.

## 3. Desynchronisation (Fig. `desync`)

- CPA fails completely at any shift (24/24 bytes, from 5 samples up).
- CNN and the new position-independent GP-CNN are unaffected up to 25 samples (SPECK ~260–280, SIMON ~95–103).
  They are even *better* than the clean CNN (357 on SPECK). Shift augmentation acts as a regulariser.
- MLP degrades steadily (SPECK 540→848). Zaid's desync variant is in between.
- **GP-CNN only trains with shift augmentation.** On aligned traces its validation accuracy stays at the HW
  majority class while the training loss falls (memorisation).

## 4. Transfer SPECK → SIMON (Fig. `transfer`)

- CNN: fine-tuning all layers halves the trace cost at every budget (1k: 668 vs 1328 from scratch; 10k: 153 vs
  262). Fine-tuning only the heads is worse than training from scratch. The features are useful but not
  cipher-agnostic. Zero-shot transfer fails on all bytes, as expected (different intermediate values).
- GP-CNN without augmentation: uninformative, because the source model does not train (see 3).
- GP-CNN with 5-sample shift augmentation (`gpcnn_d5`; its attack sets are also shifted by up to 5 samples):
  - The SPECK source model is good: 264±21, better than the clean CNN.
  - The position-independent model does **not** transfer better. Fine-tuning helps a little at 1k–2k, but those
    attacks still fail on 9–10 of 24 bytes. At 5k it ties scratch (408 vs 390).
  - At 10k fine-tuning hurts: 194±51 vs 121±5 from scratch.
  - Fine-tuning only the heads fails (all bytes fail at 1k–2k).
  - At 10k SIMON traces, GP-CNN trained from scratch (121) is the best transfer-stage model.
  - Conclusion: removing position-tied weights doesn't make the features cipher-agnostic. What transfers in the
    CNN is probably low-level preprocessing, not position-independent "leakage detectors".

## 5. Joint SPECK+SIMON model (Fig. `joint`)

- At 30k traces per cipher, one shared network matches two separate ones (MLP: SPECK 282 vs 262, SIMON 94 vs 100).
  That holds at half the total parameter count.
- At 2k–5k traces per cipher there is no consistent benefit from sharing. The joint model helps SIMON-MLP at 2k
  (436 vs 535) and is slightly worse elsewhere. **A shared trunk costs nothing at full
  budget, but it does not give a data-efficiency gain.**

## 6. Cross-session portability (Table `session`, Fig. `adapt`): the strongest result

Two capture sessions on the *same chip, same firmware, same key* were taken 9 days apart. The only difference is
that the Nano's ADC/target clock phase is redrawn at power-up.
- **Every model trained on one session fails on the other (573 of 576 byte attacks; both directions, all
  architectures, even with 100k profiling traces).** A sub-sample timing offset is enough to break a profiled
  attack.
- **Mixing both sessions fixes it.** 15k+15k works on both (SPECK MLP: 271 / 499). 30k+30k matches single-session
  performance on both sessions (287 / 228).
- More data in one session helps that session only (SPECK MLP on S2: 205 at 30k → 182 at 100k).
- **Few-shot adaptation:** fine-tuning a session-1 model on 500 session-2 traces recovers the key (SPECK ~900–1000,
  SIMON 510–800). Models trained from scratch on 500 traces fail on almost all bytes. With 5k traces the adapted
  SIMON CNN reaches 213 vs 735 from scratch. The MLP catches up from scratch at 5k.
- Implication: profile and attack in the *same* power-up, match the phase, or include several sessions in profiling.

## 7. Attribution (Fig. `attrib`)

Gradient saliency for each head lines up with the CPA leakage region: correlation with |CPA| is 0.60–0.78. Peaks are
within 0–1 samples for Zaid on SPECK, and within 0–10 for SIMON. On SIMON the saliency is sharper than CPA: the
models use a few cycles out of the broad CPA region.

## 8. Cross-device: three ATmega328P chips (Table `avr`, Figs. `avr`, `avr_adapt`; `avr.json`)

Chips 1, 2: factory-new ATmega328P-PU, external-clock fuses. Chip 3: the Uno's own ATmega, stock Uno fuses (crystal
oscillator amplifier + 2.7 V BOD on, Optiboot); its best phase match to chip 1 is only corr 0.95-0.96, gain 0.71-0.73,
so its trace shape differs. Attack sets: 1, 2, 3 (same session as that chip's profiling set), 1A and 1B (chip 1
re-seated twice), 2A (chip 2 re-seated), 3A (chip 3 re-seated 2026-11-21: corr 0.999 / gain 1.04 vs its own first capture, still 0.95-0.96 / 0.74-0.76 vs chip 1); 10k traces each, same key, phase matched after every swap. HW labels, 3 seeds.
Values are N̄_GE=1 for the MLP, SPECK / SIMON (heatmap = Fig. `avr`):

| trained on | 1 | 1A | 1B | 2 | 2A | 3 | 3A |
|---|---|---|---|---|---|---|---|
| chip 1 | 11 / 12 | 17 / 29 | 17 / 13 | 31 / 32 | 26 / 17 | fail / 1567 | fail / 1548 |
| chip 2 | 24 / 20 | 21 / 14 | 17 / 26 | 11 / 13 | 13 / 22 | 848 / 303 | 515 / 286 |
| chip 3 | fail / fail | fail / fail | fail / fail | fail / fail | fail / fail | 13 / 12 | 14 / 20 |
| 1+2 (15k+15k) | 12 / 12 | 14 / 15 | 16 / 13 | 11 / 15 | 15 / 19 | fail / 339 | fail / 363 |
| 1+3 (15k+15k) | 14 / 14 | 15 / 29 | 15 / 16 | 18 / 27 | 18 / 22 | 14 / 13 | 16 / 18 |
| 2+3 (15k+15k) | 19 / 21 | 16 / 16 | 16 / 30 | 13 / 19 | 14 / 23 | 13 / 13 | 15 / 20 |
| 1+2+3 (10k each) | 14 / 13 | 13 / 17 | 16 / 14 | 12 / 15 | 15 / 18 | 14 / 14 | 16 / 20 |

- The AVR is much easier: 11–16 traces on the same chip (MLP/CNN), versus 100–262 for HW models on the Cortex-M0.
- HW-CPA fails within 2k traces on every set; at most 1 SPECK byte is recovered.
- **High-byte CPA puzzle, explained (Hamming distance).** A HW(v_hi) model recovers the low byte of each round-key word
  (SPECK 2–5k traces) but not the high byte: HW(v_hi) still correlates at |r|≈0.26, yet a near-miss key (HD 2–4 from
  true) wins, leaving the true high byte at rank 12–25 (SPECK) / 2–4 (SIMON) at 10k. The 8-bit core writes the 16-bit
  word x'=u⊕k low-byte-then-high-byte through one register, so the high byte leaks the *transition* HW(v_hi ⊕ v_lo), not
  HW(v_hi). Re-running CPA with HW(v_hi ⊕ v_lo) (k_lo already recovered) gets the SIMON high bytes to rank 1 at 2–5k and
  moves the SPECK high bytes from rank ~17 to ~2. The DL nets learn the true leakage and never hit this. Script:
  `sca/avr_hd_cpa.py`.
- **Chips 1 ↔ 2: re-seating costs about as much as changing chips, but varies a lot.** Chip-1 MLP: chip 2 costs
  2.7–2.8×; re-seat A 1.5× / 2.4× (SPECK / SIMON), re-seat B 1.5× / 1.1×. The chip-1 SIMON models do better on 2A than
  on 2 (CNN 19 vs 82), so capture distance is not ordered by chip identity. Nothing between chips 1 and 2 fails
  outright (worst ≈6×, CNN SIMON chip 1 → chip 2). Answer to "is it just poor connections?": insertion/measurement-path
  variation is as large as the chip 1 ↔ 2 difference, but it does not explain chip 3.
- **Chip 3 behaves like a new capture session (all-or-nothing).** Chip-1/2/1+2 models fail on chip 3 (SPECK all bytes
  except chip-2 MLP 848 [2/24 fail]; SIMON MLPs 303–1567, CNNs fail 11–24/24); chip-3 models fail on every byte of every
  other set (all archs, both ciphers). The cause is the chip itself, not its fuses (§9). **Not a bad insertion:** re-seated chip 3 (3A) gives chip-3 MLP 14 / 20 (1.1-1.7x of 13 / 12),
  while every non-chip-3 model does as badly on 3A as on 3.
- **Multi-chip profiling:** chips 1+2 within 1.2× of the best single-chip model on all five chip-1/2 sets; all three
  chips (10k each) gives MLP 12–20, CNN 14–22 on all seven sets, within 1.3× of the model profiled on that chip alone.
- **Leave-one-chip-out:** an unseen chip is attacked about as well as by the single-chip model of the chip it resembles
  (1+3 → chip 2: 18–55; 2+3 → chip 1: 19–35, MLP/CNN), but 1+2 still fails on chip 3. A dissimilar extra chip neither
  helps nor hurts on an unseen one.
- Cortex-M0 → AVR: 864/864 byte attacks fail.
- **Adaptation** (chip-1 model fine-tuned on n target traces): chip 2, n=500 → 12–15 (SPECK) / 17–21 (SIMON) for MLP/CNN.
  Chip 3, where the unadapted model fails completely: n=500 → 25–40, n=5k → 15–20 (30k-chip-3 models: 12–16). From
  scratch, 500 traces fail on 12–24/24 bytes on either chip; at 5k scratch is still 1.3–6.5× worse.

- 1C (chip 1 after the Nano was rewired with soldered headers): chip-1 MLP 18 / 16, within the re-seat range, so the
  rewiring changed nothing.

## 9. Thirteen ATmega328P chips (Figs. `chips`, `chips_div`; `chips.json`, `chips_summary.json`)

Chips #4–#8: external-clock fuses (like 1, 2). Chips #9–#13: stock Uno fuses (like 3). 10k + 10k traces per cipher,
phase matched to chip 1. MLP, HW labels, 3 seeds, **10k profiling traces in total** per model, each model attacks all
13 chips. 168 models, 4.5 h. Numbers are N̄ (mean over 8 bytes, failed byte = 2000), mean over seeds.

- **Own chip:** 15–18 (SPECK), 15–22 (SIMON).
- **External-clock group, chip to chip:** median 33 / 34, the same as chips 1↔2.
- **Between fuse groups:** median 523–1117 (SPECK) / 280–626 (SIMON), depending on direction. The fuse setting matters.
- **Chip 3 is the chip, not the fuses.** No single-chip model gets below 1000 traces on chip 3, including the five
  stock-fuse ones. The chip-3 model fails on every byte of every chip except #6 (486 / 168). Chip 3's mean trace
  correlates 0.94–0.97 with every other chip (others 0.990–0.999), and its mean level is 0.285, outside the range
  of the other chips (0.135–0.225).
- **Two clusters in the stock-fuse chips:** {9, 10, 12} attack each other in 21–75 / 40–167 traces, and {11, 13} in
  27–33. Between the clusters the attack nearly fails (983–1912). The clusters match the capture's mean level
  (0.135–0.146 against 0.221–0.225). They are most likely two clock-phase bins, not silicon; this is not tested by
  capturing one chip in both bins.
- **Chip 6 anomaly:** the chip-6 model breaks #6 in 17 / 22 traces but fails on almost every other chip. Other
  external-clock models attack #6 in 18–52 (the chip-4 SPECK model needs 256). Chip 6's data look normal: corr
  0.997–0.999 to the other external-clock chips, and its profiling and attack sets agree at 0.9997. Unexplained.
- **Chip diversity at a fixed 10k budget** (unseen chips from the 12-chip pool, chip 3 separate):

  | chips | SPECK median (range) | SIMON median (range) | failed bytes | chip 3 median |
  |---|---|---|---|---|
  | 1 | 483 (–2000) | 300 (–2000) | 17% / 12% | 2000 / 1755 |
  | 2 | 33 (15–1533) | 37 (19–629) | 28 / 0 | 1274 / 896 |
  | 4 | 22 (15–970) | 25 (19–84) | 6 / 0 | 301 / 143 |
  | 8 | 22 (17–27) | 25 (21–31) | 0 / 0 | 374 / 248 |

  The only poor 4-chip draw (SPECK 970) is [2, 5, 6, 8], all external-clock chips. Chip 3 improves to 140–490 with
  4–8 chips (one SPECK draw still fails) but stays about 10× harder than the other chips.
- **Group models:**
  - groupE (#4–8): 16–46 on its own group; on the stock-fuse chips 365–1570 (SPECK) and 146–589 (SIMON).
  - groupS (#9–13), which spans both clusters: 24–64 on the external-clock chips; 315 / 144 on chip 3.
  - groupES (#4–13): 15–25 on all 12 chips other than chip 3, and 237 / 318 on chip 3.
  - So diversity in the profiling set matters more than matching the target's configuration.

## Caveats

- Main-stage CPA is one run, so it has no seed variance. Noise and desync CPA have per-seed attack-set
  perturbations.
- Only 3 seeds per configuration. Differences under ~1.5 std should be described as ties.
