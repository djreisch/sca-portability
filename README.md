# sca-portability

Portability of profiled power side-channel attacks across devices, capture sessions and measurement setups.

A profiled side-channel attack trains a model on traces from a device you control, then uses it to recover the key
from another one. Published results often profile and attack the *same* device in the *same* session. This repository
studies what happens when that assumption is dropped, and what it costs to fix it.

![13-chip portability matrix: rows are the profiled chip, columns the attacked chip](studies/speck-simon/paper/figures/chips.png)

## The first study: SPECK and SIMON

SPECK32/64 and SIMON32/64 on an ARM Cortex-M0 (STM32F030) and on thirteen 8-bit ATmega328P chips, captured with a
ChipWhisperer-Nano. "Traces" means attack traces per key byte until the correct byte stays ranked first.

- **A new capture session breaks the attack.** Same chip, firmware and key, but the sampling-clock phase is re-drawn
  at power-up: 573 of 576 byte attacks fail. Profiling on both sessions, or fine-tuning on 500 new traces, fixes it.
- **Re-seating a chip can cost about as much as swapping it.** Up to 2.4x more traces for the same chip after
  re-insertion, against 2.8x for a second, identically configured chip.
- **Chip diversity beats traces per chip.** With 10,000 profiling traces in total, a model profiled on one chip needs
  a median of 483 (SPECK) or 300 (SIMON) traces on an unseen chip. Spread over eight chips, the *worst* unseen chip
  needs 27 or 31. One outlier chip stays about ten times harder.
- **On clean traces from one session,** the best networks need 5-9x fewer traces than correlation power analysis (CPA).

The full write-up is in [paper.pdf](studies/speck-simon/paper/paper.pdf), with a shorter summary in
[FINDINGS.md](studies/speck-simon/FINDINGS.md).

## Layout

```
sca/                    capture, models, training, evaluation and analysis (Python)
  capture.py              capture traces from the Nano; every ciphertext is checked against ciphers.py
  phase_match.py          re-draw the sampling-clock phase until it matches a reference capture
  capture_chip.ps1        phase-match and capture one AVR chip
  phase_sweep.py          capture one chip at many random clock phases
  analyze_sweep.py        attack cost against clock phase, from those captures
  flash_avr_*.sh          program an ATmega328P (ISP or Uno bootloader)
  ciphers.py, common.py   reference ciphers, leakage labels, key-rank metrics
  cpa.py, avr_hd_cpa.py   CPA baseline; Hamming-distance CPA for the AVR
  models.py, train.py     MLP, CNN, Zaid-CNN, GRU, GP-CNN; training and evaluation
  run_study.py            all experiments, one stage at a time
  analyze_chips.py        tables for the 13-chip experiment
  make_figures.py         paper figures, tables and the text summary
  paths.py                where data, checkpoints and results live
firmware/               SPECK/SIMON target firmware, idle firmware for the Nano, clocked ArduinoISP
docs/                   hardware.md (wiring, building, flashing), datasets.md (captures, clock phase)
studies/speck-simon/    paper, findings and results of the first study
```

## Getting started

The original work used Python 3.12 on Windows with a GTX 1080 Ti. Install a CUDA build of
[PyTorch](https://pytorch.org/get-started/locally/) first if you want GPU training, then:

```
pip install -r requirements.txt
cd sca
python ciphers.py                  # check the reference ciphers against the published test vectors
python make_figures.py             # rebuild the figures and tables from the stored results
python make_figures.py summary     # print every number
python analyze_chips.py            # print the 13-chip tables
```

None of that needs hardware or traces. (`make_figures.py` skips the leakage figure if the traces are missing.)

**The traces and trained models are not in this repository** because of their size (about 1.3 GB and 1 GB).
To train, capture your own set by following [docs/hardware.md](docs/hardware.md) and
[docs/datasets.md](docs/datasets.md), then run stages by name:

```
python run_study.py main           # also: noise desync transfer joint session avr chips fullkey attrib
```

Stages except `fullkey` and `attrib` are resumable: configurations already in `studies/speck-simon/results/` are
skipped, so **move the stored results aside before re-running a stage from scratch**. `transfer`, `session`, `avr`
and `attrib` also need the checkpoints that earlier stages save. Set `SCA_DATA` and `SCA_CHECKPOINTS` to keep the
large folders elsewhere.

## Open questions

- How much of the cross-chip gap is silicon, and how much is clock phase? The stock-fuse chips fall into two clusters
  that look like phase bins, but no chip has been captured in both.
- Can a model adapt to a new device or session *without* labelled traces?
- Does augmentation across real or interpolated clock phases remove the need for phase matching?
- Do these results hold with masking or shuffling, an oversampling scope, and chips from other batches?

## Wiring

An external ATmega328P-PU on the ChipWhisperer-Nano. The Cortex-M0 experiments use the Nano's on-board chip and need no
wiring.

<img src="docs/images/avr_wiring.png" width="640" alt="Wiring between the ATmega328P-PU, the 51 ohm shunt, the MEASURE footprint and the Nano's 20-pin header">

**Before connecting anything**, park the Nano's own chip with `python capture.py --program-idle`. The pin table, a photo
of the setup, flashing and the pins to leave open are in [docs/hardware.md](docs/hardware.md).

## Responsible use

All measurements were made on development boards and chips owned by the author. The code targets
unprotected reference implementations and is meant for evaluating and improving leakage resistance. Only use it on
hardware you own or have permission to test.

## Licence and citation

GPL-3.0; see [LICENSE](LICENSE). Third-party files keep their own terms: `firmware/ArduinoISP_clk` is based on Randall
Bohn's ArduinoISP (BSD), and `acl.sty` and `acl_natbib.bst` come from the
[ACL style files](https://github.com/acl-org/acl-style-files). The firmware builds against
[ChipWhisperer](https://github.com/newaetech/chipwhisperer), and the prebuilt `.hex` files include its HAL and
SimpleSerial code.

To cite this work, use [CITATION.cff](CITATION.cff). Contact: Daniel Reisch, daniel@djreisch.com
