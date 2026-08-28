# Water-suppression design: null CSF, keep GM/WM residual

`mrsi-wsupp` designs the per-pulse tip angles of a water-suppression train so the
residual water — kept on purpose as the eddy-current-correction (ECC) phase
reference — comes from static GM/WM and **not** from CSF.

> **For the sequence programmer.** Two schemes are given. **CHESS** needs only
> its three tip angles set (no sequence change). **VAPOR** needs its eight pulse
> amplitudes made *individually* programmable — today they move together under a
> single global transmit gain, and that global knob cannot do this job (see
> below). Per-pulse VAPOR is the better design if the sequence can be modified;
> CHESS is the drop-in fallback. All numbers are for 3 T, TR 2000 ms.

## Why

The ECC reference is the residual water in each voxel. CSF water is not just
spatially separate from the metabolite volume; pulsatile flow gives it unwanted,
shot-to-shot phase. Where CSF contributes to the residual (ventricle-adjacent
voxels) it corrupts the phase reference exactly where the problem is worst. The
goal at 3 T: retain **2–5%** residual from GM and WM, **null CSF**, and hold that
over **B1 ±20%** and the literature T1 spread.

## Why a global B1 knob on VAPOR cannot do it

VAPOR is designed to null GM/WM/CSF **uniformly** — its residual-vs-T1 curve is
deliberately flat (that B1/T1 insensitivity is the point). Backing off B1 to
raise a residual lifts that flat curve as a whole, so GM, WM **and** CSF rise
together. A single global scale on a T1-flat pattern is mathematically degenerate
with B1 itself — it can only move the operating point, never make it
T1-selective. Selectivity requires the **opposite** of VAPOR's goal: a residual
high at GM/WM T1 and near zero at CSF T1. That needs per-pulse tip-angle control.

## The model

Perfect-spoiling T1-recovery (WET/VAPOR; Ogg 1994, Tkáč 1999). Only the
longitudinal component survives each spoiled pulse; between events Mz recovers by
T1. With `m = Mz/M0`:

```
pulse(β):      m → m · cos(β · b1)          b1 = B1 scale (tissue-independent)
recover(τ,T1): m → 1 − (1 − m) · exp(−τ/T1)
```

The train sits at the end of TR, right before excitation, and the cycle is
iterated to steady state (this matters — at TR 2 s, T1_CSF ≈ 4 s barely recovers
between shots, which is part of why CSF nulls easily). The interpulse delays are
fixed by the sequence; the tip angles are the design variable. Every reported
number is the **worst corner** over B1 and the T1 spread, not the nominal point.

Two honest caveats: (1) the residual-vs-T1 curve is monotone in this regime, so
"null" means a small tail at CSF T1, not a placed zero-crossing — that tail *is*
the T1 selectivity VAPOR lacks; (2) the tip angles are **TR-specific** (CSF nulls
deeper at shorter TR, and GM/WM residual tracks with it), so retune if TR changes.

## Sequence timing (max-point to max-point)

| Scheme | Pulses | Interpulse delays (ms), last = pulse→excitation |
|---|---|---|
| CHESS | 3 | 69 / 69 / 62.3  *(last interval carries the six default OVS pulses)* |
| VAPOR | 8 | 160 / 110 / 132 / 116 / 112 / 87 / 96 / 40 |

## Recommended design — CHESS (drop-in, 3 tip angles)

Worst-case residual water Mz/M0 over B1 ±20% and the T1 spread:

| Design | tip angles (°) | GM | WM | CSF |
|---|---|---|---|---|
| **soft null (recommended)** | 100.3, 71.7, 122.6 | +2.0 … +3.7% | +2.3 … +5.0% | ≤ **1.86%** |
| hard null | 76.2, 85.1, 120.3 | +0.8 … +3.0% | +1.5 … +5.0% | ≤ **0.69%** |

![CHESS design](assets/wsupp_chess_design.png)

## Recommended design — VAPOR (per-pulse; needs sequence modification)

Eight tip angles, one per VAPOR pulse. With eight degrees of freedom the
parenchyma residual is far flatter against B1 than CHESS can manage, and the CSF
null is deeper — the hard null reaches ≤0.4% while GM stays ≥1.0% (usable).

| Design | tip angles (°), pulses 1→8 | GM | WM | CSF |
|---|---|---|---|---|
| **soft null (recommended)** | 124.5, 52.1, 152.4, 70.2, 114.9, 35.8, 135.1, 128.6 | +2.0 … +2.8% | +2.7 … +4.3% | ≤ **0.83%** |
| hard null | 125.4, 69.8, 172.4, 42.4, 112.7, 30.4, 123.4, 139.7 | +1.0 … +1.6% | +1.4 … +2.6% | ≤ **0.40%** |

![VAPOR design](assets/wsupp_vapor_design.png)

Soft keeps GM/WM in the usable band with CSF ~3–5× below parenchyma; hard drives
CSF toward zero for CSF-heavy studies. Both hold across B1 ±20% (thin lines in
the figure hug the nominal curve through the GM/WM bands).

## Usage

```bash
# recommended designs at the working TR
mrsi-wsupp optimize --scheme CHESS --tr 2000 --mode soft
mrsi-wsupp optimize --scheme VAPOR --tr 2000 --mode soft

# check a candidate set of tip angles
mrsi-wsupp evaluate --scheme VAPOR --tr 2000 \
    --tips 124.5,52.1,152.4,70.2,114.9,35.8,135.1,128.6

# figures for a write-up
mrsi-wsupp plot --scheme CHESS --tr 2000 --out chess_design.png
mrsi-wsupp plot --scheme VAPOR --tr 2000 --out vapor_design.png
```

Override T1 references with `--t1 NAME:CENTRAL:LO:HI` (repeatable), the B1 range
with `--b1-spread`, and the working TR with `--tr`. Defaults are 3 T GM
1350/1200/1500, WM 950/800/1100, CSF 4000/3700/4500 ms and B1 ±20%. The
optimizer is a seeded differential evolution; re-run `optimize` to reproduce or
retune the angles above.
