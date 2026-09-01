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
iterated to steady state. The interpulse delays are fixed by the sequence; the
tip angles are the design variable. Every reported number is the **worst corner**
over B1 and the T1 spread, not the nominal point. (CSF's low residual is a T1
effect — its long T1 means little regrowth during the fixed delays — not a
short-TR saturation gift; for VAPOR the residual is nearly TR-independent, see
"Is the CSF suppression a short-TR effect?" below.)

Two honest caveats: (1) the residual-vs-T1 curve is monotone in this regime, so
"null" means a small tail at CSF T1, not a placed zero-crossing — that tail *is*
the T1 selectivity VAPOR lacks; (2) TR-dependence is **scheme-specific** — VAPOR
is essentially TR-independent, CHESS is not (its CSF suppression is partly a
short-TR effect), so retune CHESS angles if TR changes.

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

## A minimal-change option — pulse 5 → 60°

If retuning all eight flips isn't practical, one change goes a long way: set
**pulse 5 to 60°** (the scanner already sets it — to 95.1°). That alone lifts
GM/WM back into a healthy residual band. It's a genuinely good, free improvement,
with one honest limit: it does **not** selectively null CSF — being still a
near-uniform VAPOR, it lifts CSF along with the parenchyma. Three options, in
increasing cost (worst-case over B1 ±20% and the T1 spread):

| Option | GM | WM | CSF | CSF/GM |
|---|---|---|---|---|
| scanner default (p5 = 95.1°) | +1.3…+4.0% | +1.7…+5.9% | 1.31% | 1.01 |
| **minimal: pulse 5 → 60°** | +1.7…+4.0% | +2.2…+5.9% | 1.32% | 0.78 |
| **per-pulse redesign (soft)** | +2.0…+2.8% | +2.7…+4.3% | **0.83%** | **0.41** |

![VAPOR options](assets/wsupp_vapor_options.png)

The **CSF/GM ratio** is the tell — how large CSF's residual is relative to the
parenchyma you keep. Pulse 5 → 60° brings it from 1.0 to 0.78 (CSF still ~80% of
GM); the per-pulse redesign halves it to 0.41 while holding GM to a ~3× tighter
B1 band. If usable residual water is all you need, the one-flip change delivers
it. If CSF phase contamination and B1-robustness are the point, the full redesign
is what earns the sequence work.

```bash
# evaluate the minimal-change option
mrsi-wsupp evaluate --scheme VAPOR --tr 2000 \
    --tips 60,60,106.7,60,60,60,106.7,106.7
```

## The scanner's flip control is a global B1 scale

The scanner exposes a single flip-angle input — the **pulse-1 flip** — and it
scales every pulse in the train together. As designed it is **60°** (B1 ×1.0
here); the stock scanner **default overdrives it to 75°** (B1 ×1.25), and it was
backed off to **65°** (B1 ×1.08). The catch: all three sit on a **flat
suppression minimum**.

| Input flip | B1× | GM | WM | CSF |
|---|---|---|---|---|
| 60° (as designed) | 1.00 | 1.72% | 2.43% | 0.59% |
| 65° (backed-off) | 1.08 | 1.51% | 2.09% | 0.53% |
| 75° (default, overdriven) | 1.25 | 1.44% | 1.95% | 0.53% |

![VAPOR input flip](assets/wsupp_vapor_inputflip.png)

Three consequences:

1. **Overdriving to 75° gives the *least* residual water, not the most** — the
   deepest null is near 72°; backing off toward 60° is what leaves more water.
2. **No inversion anywhere** across this flip range, so the inverted water seen
   in vivo is not produced by this knob (it points back at flow / off-resonance).
3. The knob **cannot null CSF selectively** — CSF just tracks GM/WM down the
   curve — and cannot give a residual that is both healthy and B1-robust:
   reaching 2–5% needs ~50–55°, the steep part, where B1 inhomogeneity would
   scatter voxels. Healthy *and* robust is the per-pulse case. (The retuned
   pulse 5 shows per-pulse values are settable in the sequence, even though the
   UI exposes only the global flip.)

## Where CHESS's default sits

CHESS today (105, 80, 145°, grey dashed on the CHESS figure) is **not
B1-robust**. At nominal B1 it is reasonable (GM +2.3%, WM +2.6%, CSF +1.2%), but
across B1 ±20% the GM/WM residual swings from +2.4% through zero to −3.7% — a sign
flip is a 180° error in the ECC phase reference. The redesign stays positive and
in-band across the whole B1 range.

## Off-resonance and B1: where the water inverts

The concern that started this — **inverted, over-rotated water** — is a CHESS
effect, and the map locates it. At one water T1 (GM, 1350 ms) it sweeps the
residual over off-resonance (Δf) and B1. For the current CHESS default, an
**inverted lobe** (blue, Mz<0) opens at raised B1 near resonance: the water is
over-rotated past its null. That is a B1-hotspot effect, not off-resonance itself
— beyond ~±18 Hz the water simply escapes suppression (dark red). About 4.5% of
this Δf×B1 box inverts.

![CHESS inversion map](assets/wsupp_map_chess.png)

The proposed per-pulse VAPOR, on the same axes, inverts **nowhere** in the box —
0% — and its low-residual band is vertical, i.e. B1-insensitive. That is the
robustness that keeps the ECC reference upright across B1 inhomogeneity,
off-resonance, and pulsatile shifts.

![VAPOR inversion map](assets/wsupp_map_vapor.png)

(The off-resonance width is set by the RF pulse duration — 25 ms here, ~40 Hz
bandwidth — and is a hard-pulse approximation; Δf=0 is exact. Tune `--pulse-ms`
to the real pulse to match a specific sequence.)

## Is the CSF suppression a short-TR effect?

A reasonable worry: is CSF's low residual just a gift of short TR — at TR 2000,
CSF (T1 ≈ 4 s) barely recovers between shots? For VAPOR, **no**. Its eight-pulse
train attenuates the incoming water by ~10⁴×, so it forgets whatever recovered —
the residual is set by regrowth during the fixed inter-pulse delays (a T1 effect)
and is essentially TR-independent: CSF residual is 0.59% at TR 2000 and 0.59% at
TR 5000, even though the available CSF water before the train swings from 25% to
65%.

**CHESS is the opposite.** Three pulses don't fully saturate, so CHESS keeps TR
memory: its CSF residual rises from 1.4% to 2.4% between TR 2000 and 5000. For
CHESS, part of the CSF suppression genuinely is a short-TR gift, and its tip
angles are TR-specific.

![CSF residual vs TR](assets/wsupp_tr_saturation.png)

(In vivo, CSF also gains a TR-dependent **inflow** term — fresh unsuppressed CSF
flowing into the slice — that this static model does not capture; it would push
CSF *up* at longer TR.)

## Bottom line — a B1-insensitive, CSF-clean reference

The figure below is the case in one picture. Across **B1 ±20%** (thin bands), the
proposed per-pulse design holds a tight, in-band GM/WM residual — a
**B1-insensitive** reference — while CSF stays suppressed well below it
(worst-case CSF/GM 0.41 vs 0.78 for the default). The ECC reference is therefore
built almost entirely from **static GM/WM water**; CSF, which carries the
pulsatile shot-to-shot phase, contributes little. That is exactly what a clean,
**pulsation-free ECC phase reference** needs — and the current default, with its
wider B1 spread and larger relative CSF term, does not deliver.

![Proposed vs default](assets/wsupp_proposed_vs_default.png)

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

# overlay the current default (grey dashed) for comparison
mrsi-wsupp plot --scheme CHESS --tr 2000 --compare-tips 105,80,145 \
    --out chess_vs_current.png

# residual at two TRs (TR/saturation dependence)
mrsi-wsupp plot --scheme VAPOR --tr 2000 --compare-tr 5000 \
    --tips 60,60,106.7,60,95.1,60,106.7,106.7 --out vapor_tr.png

# off-resonance x B1 inversion map for one design at one T1
mrsi-wsupp map --scheme CHESS --tips 105,80,145 --t1-ms 1350 --out chess_map.png
```

Override T1 references with `--t1 NAME:CENTRAL:LO:HI` (repeatable), the B1 range
with `--b1-spread`, and the working TR with `--tr`. Defaults are 3 T GM
1350/1200/1500, WM 950/800/1100, CSF 4000/3700/4500 ms and B1 ±20%. The
optimizer is a seeded differential evolution; re-run `optimize` to reproduce or
retune the angles above.
