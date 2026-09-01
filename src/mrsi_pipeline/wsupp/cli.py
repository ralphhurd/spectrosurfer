"""``mrsi-wsupp``: design water suppression that nulls CSF and keeps GM/WM residual.

The residual water is kept on purpose -- it is the ECC phase reference. CSF water
carries pulsatile phase, so we want it out of that reference. This tool finds the
per-pulse tip angles that leave 2-5% residual in GM/WM while nulling CSF, robust
over B1 +/-20% and the 3T literature T1 spread. See
:mod:`mrsi_pipeline.wsupp` for the physics and why a global B1 scale on VAPOR
cannot do this.

Typical use::

    # recommended CHESS design at the working TR
    mrsi-wsupp optimize --scheme CHESS --tr 2000 --mode soft

    # check a candidate set of tip angles you can dial on the scanner
    mrsi-wsupp evaluate --scheme CHESS --tr 2000 --tips 100.3,71.7,122.6

    # figure for the write-up
    mrsi-wsupp plot --scheme CHESS --tr 2000 --out chess_design.png

Tip angles are per pulse, in degrees, relative to the nominal water-null flip;
B1 then scales all of them together. The optimizer reports the *worst corner*
over B1 and the T1 spread, not the nominal-point value.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .design import format_result, optimize_tip_angles
from .model import (
    DEG,
    SCHEMES,
    T1_3T,
    Tissue,
    residual_curve,
    steady_state_read,
    worst_case_stats,
)

DESCRIPTION = "Design water suppression: null CSF, keep 2-5% residual in GM/WM."


def _parse_tips(text: str) -> np.ndarray:
    try:
        vals = [float(x) for x in text.replace(" ", "").split(",") if x]
    except ValueError as exc:  # pragma: no cover - argparse reports it
        raise argparse.ArgumentTypeError(f"bad tip-angle list: {text!r} ({exc})")
    if not vals:
        raise argparse.ArgumentTypeError("empty tip-angle list")
    return np.array(vals)


def _apply_t1_overrides(overrides: list[str] | None) -> dict[str, Tissue]:
    tissues = {k: v for k, v in T1_3T.items()}
    for spec in overrides or []:
        parts = spec.split(":")
        if len(parts) != 4:
            raise SystemExit(f"error: --t1 wants NAME:CENTRAL:LO:HI, got {spec!r}")
        name, c, lo, hi = parts[0].upper(), *map(float, parts[1:])
        tissues[name] = Tissue(name, c, lo, hi)
    return tissues


def _add_common(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--scheme", choices=sorted(SCHEMES), default="CHESS",
                     help="Suppression train whose interpulse delays are fixed. "
                          "CHESS (3 tip angles, independently programmable) is the "
                          "vehicle for T1-selective residual; VAPOR's stock pattern "
                          "is T1-flat and cannot be made selective by a global B1.")
    sub.add_argument("--tr", type=float, default=2000.0,
                     help="Repetition time (ms). CSF nulls more easily at short TR "
                          "(it barely recovers); GM/WM residual tracks with it, so "
                          "the tip angles are TR-specific. Default 2000.")
    sub.add_argument("--b1-spread", type=float, default=0.20,
                     help="Half-width of the B1 robustness range (default 0.20 = "
                          "+/-20%%). Every reported number is the worst corner over "
                          "this range.")
    sub.add_argument("--t1", action="append", metavar="NAME:C:LO:HI",
                     help="Override a tissue's T1 (ms), e.g. --t1 CSF:4300:4000:4600. "
                          "Repeatable. Defaults are 3T GM 1350/1200/1500, "
                          "WM 950/800/1100, CSF 4000/3700/4500.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mrsi-wsupp", description=DESCRIPTION)
    subs = parser.add_subparsers(dest="cmd", required=True)

    ev = subs.add_parser("evaluate", help="Report residuals for given tip angles.")
    _add_common(ev)
    ev.add_argument("--tips", required=True, type=_parse_tips,
                    help="Per-pulse tip angles in degrees, comma-separated, e.g. "
                         "100.3,71.7,122.6. Count must match the scheme's pulses.")

    op = subs.add_parser("optimize", help="Search for tip angles (differential evolution).")
    _add_common(op)
    op.add_argument("--mode", choices=("soft", "hard"), default="soft",
                    help="soft: keep GM/WM in 2-5%%, then minimize CSF (recommended). "
                         "hard: drive CSF toward zero, GM/WM floor relaxed to 1%%.")
    op.add_argument("--seed", type=int, default=3, help="DE seed (reproducible runs).")
    op.add_argument("--maxiter", type=int, default=300)
    op.add_argument("--popsize", type=int, default=25)
    op.add_argument("--workers", type=int, default=1,
                    help="DE worker processes. Keep at 1 unless a run is slow; "
                         ">1 spawns processes and re-imports this module.")

    pl = subs.add_parser("plot", help="Render residual-vs-T1 to a PNG.")
    _add_common(pl)
    pl.add_argument("--tips", type=_parse_tips,
                    help="Plot this one design. Omit to optimize soft+hard and plot both.")
    pl.add_argument("--compare-tips", type=_parse_tips, metavar="TIPS",
                    help="Overlay an existing default (grey dashed) for reference, e.g. the "
                         "current sequence's tip angles. Count must match the scheme's pulses.")
    pl.add_argument("--compare-tr", type=float, metavar="TR",
                    help="Overlay the same design(s) at a second TR (ms) to show the TR/saturation "
                         "dependence. Switches the plot to nominal-B1 curves, solid at --tr and "
                         "dashed at this TR (VAPOR is nearly TR-independent; CHESS is not).")
    pl.add_argument("--out", type=Path, required=True, help="Output PNG path.")

    mp = subs.add_parser("map", help="Off-resonance x B1 inversion map for one design at one T1.")
    mp.add_argument("--scheme", choices=sorted(SCHEMES), default="CHESS")
    mp.add_argument("--tr", type=float, default=2000.0, help="Repetition time (ms).")
    mp.add_argument("--tips", required=True, type=_parse_tips,
                    help="The design to map (deg). Count must match the scheme's pulses.")
    mp.add_argument("--t1-ms", type=float, default=4000.0,
                    help="Single water T1 (ms) to map at. Default 4000 (CSF), where inversion "
                         "matters most for the ECC reference.")
    mp.add_argument("--df-max", type=float, default=60.0,
                    help="Off-resonance half-range (Hz); the map spans -df-max..+df-max.")
    mp.add_argument("--pulse-ms", type=float, default=25.0,
                    help="RF pulse duration (ms); sets the off-resonance bandwidth (~1/pulse). "
                         "Hard-pulse approximation — captures the trend, not the exact shaped "
                         "profile. df=0 is exact for any value.")
    mp.add_argument("--b1-lo", type=float, default=0.7, help="Lowest B1 scale on the map.")
    mp.add_argument("--b1-hi", type=float, default=1.4, help="Highest B1 scale on the map.")
    mp.add_argument("--out", type=Path, required=True, help="Output PNG path.")

    return parser


def _print_eval(tips_deg, scheme, tr, tissues, b1s) -> None:
    stats = worst_case_stats(tips_deg, scheme, tr, tissues, b1s)
    tips = ", ".join(f"{a:.1f}" for a in tips_deg)
    print(f"{scheme.name}  (TR {tr:.0f} ms)   tip angles (deg): {tips}")
    for name in ("GM", "WM", "CSF"):
        s = stats[name]
        print(f"  {name:3s} residual  {s.lo:+.2f} .. {s.hi:+.2f} %"
              f"   (|max| {s.abs_max:.2f}%)")


def _plot(designs, scheme, tr, out: Path, current=None) -> None:
    """Residual-vs-T1 for each design (B1 x0.8/1.0/1.2). ``current``, if given as
    ``(label, tips_deg)``, is overlaid in grey dashed as the existing default."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bands = {"WM": ("#2c7fb5", (800, 1100)), "GM": ("#31a354", (1200, 1500)),
             "CSF": ("#d95f0e", (3700, 4500))}
    colors = {"soft": "#1f77b4", "hard": "#d62728", "design": "#1f77b4"}
    t1s = np.linspace(400, 5200, 420)
    top = 8.0
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.axhspan(2, 5, color="0.88", zorder=0, label="target residual 2-5%")
    ax.axhline(0, color="0.4", lw=0.8)
    for name, (c, (lo, hi)) in bands.items():
        ax.axvspan(lo, hi, color=c, alpha=0.13, zorder=0)
        ax.text((lo + hi) / 2, top - 0.6, name, ha="center", color=c, fontweight="bold")

    ymin = -1.5

    def draw(label, tips_deg, col, ls="-", base_lw=2.0):
        nonlocal ymin
        tips = np.asarray(tips_deg) * DEG
        for b1, lw, a in ((0.8, 0.9, 0.55), (1.0, base_lw, 1.0), (1.2, 0.9, 0.55)):
            y = residual_curve(tips, scheme, t1s, b1, tr) * 100.0
            ymin = min(ymin, float(y.min()))
            ax.plot(t1s, y, color=col, lw=lw, ls=ls, alpha=a,
                    label=(label if b1 == 1.0 else None))

    if current is not None:  # draw first so the redesign sits on top
        draw(current[0], current[1], "#6b6b6b", ls="--", base_lw=1.6)
    for label, tips_deg in designs:
        draw(label, tips_deg, colors.get(label, "#1f77b4"))

    ax.set_title(f"{scheme.name}: T1-selective residual water (3T, TR={tr:.0f} ms)\n"
                 "thick = B1x1.0, thin = B1 +/-20%", fontweight="bold")
    ax.set_xlabel("water T1 (ms)")
    ax.set_ylabel("residual water  M_z/M0  (%)")
    ax.set_ylim(min(-1.5, np.floor(ymin) - 0.3), top)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    out = out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=135)
    print(f"wrote {out}")


def _plot_tr(designs, scheme, trs, out: Path, current=None) -> None:
    """Residual-vs-T1 for each design at each TR (nominal B1), to show the TR/
    saturation dependence. TRs are distinguished by line style, designs by colour.
    A multi-pulse VAPOR train fully saturates the incoming water, so its residual
    is nearly TR-independent; CHESS retains TR memory (CSF residual rises with TR).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bands = {"WM": ("#2c7fb5", (800, 1100)), "GM": ("#31a354", (1200, 1500)),
             "CSF": ("#d95f0e", (3700, 4500))}
    colors = {"soft": "#1f77b4", "hard": "#d62728", "design": "#1f77b4"}
    styles = [("-", 2.4), ("--", 1.8), (":", 1.6)]
    t1s = np.linspace(400, 5200, 420)
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    ax.axhspan(2, 5, color="0.9", zorder=0, label="target 2-5%")
    ax.axhline(0, color="0.4", lw=0.8)
    for name, (c, (lo, hi)) in bands.items():
        ax.axvspan(lo, hi, color=c, alpha=0.12, zorder=0)
        ax.text((lo + hi) / 2, 7.4, name, ha="center", color=c, fontweight="bold")
    ymin = -1.5

    def draw(label, tips_deg, col):
        nonlocal ymin
        tips = np.asarray(tips_deg) * DEG
        for (ls, lw), tr in zip(styles, trs):
            y = residual_curve(tips, scheme, t1s, 1.0, tr) * 100.0
            ymin = min(ymin, float(y.min()))
            ax.plot(t1s, y, color=col, lw=lw, ls=ls, label=f"{label} (TR{int(tr)})")

    if current is not None:
        draw(current[0], current[1], "#6b6b6b")
    for label, tips_deg in designs:
        draw(label, tips_deg, colors.get(label, "#1f77b4"))

    style_note = ", ".join(f"{'solid' if i == 0 else 'dashed' if i == 1 else 'dotted'} = TR{int(tr)}"
                           for i, tr in enumerate(trs))
    ax.set_title(f"{scheme.name}: residual vs water T1 at different TR (B1 x1.0)\n{style_note}",
                 fontweight="bold")
    ax.set_xlabel("water T1 (ms)")
    ax.set_ylabel("residual water  Mz/M0  (%)")
    ax.set_ylim(min(-1.5, np.floor(ymin) - 0.3), 8)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out = out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=135)
    print(f"wrote {out}")


def _plot_map(tips_deg, scheme, t1_ms, tr, df_max, pulse_ms, b1_lo, b1_hi, out: Path) -> float:
    """Heat-map of residual water over off-resonance (Δf) x B1 for one design and
    one water T1. Blue is inverted (Mz < 0). Returns the inverted-area fraction (%).

    This is the diagnostic for "inverted, over-rotated water": CHESS crosses its
    null into inversion at raised B1 (an on-resonance effect, widened by Δf);
    VAPOR's multi-pulse train resists inversion far better.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    tips = np.asarray(tips_deg) * DEG
    dfs = np.linspace(-df_max, df_max, 121)
    b1s = np.linspace(b1_lo, b1_hi, 121)
    z = np.array([[100.0 * steady_state_read(tips, scheme, t1_ms, b1, tr,
                                             df_hz=df, pulse_ms=pulse_ms)
                   for df in dfs] for b1 in b1s])
    inverted = float((z < 0).mean() * 100.0)

    vmax = 8.0
    norm = TwoSlopeNorm(vmin=min(-1.0, float(z.min())), vcenter=0.0, vmax=vmax)
    fig, ax = plt.subplots(figsize=(9.0, 5.6))
    pc = ax.pcolormesh(dfs, b1s, np.clip(z, None, vmax), cmap="RdBu_r", norm=norm, shading="auto")
    cb = fig.colorbar(pc, ax=ax, extend="max")
    cb.set_label("residual water  Mz/M0  (%)")
    if z.min() < 0 < z.max():
        cs = ax.contour(dfs, b1s, z, levels=[0.0], colors="k", linewidths=1.6)
        ax.clabel(cs, fmt="null (Mz=0)", fontsize=8)
    ax.axhline(1.0, color="0.25", ls=":", lw=1.0)
    ax.axvline(0.0, color="0.25", ls=":", lw=1.0)
    ax.set_title(f"{scheme.name}: residual over off-resonance × B1  "
                 f"(T1={t1_ms:.0f} ms, TR={tr:.0f}, pulse {pulse_ms:.0f} ms)\n"
                 f"blue = inverted (Mz<0) — {inverted:.0f}% of this Δf×B1 box inverts",
                 fontweight="bold")
    ax.set_xlabel("water off-resonance  Δf  (Hz)")
    ax.set_ylabel("B1 scale")
    fig.tight_layout()
    out = out.expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=135)
    print(f"wrote {out}  (inverted fraction {inverted:.1f}%)")
    return inverted


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    scheme = SCHEMES[args.scheme]
    tissues = _apply_t1_overrides(getattr(args, "t1", None))
    spread = getattr(args, "b1_spread", 0.2)
    b1s = np.linspace(1.0 - spread, 1.0 + spread, 5)

    if args.cmd == "map":
        if len(args.tips) != scheme.n_pulses:
            print(f"error: {scheme.name} has {scheme.n_pulses} pulses, "
                  f"got {len(args.tips)} tip angles", file=sys.stderr)
            return 2
        _plot_map(args.tips, scheme, args.t1_ms, args.tr, args.df_max, args.pulse_ms,
                  args.b1_lo, args.b1_hi, args.out)
        return 0

    if args.cmd == "evaluate":
        if len(args.tips) != scheme.n_pulses:
            print(f"error: {scheme.name} has {scheme.n_pulses} pulses, "
                  f"got {len(args.tips)} tip angles", file=sys.stderr)
            return 2
        _print_eval(args.tips, scheme, args.tr, tissues, b1s)
        return 0

    if args.cmd == "optimize":
        result = optimize_tip_angles(
            scheme, args.tr, args.mode, tissues=tissues, b1_spread=args.b1_spread,
            seed=args.seed, maxiter=args.maxiter, popsize=args.popsize,
            workers=args.workers,
        )
        print(format_result(result, tissues))
        return 0

    if args.cmd == "plot":
        if args.tips is not None:
            if len(args.tips) != scheme.n_pulses:
                print(f"error: {scheme.name} has {scheme.n_pulses} pulses, "
                      f"got {len(args.tips)} tip angles", file=sys.stderr)
                return 2
            designs = [("design", args.tips)]
        else:
            designs = [
                (mode, optimize_tip_angles(scheme, args.tr, mode, tissues=tissues,
                                           b1_spread=args.b1_spread).tips_deg)
                for mode in ("soft", "hard")
            ]
        current = None
        if args.compare_tips is not None:
            if len(args.compare_tips) != scheme.n_pulses:
                print(f"error: --compare-tips: {scheme.name} has {scheme.n_pulses} "
                      f"pulses, got {len(args.compare_tips)}", file=sys.stderr)
                return 2
            current = ("current default", args.compare_tips)
        if args.compare_tr is not None:
            _plot_tr(designs, scheme, [args.tr, args.compare_tr], args.out, current=current)
        else:
            _plot(designs, scheme, args.tr, args.out, current=current)
        return 0

    return 1  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
