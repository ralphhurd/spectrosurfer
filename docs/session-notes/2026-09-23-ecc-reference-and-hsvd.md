# Session notes — 2026-09-22/23: ECC water reference and HSVD water removal

**Status (2026-09-25): `smooth` + HSVD are now the defaults (RH); panel CE is drawn by the recon and shown in the GUI; web lists regional PDFs + SVS composition. Committed on `main`** (full suite incl.
GUI and web tests passes on the Mac). The LCModel comparison (next step 3) is still open.

## What was found

1. **The ±40 Hz "water sidebands" in MRSI are made by our ECC, not the gradients.**
   The brick-wall 40 Hz low-pass that isolates residual water rings; the ringing
   (~0.05 rad at 40 Hz in the reference phase) is stamped onto every signal as
   phase modulation → ±40 Hz sidebands (~1.5–2 %) around water (5.0/4.4 ppm) and
   every metabolite. Proof: present on troy_3t2 and testcsi35 (different scanners)
   alike; absent with ECC off; sideband frequency tracks the cutoff
   (25/40/60/80 → 26/42/63/81 Hz); SAGE's own ECC phase has ~0.003 rad there.
   (Real mechanical gradient sidebands exist on the SVS path — separate issue.)
2. **HSVD water removal over-subtracted** at 4.2–4.4 ppm because the water
   amplitudes were fitted on the kept (near-water) poles only, so nearby real
   signal (NAA 4.38 ppm, the ECC sidebands) was absorbed into the water.
3. **Smooth phase model per coil re-creates the CSF-null high-frequency ripple**
   (troy 8_2 voxel 17,17): single-coil water is noisy and, in CSF-nulled voxels,
   beats (null ~55 ms). Fixed by keeping the raw (tapered) phase per coil and the
   model only on combined signals.
4. **CSF-null (troy 8_2) vs default (8_1) linewidth**, LCModel per voxel, 279
   paired voxels: mean ΔFWHM −0.31 ± 0.08 Hz overall (p = 2e-4); −0.79 ± 0.20 Hz
   in voxels with CSF > 20 % (61 % narrower). Bin sums suggest the gain comes
   largely through ECC (a tissue-dominated residual-water reference) — suggestive,
   not settled; a no-ECC LCModel run on both series would test it.

## What changed in code (uncommitted)

| file | change |
|---|---|
| `recon/ecc.py` | `water_reference(shape="brick"\|"taper")`; `phase_model()`; `ECCSettings.reference` = `brick` (default) / `taper` / `smooth` |
| `recon/cli.py` | `--ecc-reference {brick,smooth}` (smooth ⇒ per-coil `taper`, combined stages `smooth`); `--water-fit {joint,kept}`; manifest `recon.ecc_reference`, `recon.remove_water.fit` |
| `recon/water_removal.py` | `fit="joint"` default (all poles, water-centred band); `kept` = old behaviour |
| `svs/cli.py` | `--water-fit` |
| `ui/recon_tab.py` | "water reference" combo (Recon box), enabled when any ECC stage is on; HSVD tooltip |
| tests | `test_recon_ecc.py`, `test_water_removal.py`, `test_ui_recon_tab.py` additions |
| `docs/changelog.md` | "Unreleased — 2026-09-23" entry |

`brick` reproduces previous recons bit-for-bit. Default stays `brick` until the
LCModel comparison confirms `smooth`.

## Numbers to beat (sandbox recon, no LCModel)

| | troy 8_2 brick | troy 8_2 smooth | t35 s4 brick | t35 s4 smooth |
|---|---|---|---|---|
| N_eff (whole grid) | 169 | 230 | 75 | 81 |
| NAA SNR wm75 / acc | 81 / 58 | 84 / 55 | — | — |
| NAA SNR thal / put | — | — | 47 / 63 | 49 / 63 |
| voxels with 3.5–4.4 ppm ripple | 50 | 0 | 0 | 0 |

## Next steps

1. Run the GUI tests on the Mac; decide whether to commit to a feature branch.
2. Re-run troy 8_1/8_2 and testcsi35 in the GUI with `smooth` + HSVD (joint) —
   the last Mac runs used the earlier smooth-everywhere version.
3. LCModel comparison brick vs smooth: concentrations, CRLBs, residual near 4 ppm.
4. No-ECC LCModel run of troy 8_1/8_2 to test the CSF-null linewidth mechanism.
5. If `smooth` holds up: flip the default, update the manual (archive generator,
   `build/make_manual.py`) and the Quick-Guide `--help` capture.

Diagnostic scripts and figures from this session: the Cowork outputs folder
(`hsvd_diag/`, `ecc_*.png`, `hsvd_*.png`, `troy_*linewidth*`).
