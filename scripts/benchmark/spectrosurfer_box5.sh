#!/usr/bin/env bash
# SpectroSurfer on the sim_cortical P-files, for the MRSpecLAB per-coil comparison (RH, 2026-11-30).
# Default recon (Fermi, smooth post-zero-fill ECC) and --prewhiten, each with a 'box5' regional fit:
# the footprint of the centre 5 x 5 ACQUIRED voxels MRSpecLAB was given
# (mrspeclab_grid_from_coils.py): sub-voxels rows/cols 11..21, weight 0.5 on the edges.
# Scratch data dirs hold only the tissue maps + box5; outputs go under ideal_ref, never GUI_output.
#
#   bash scripts/benchmark/spectrosurfer_box5.sh [series ...]
set -euo pipefail
ROOT=~/Desktop/ideal_ref/sim_cortical_nifti/mrspeclab_coils
SIMS=~/Desktop/MRS_data/mrsi_sims/sim_cortical
GUI=~/Desktop/GUI_output
SERIES=("${@:-8 9 10 11 12 13}")
read -r -a SERIES <<< "${SERIES[*]}"
for s in "${SERIES[@]}"; do
  scan=sim_cortical_$s
  data=$ROOT/spectrosurfer_data/$scan
  mkdir -p "$data"
  ln -sfn "$SIMS/9901_${s}_1_pfile.7" "$data/9901_${s}_1_pfile.7"
  for t in gm wm csf; do cp "$GUI/${scan}_percentages_$t.txt" "$data/"; done
  uv run python - "$GUI/${scan}_r_subcort.csv" "$data/${scan}_percentages_box5.txt" <<'E'
import sys, pandas as pd
g = pd.read_csv(sys.argv[1], skipinitialspace=True); g.columns = [c.strip() for c in g.columns]
c0, r0, nc = g.Col.min(), g.Row.min(), g.Col.max() - g.Col.min() + 1
w = lambda i: 1.0 if 12 <= i <= 20 else (0.5 if i in (11, 21) else 0.0)
lines = ["mask_value tissue%"]
for r in range(g.Row.min(), g.Row.max() + 1):
    for c in range(g.Col.min(), g.Col.max() + 1):
        lines.append(f"{(r - r0) * nc + (c - c0) + 1} {w(r) * w(c):.6f}")
open(sys.argv[2], "w").write("\n".join(lines) + "\n")
E
  pfile=$(ls "$data"/9901_${s}_1_pfile.7/P*.7)
  for arm in default prewhiten; do
    out=$ROOT/spectrosurfer_$arm
    extra=()
    [[ $arm == prewhiten ]] && extra=(--prewhiten)
    uv run mrsi-recon --data-dir "$data" --pfile "$pfile" --scan-id "$scan" --out-dir "$out" \
      --workers 8 --no-spectra-png ${extra[@]+"${extra[@]}"} > "$out.$scan.log" 2>&1 || echo "FAILED $arm $scan"
    echo "$arm $scan done"
  done
done
