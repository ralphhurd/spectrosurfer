#!/bin/sh
# Build the simulated study matrix: linewidth x noise x seed.
#
# One truth serves every cell -- the WHOLE-GRID truth, which has the
# best-determined composition (81 sub-voxels, NAA/(Cre+PCr) 1.109) -- because
# --basis builds the metabolites from the basis set rather than the .COORD
# curves. That is what reaches 0.02 ppm, and it keeps composition CONSTANT along
# the linewidth axis. Building each rung from a different `mrsi-truth --sharpest`
# would confound linewidth with composition (1.109 -> 1.679, non-monotonic).
#
# The noise sigma is FIXED across linewidths, calibrated once at 0.05 ppm (near
# the in vivo median of 0.048) to a per-voxel S/N matching the real study. So a
# narrower line shows HIGHER S/N, which is the physical effect a better shim has
# -- exactly the comparison the matrix exists to make.
#
# Seeds are matched: the same seed draws the same noise array in every cell, so
# a difference between cells is the condition and not the draw.
#
# ~257 MB per cell; 4 x 3 x 5 = 60 cells is about 15 GB.

set -e

TRUTH=${TRUTH:-$HOME/Desktop/truth/testcsi53_sum_truth.npz}
TEMPLATE=${TEMPLATE:-$HOME/Desktop/mrsi_data/testcsi_test}
BASIS=${BASIS:-$HOME/Desktop/local_lcmodel/basis-sets/slaser_30ms_37c_no_mm_pol_Oct_22_std.basis}
OUT=${OUT:-$HOME/Desktop/mrsi_data_sims}

# Calibrated at 0.05 ppm, --target-snr 3.0 (spectral), which lands near the real
# study's per-voxel LCModel S/N of ~8. Re-derive with --target-snr if the truth
# or the basis changes; it is in the phantom's own units and not portable.
SIGMA=${SIGMA:-4.16079e+13}

mkdir -p "$OUT"
for fw in 020 030 050 070; do
  for nz in 080 100 120; do
    for s in 0 1 2 3 4; do
      lw=$(awk "BEGIN{printf \"%.3f\", $fw/1000}")
      sig=$(awk "BEGIN{printf \"%.6g\", $SIGMA*$nz/100}")
      id="sim_fw${fw}_nz${nz}_s${s}"
      if [ -f "$OUT/$id/sim_pfile.7/P00000.7" ]; then
        echo "=== $id (exists, skipping) ==="
        continue
      fi
      echo "=== $id  linewidth $lw  sigma $sig ==="
      uv run --extra imaging mrsi-sim-pfile \
        --truth "$TRUTH" --template "$TEMPLATE" --basis "$BASIS" \
        --out-dir "$OUT/$id" --linewidth "$lw" --noise-sigma "$sig" \
        --seed "$s" --scan-id "$id"
    done
  done
done
echo "matrix complete: $(find "$OUT" -name 'P00000.7' | wc -l) cells in $OUT"
