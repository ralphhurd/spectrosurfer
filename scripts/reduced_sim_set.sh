#!/bin/sh
# Assemble the reduced simulated set: the distributable subset of the matrix.
#
# The full 60-cell matrix is ~15 GB and ~2 hours to fit -- too much to send to
# another site, and too slow for an install check. This takes a slice of it built
# for RELIABILITY rather than coverage: one noise level, three linewidths, and
# ALL FIVE SEEDS at each.
#
#   linewidth  0.03 / 0.05 / 0.07 ppm (Voigt input)
#   noise      nominal only
#   seeds      0-4 at every linewidth
#
# 15 cells: ~3.8 GB, 5.5 minutes to fit on 18 workers.
#
# 🔑 **Why five seeds and not more conditions.** A single-seed cell is one draw,
# not an estimate. The first cut of this set had one seed for five of its six
# conditions and FAILED the truth check at 21.3 % on Glu at 0.07 -- purely
# because it shipped seed 0, the worst of that cell's five (3.8, 4.9, 12.1,
# 15.9, 21.3). Individual seeds reach 23.6 % across the full matrix where 5-seed
# medians reach only 15.7 %. Medians over five seeds are what let the gate go
# back to 20 %.
#
# 🔑 **Why 0.02 was dropped.** It never bound the gate, its reported FWHM is the
# least trustworthy (0.010 for a 0.020 input), and it is where Glu is most
# noise-sensitive. Removing it costs nothing and saves 5 cells.
#
# ⚠️ **What actually limits the gate is MYO, and it is real.** Its bias runs
# -9.7 / -12.4 / -15.7 % across 0.03 / 0.05 / 0.07 -- a genuine monotone
# linewidth effect, not scatter. So the tolerance cannot go below ~18 % while
# 0.07 is included, and that is the right kind of limit: set by physics we
# understand rather than by sampling noise.
#
# ⚠️ P-files do not compress -- gzip -1 gets 257 MB to 238 MB, because the data
# is noise-dominated. Distribution size is irreducible; send fewer cells rather
# than expecting an archive to shrink them.

set -e

SIMS=${SIMS:-$HOME/Desktop/mrsi_data_sims}
OUT=${OUT:-$HOME/Desktop/mrsi_data_sims_reduced}

CELLS=""
for fw in 030 050 070; do
  for sd in 0 1 2 3 4; do
    CELLS="$CELLS sim_fw${fw}_nz100_s${sd}"
  done
done

mkdir -p "$OUT"
for c in $CELLS; do
  if [ ! -d "$SIMS/$c" ]; then
    echo "!!! missing $c -- build the matrix first (scripts/build_sim_matrix.sh)" >&2
    exit 1
  fi
  echo "=== $c ==="
  rsync -a "$SIMS/$c/" "$OUT/$c/"
done

echo
echo "reduced set: $(ls -d "$OUT"/*/ | wc -l | tr -d ' ') cells, $(du -sh "$OUT" | cut -f1) in $OUT"
echo "fit it with:  SIMS=$OUT OUT=\$HOME/Desktop/out_sims_reduced sh scripts/fit_sim_matrix.sh"
