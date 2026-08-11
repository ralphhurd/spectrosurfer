#!/bin/sh
# Assemble the reduced simulated set: the distributable subset of the matrix.
#
# The full 60-cell matrix is ~15 GB and ~2 hours to fit -- too much to send to
# another site, and too slow for an install check. This picks 8 cells that cover
# all three axes by SHARING A HUB: every cell differs from sim_fw050_nz100_s0 in
# exactly one respect, so each axis is read against a common reference rather
# than against a different cell each time.
#
#   linewidth   fw020 fw030 fw050 fw070   at nz100 s0   (the scientific axis)
#   noise       nz080 nz120              at fw050 s0   (robustness)
#   seed        s1 s2                    at fw050 nz100 (run-to-run spread)
#
# 8 cells: ~2.1 GB, ~25 minutes to fit at 12 workers.
#
# ⚠️ P-files do not compress -- gzip -1 gets 257 MB to 238 MB, because the data
# is noise-dominated. Distribution size is irreducible; send fewer cells rather
# than expecting an archive to shrink them. The 4-cell linewidth ladder alone
# (~1 GB, ~12 min) is the smaller option if size binds.

set -e

SIMS=${SIMS:-$HOME/Desktop/mrsi_data_sims}
OUT=${OUT:-$HOME/Desktop/mrsi_data_sims_reduced}

CELLS="sim_fw020_nz100_s0 sim_fw030_nz100_s0 sim_fw050_nz100_s0 sim_fw070_nz100_s0
       sim_fw050_nz080_s0 sim_fw050_nz120_s0
       sim_fw050_nz100_s1 sim_fw050_nz100_s2"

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
