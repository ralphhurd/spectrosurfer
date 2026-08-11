#!/bin/sh
# Fit every cell of the simulated matrix. Recon only -- a simulation has no T1
# and no phase map, so there is no figures step to skip.
#
# Idempotent: a cell whose regional results already exist is skipped, so this can
# be interrupted and resumed, or re-run after adding cells to the matrix.
#
# ~3 min per cell at 12 workers, so the full 60-cell matrix is about 3 hours.
# For a quick check use scripts/reduced_sim_set.sh instead.

set -e

SIMS=${SIMS:-$HOME/Desktop/mrsi_data_sims}
OUT=${OUT:-$HOME/Desktop/out_sims}
WORKERS=${WORKERS:-12}

mkdir -p "$OUT"
total=$(ls -d "$SIMS"/*/ | wc -l | tr -d ' ')
i=0
for d in "$SIMS"/*/ ; do
  i=$((i + 1))
  id=$(basename "$d")
  if [ -f "$OUT/${id}_regional_results.csv" ]; then
    echo "=== [$i/$total] $id (already fitted, skipping) ==="
    continue
  fi
  echo "=== [$i/$total] $id ==="
  uv run --extra imaging mrsi-recon --data-dir "$d" --out-dir "$OUT" \
      --workers "$WORKERS" || echo "!!! $id FAILED, continuing"
done
echo "fits complete: $(ls "$OUT"/*_regional_results.csv 2>/dev/null | wc -l | tr -d ' ') cells fitted in $OUT"
