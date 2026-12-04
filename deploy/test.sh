#!/bin/bash
# deploy/test.sh <release-dir>
# Run by /opt/spectrosurfer/bin/deploy as ralphh, from an empty temporary folder, on the
# locked-down (root-owned, read-only) release. Exit 0 means the release may go live.
# Tests listed in deploy/known-failures.txt are deselected.
# - Without this file, deploy runs the same command itself.
set -euo pipefail
p=$1/mrsi-lcmodel-pipeline
deselect=()
if [[ -f $p/deploy/known-failures.txt ]]; then
    while read -r id; do
        if [[ -n $id && $id != \#* ]]; then deselect+=(--deselect "$id"); fi
    done < "$p/deploy/known-failures.txt"
fi
exec "$p/.venv/bin/python" -m pytest -q -p no:cacheprovider -p no:pytest-qt --rootdir "$p" \
    "${deselect[@]}" "$p/tests"
