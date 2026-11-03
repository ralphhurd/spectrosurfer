#!/bin/bash
# Osprey-MRSI default / our-basis / LCModel-matched arms on the six sim_cortical grids with its
# L2 water and lipid removal OFF (RH, 2026-11-02). Then score_sim_grids.py and
# osprey_no_removal_figure.py. Needs the Osprey clone with osprey_patches/ applied; ~1.5 h.
cd /Users/ralphh/Desktop/mrsi-lcmodel-pipeline
BM=$PWD/scripts/benchmark; N=$HOME/Desktop/ideal_ref/sim_cortical_nifti; R=$HOME/Desktop/osprey-mrsi
BAS=$HOME/Desktop/ideal_ref/background_six_ways/osprey_ourbasis/BASIS_spectrosurfer_slaser30.mat
PROC=$BM/osprey_procedures/3Step_Spline_LCModelMatched.json
F="{"; for se in 8 9 10 11 12 13; do F="$F'$N/sim_cortical_${se}_mrsi_box.nii.gz',"; done; F="${F%,}}"
X="opts.MRSI.NuisanceRemoval.lipid.type = ''none''; opts.MRSI.NuisanceRemoval.water.type = ''none'';"
for arm in default ourbasis matched; do
  O=$N/osprey_${arm}_nonuis; mkdir -p $O
  case $arm in default) A="''"; P="''";; ourbasis) A="'$BAS'"; P="''";; matched) A="'$BAS'"; P="'$PROC'";; esac
  echo "=== $(date +%H:%M) $arm"
  perl -e 'alarm shift; exec @ARGV' 5400 /Applications/MATLAB_R2026b.app/bin/matlab -batch "addpath('$BM'); parpool('Processes', 10); osprey_mrsi_grids($F, '$O', '$R', $A, $P, '$X')" < /dev/null > $O/run.log 2>&1
  echo "rc=$? $(ls $O/*.csv 2>/dev/null | wc -l) series"
done
echo "=== $(date +%H:%M) done"
