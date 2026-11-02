function v = spm_check_version(varargin)
%SPM_CHECK_VERSION  Stand-in for SPM12's platform check, so Osprey-MRSI's fitter runs
%   without SPM installed (osp_platform calls it only to tell MATLAB from Octave).
%   SPM itself (co-registration, segmentation) is not needed for the benchmark fits.
%   Used only by scripts/benchmark/osprey_six_ways.m; shadowed by a real SPM if present.
if exist('OCTAVE_VERSION', 'builtin'), v = 'octave'; else, v = 'matlab'; end
end
