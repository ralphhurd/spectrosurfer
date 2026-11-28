function osprey_six_ways(niiDir, outCsv, ospreyRoot, maxDraws, basisFile, procFile)
%OSPREY_SIX_WAYS  Fit the ACC background six-ways NIfTI-MRS set with Osprey-MRSI's
%   per-voxel fitter (Osprey_gLCM), exactly as MRSI_gLCM_wrapper.m calls it, one
%   noise draw at a time (RH, 2026-11-02; docs/osprey-mrsi-benchmark-plan.md).
%
%   Model: Osprey-MRSI's default MRSI procedure 3Step_Spline_invivo_Reg_Optim_MRSI.json
%   (its own MM/lipid definitions, MMLipLCModel.json) with Osprey's shipped GE basis
%   BASIS_GE_UnEdited_sLASER_GABA30_noMM.mat; zero-filling on (the wrapper default).
%   No MRSI preprocessing (L2 water/lipid removal, alignment): the sims are clean.
%
%   osprey_six_ways(niiDir, outCsv, ospreyRoot[, maxDraws[, basisFile]])
%   basisFile: an Osprey BASIS .mat to use instead of the GE default, e.g. ours
%   converted by osprey_basis_from_lcmodel.m (the basis-swap run).
%   procFile: a model-procedure JSON instead of the default, e.g.
%   osprey_procedures/3Step_Spline_LCModelMatched.json.
%   Writes a long CSV: condition, draw (0 = noiseless), metabolite, amplitude, relCRLB.

if nargin < 4 || isempty(maxDraws), maxDraws = Inf; end
addpath(genpath(ospreyRoot));
% Needs the clone at Osprey b0bd1b1590 + scripts/benchmark/osprey_patches/ (R2026b):
% 0001 drops lsqnonlin's removed 'CheckGradients' option; 0002 removes libraries/pad/pad.m,
% an unused duplicate that shadows MATLAB's pad() and breaks optimoptions.
if ~isempty(which('pad')) && startsWith(which('pad'), ospreyRoot)
    error('Osprey''s libraries/pad/pad.m shadows MATLAB pad(); apply osprey_patches/0002');
end
if isempty(which('spm_check_version'))        % SPM12 not installed: platform-check stand-in
    addpath(fullfile(fileparts(mfilename('fullpath')), 'matlab_shims'));
end
if nargin >= 6 && ~isempty(procFile)
    proc = procFile;
else
    proc = which(fullfile('model-procedures', 'mrsi', '3Step_Spline_invivo_Reg_Optim_MRSI.json'));
end
if nargin < 5 || isempty(basisFile)
    basisFile = fullfile(ospreyRoot, 'fit', 'basissets', 'mrsi', 'BASIS_GE_UnEdited_sLASER_GABA30_noMM.mat');
end
B0 = load(basisFile); B0 = fit_sortBasisSet(B0.BASIS);
if any(strcmp(B0.name, 'MMexp'))
    % A measured-MM column (mm_basis/mm_priors.py, RH 2026-11-28) fitted without mmdef: count it
    % as a metabolite so it gets Osprey's default lineshape/shift priors (as a fixed-shape basis
    % function; LCModel treats the same entry so). As an MM with no MMLipConfig its priors are
    % 0 Hz with SD 0, and the first model evaluation is NaN.
    B0.nMets = B0.nMets + B0.nMM; B0.nMM = 0;
end
fprintf('procedure %s\nbasis %s\n', proc, basisFile);

files = dir(fullfile(niiDir, '*_draws.nii.gz'));
fid = fopen(outCsv, 'w');
fprintf(fid, 'condition,draw,metabolite,amplitude,relCRLB\n');
for f = 1:numel(files)
    cond = erase(files(f).name, '_draws.nii.gz');
    d = io_loadspec_niimrs(fullfile(niiDir, files(f).name));
    nl = io_loadspec_niimrs(fullfile(niiDir, [cond '_noiseless.nii.gz']));
    B = fit_resampleBasis(nl, B0); B.centerFreq = 4.68;
    nDraw = min(d.averages, maxDraws);
    jobs = cell(1, nDraw + 1);
    jobs{1} = nl;
    for k = 1:nDraw
        jobs{k + 1} = op_takeaverages(d, k);
    end
    % one scale for the condition, from the noiseless spectrum (as the wrapper does
    % from the centre voxel)
    scale = max(real(nl.specs(nl.ppm > -2 & nl.ppm < 10))) / max(max(real(B.specs(B.ppm > -2 & B.ppm < 10, :))));
    models = cell(1, numel(jobs));
    t0 = tic;
    parfor k = 1:numel(jobs)
        models(k) = Osprey_gLCM(jobs{k}, proc, 0, 0, scale, 0, 0, B, 1, 1);
    end
    for k = 1:numel(jobs)
        M = models{k}.Model{end};
        names = M.CRLB.Properties.VariableNames;
        amp = M.parsOut.metAmpl(1, :);
        crlb = M.CRLB{:, :};
        for m = 1:numel(names)
            a = NaN;
            if m <= numel(amp), a = amp(m); end
            fprintf(fid, '%s,%d,%s,%.8g,%.6g\n', cond, k - 1, names{m}, a, crlb(m));
        end
    end
    fprintf('%s: %d fits in %.0f s\n', cond, numel(jobs), toc(t0));
end
fclose(fid);
end
