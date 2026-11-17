function osprey_six_ways_components(niiDir, outMat, ospreyRoot, maxDraws, basisFile, procFile)
%OSPREY_SIX_WAYS_COMPONENTS  As osprey_six_ways.m, but keeps the fitted SPECTRA (RH, 2026-11-17).
%   For the background figure (background_residual_figure.py): per condition, the data,
%   complete fit, spline baseline and the MM + lipid part of the model (basis columns whose
%   names contain 'MM' or 'Lip', as Osprey's plotFit1D splits them), real part, on
%   Osprey's own (zero-filled) ppm axis, for the noiseless spectrum and draws 1..maxDraws.
%
%   osprey_six_ways_components(niiDir, outMat, ospreyRoot[, maxDraws[, basisFile[, procFile]]])
%   Writes outMat with a struct array C: cond, ppm, data, fit, baseline, mmlip, scale, range (fit ppm)
%   (columns = noiseless, draw 1, draw 2, ...); amplitudes are Osprey's scaled units.
%   Run ONE call per MATLAB session (-batch): a second Osprey call in the same session
%   crashed with std::exception after the first had saved (R2026b, 2026-11-17).

if nargin < 4 || isempty(maxDraws), maxDraws = 30; end
addpath(genpath(ospreyRoot));
if ~isempty(which('pad')) && startsWith(which('pad'), ospreyRoot)
    error('Osprey''s libraries/pad/pad.m shadows MATLAB pad(); apply osprey_patches/0002');
end
if isempty(which('spm_check_version'))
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
fprintf('procedure %s\nbasis %s\n', proc, basisFile);

files = dir(fullfile(niiDir, '*_draws.nii.gz'));
C = struct('cond', {}, 'ppm', {}, 'data', {}, 'fit', {}, 'baseline', {}, 'mmlip', {}, 'scale', {}, 'range', {});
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
    scale = max(real(nl.specs(nl.ppm > -2 & nl.ppm < 10))) / max(max(real(B.specs(B.ppm > -2 & B.ppm < 10, :))));
    out = cell(1, numel(jobs));
    t0 = tic;
    parfor k = 1:numel(jobs)
        m = Osprey_gLCM(jobs{k}, proc, 0, 0, scale, 0, 0, B, 1, 0);
        obj = m{1};
        F = obj.Model{end}.fit;
        names = obj.BasisSets.names(logical(obj.BasisSets.includeInFit(end, :)));
        isMM = contains(names, 'MM') | contains(names, 'Lip');
        mm = zeros(size(F.fit, 1), 1);
        if any(isMM)
            mm = sum(F.metabs(:, isMM), 2);
        end
        out{k} = struct('ppm', obj.Data.ppm(:), ...
                        'data', real(fftshift(fft(obj.Data.fids, [], 1), 1)), ...
                        'fit', real(F.fit), 'baseline', real(F.baseline), 'mmlip', real(mm), ...
                        'range', obj.Options{end}.optimFreqFitRange);
    end
    c.cond = cond; c.ppm = out{1}.ppm; c.scale = scale; c.range = out{1}.range;
    for fld = {'data', 'fit', 'baseline', 'mmlip'}  % columns: noiseless, draws
        c.(fld{1}) = cell2mat(cellfun(@(o) o.(fld{1}), out, 'UniformOutput', false));
    end
    C(end + 1) = c; %#ok<AGROW>
    fprintf('%s: %d fits in %.0f s\n', cond, numel(jobs), toc(t0));
end
save(outMat, 'C', '-v7');
end
