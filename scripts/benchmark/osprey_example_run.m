function osprey_example_run(exampleJob, outDir, ospreyRoot, basisMat, basisOut, zSlice)
%OSPREY_EXAMPLE_RUN  Run one of Osprey-MRSI's shipped MRSI example jobs unchanged and export
%   what SpectroSurfer needs to fit the same data (RH, 2026-11-02).
%
%   exampleJob: path of the example job (e.g. exampledata/mrsi/Siemens/TE_35/jobMRSI_TE_35_RDA_NII.m);
%   only its outputFolder (and a copy of its anatomy) is redirected to outDir. It runs
%   Osprey's own pipeline order (osprey_pipeline.m), except that every voxel is fitted
%   (MRSImask = ones) so the per-voxel comparison covers the whole grid.
%
%   Writes in outDir:
%   * <basisOut>: the job's basis as an LCModel .BASIS (FID-A io_writelcmBASIS: no MM;
%     metabolite names as Osprey's, renamed later on the Python side);
%   * osprey_spectra.mat: raw (as loaded) and processed (after OspreyProcess) FIDs,
%     x-y-t, plus dwell time and Bo, so the processed grid can be written as NIfTI-MRS;
%   * osprey_voxels.csv: x, y, metabolite, amplitude, relCRLB, raw first point
%     (score_sim_grids.py format), and osprey_qm.csv: op_getSNR / op_getLW on raw and
%     processed spectra (osprey_qm.m format);
%   * osprey_timings.json.
%
%   matlab -batch "osprey_example_run(job, outDir, ospreyRoot, basisMat, basisOut)" < /dev/null

addpath(genpath(ospreyRoot));
if nargin < 6 || isempty(zSlice), zSlice = 1; end   % multi-slice: fit and export this slice only
addpath(fileparts(mfilename('fullpath')));
if ~exist(outDir, 'dir'), mkdir(outDir); end

% the basis, for LCModel
S = load(basisMat);
io_writelcmBASIS(S.BASIS, basisOut, 'Osprey', 'PRESS');

% the job, unchanged except where it writes ([^\n]: MATLAB's '.' also matches newlines)
ex = fileread(exampleJob);
ex = regexprep(ex, '(?m)^outputFolder[ \t]*=[^\n]*', sprintf('outputFolder = ''%s'';', outDir));
assert(contains(ex, sprintf('outputFolder = ''%s''', outDir)), 'outputFolder line not found');
% the anatomy is copied: OspreySeg writes SPM's c1-c4 maps beside it, never into the clone
tok = regexp(ex, '(?m)^files_nii[ \t]*=[ \t]*\{([^\n]*)\};', 'tokens', 'once');
anat = eval(tok{1});
anatDir = fullfile(outDir, 'anat'); if ~exist(anatDir, 'dir'), mkdir(anatDir); end
[~, an, ae] = fileparts(anat); copyfile(anat, fullfile(anatDir, [an ae]));
ex = regexprep(ex, '(?m)^files_nii[ \t]*=[^\n]*', sprintf('files_nii = {''%s''};', fullfile(anatDir, [an ae])));
jobFile = fullfile(outDir, 'job_example.m');
fid = fopen(jobFile, 'w'); fprintf(fid, '%s', ex); fclose(fid);

if MRSCont_nz(jobFile) > 1, maskArg = zSlice; else, maskArg = true; end
[MRSCont, T] = osprey_pipeline(jobFile, maskArg);
T.slice = zSlice;
raw = MRSCont.raw{1};
A = MRSCont.processed.A{1};
raw_fids = squeeze(raw.fids(:, :, :, zSlice)); proc_fids = squeeze(A.fids(:, :, :, zSlice));   %#ok<NASGU>
nz = raw.nZvoxels; %#ok<NASGU>
dwell = A.dwelltime; Bo = A.Bo; te = A.te; spectralwidth = A.spectralwidth; %#ok<NASGU>
save(fullfile(outDir, 'osprey_spectra.mat'), 'raw_fids', 'proc_fids', 'dwell', 'Bo', 'te', 'spectralwidth', 'zSlice', 'nz', '-v7');

% Osprey's S/N and linewidth per voxel
fid = fopen(fullfile(outDir, 'osprey_qm.csv'), 'w');
fprintf(fid, 'x,y,raw_fid0_re,raw_fid0_im,snr_raw,fwhm_raw_hz,snr_proc,fwhm_proc_hz\n');
for x = 1:A.nXvoxels
    for y = 1:A.nYvoxels
        r = op_takeVoxel(raw, [x y zSlice]); p = op_takeVoxel(A, [x y zSlice]);
        q = [safe(@() op_getSNR(r)), safe(@() op_getLW(r, 1.8, 2.2)), safe(@() op_getSNR(p)), safe(@() op_getLW(p, 1.8, 2.2))];
        f0 = raw.fids(1, x, y, zSlice);
        fprintf(fid, '%d,%d,%.8g,%.8g,%.6g,%.6g,%.6g,%.6g\n', x, y, real(f0), imag(f0), q);
    end
end
fclose(fid);

R = get_MRSI_amplitudes(MRSCont.fit.metab);
names = MRSCont.fit.metab{find(~cellfun('isempty', MRSCont.fit.metab), 1)}.Model{end}.CRLB.Properties.VariableNames;
fid = fopen(fullfile(outDir, 'osprey_voxels.csv'), 'w');
fprintf(fid, 'x,y,metabolite,amplitude,relCRLB,raw_fid0_re,raw_fid0_im\n');
for x = 1:A.nXvoxels
    for y = 1:A.nYvoxels
        if isempty(MRSCont.fit.metab{x, y, zSlice}), continue, end
        f0 = raw.fids(1, x, y, zSlice);
        for m = 1:numel(names)
            fprintf(fid, '%d,%d,%s,%.8g,%.6g,%.8g,%.8g\n', x, y, names{m}, R.amplitudes(m, x, y, zSlice), ...
                    R.relCRLBs(m, x, y, zSlice), real(f0), imag(f0));
        end
    end
end
fclose(fid);
fid = fopen(fullfile(outDir, 'osprey_timings.json'), 'w');
fprintf(fid, '%s', jsonencode(T, 'PrettyPrint', true)); fclose(fid);
disp(T);
end

function v = safe(fn)
try
    v = fn();
    if isempty(v) || ~isfinite(v(1)), v = NaN; else, v = v(1); end
catch
    v = NaN;
end
end

function nz = MRSCont_nz(jobFile)
% the number of slices, from the job's metabolite file (before the full run)
MRSCont = OspreyJob(jobFile, 0, '11');
MRSCont = OspreyLoad(MRSCont);
nz = MRSCont.raw{1}.nZvoxels;
end
