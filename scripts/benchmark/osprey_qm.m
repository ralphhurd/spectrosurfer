function osprey_qm(niiFiles, outDir, ospreyRoot)
%OSPREY_QM  Osprey's own S/N and linewidth per voxel of our NIfTI-MRS grids (RH, 2026-11-02).
%
%   For the S/N / FWHM comparison with LCModel (score_snr_fwhm.py). Osprey's definitions
%   (FID-A, as osp_processUnEdited uses them):
%   * S/N  = op_getSNR: NAA magnitude peak height (1.8-2.2 ppm) over the SD of the
%            real noise at -2 to 0 ppm after a quadratic detrend;
%   * FWHM = op_getLW(.., 1.8, 2.2): NAA peak width in Hz (8x zero-padded; the smaller
%            of the measured and the fitted width).
%   Each is computed twice per voxel: on the spectrum as Osprey loads it (our recon,
%   "raw") and after OspreyProcess (the GE TE 30 MRSI example's processing: L2 water and
%   lipid removal, CC frequency alignment, first-point phase), so the definition and
%   the processing can be told apart. No fit is run.
%
%   Writes <outDir>/<stem>_osprey_qm.csv: x, y, raw_fid0_re/im (to match voxels),
%   snr_raw, fwhm_raw_hz, snr_proc, fwhm_proc_hz.
%
%   matlab -batch "osprey_qm({'a.nii.gz', ...}, outDir, ospreyRoot)" < /dev/null

addpath(genpath(ospreyRoot));
addpath(fileparts(mfilename('fullpath')));
if ischar(niiFiles), niiFiles = {niiFiles}; end
if ~exist(outDir, 'dir'), mkdir(outDir); end
basisFile = fullfile(ospreyRoot, 'fit', 'basissets', 'mrsi', 'BASIS_GE_UnEdited_sLASER_GABA30_noMM.mat');
for f = 1:numel(niiFiles)
    nii = niiFiles{f};
    [~, stem] = fileparts(erase(nii, '.gz'));
    jobDir = fullfile(outDir, stem);
    if ~exist(jobDir, 'dir'), mkdir(jobDir); end
    jobFile = fullfile(jobDir, ['job_' stem '.m']);
    write_job(jobFile, nii, jobDir, basisFile);
    MRSCont = OspreyJob(jobFile, 0, '11');
    MRSCont = OspreyLoad(MRSCont);
    raw = MRSCont.raw{1};
    MRSCont = OspreyProcess(MRSCont);
    A = MRSCont.processed.A{1};
    fid = fopen(fullfile(outDir, [stem '_osprey_qm.csv']), 'w');
    fprintf(fid, 'x,y,raw_fid0_re,raw_fid0_im,snr_raw,fwhm_raw_hz,snr_proc,fwhm_proc_hz\n');
    for x = 1:A.nXvoxels
        for y = 1:A.nYvoxels
            r = op_takeVoxel(raw, [x y 1]);
            p = op_takeVoxel(A, [x y 1]);
            q = [safe(@() op_getSNR(r)), safe(@() op_getLW(r, 1.8, 2.2)), ...
                 safe(@() op_getSNR(p)), safe(@() op_getLW(p, 1.8, 2.2))];
            f0 = raw.fids(1, x, y);
            fprintf(fid, '%d,%d,%.8g,%.8g,%.6g,%.6g,%.6g,%.6g\n', x, y, real(f0), imag(f0), q);
        end
    end
    fclose(fid);
    fprintf('%s: %dx%d voxels\n', stem, A.nXvoxels, A.nYvoxels);
end
end

function v = safe(fn)
try
    v = fn();
    if isempty(v) || ~isfinite(v(1)), v = NaN; else, v = v(1); end
catch
    v = NaN;
end
end

function write_job(jobFile, nii, outDir, basisFile)
ex = fileread(which(fullfile('exampledata', 'mrsi', 'GE', 'TE_30', 'jobMRSI_TE_30_P_NII.m')));
cut = strfind(ex, '%%% 3. SPECIFY MRS DATA AND STRUCTURAL IMAGING FILES');
body = ex(1:cut - 1);
body = strrep(body, "opts.MRSI.LCM.BasisSetFile = {which('/fit/basissets/mrsi/BASIS_GE_UnEdited_sLASER_GABA30_noMM.mat')};", ...
              sprintf("opts.MRSI.LCM.BasisSetFile = {'%s'};", basisFile));
tail = sprintf(['dataScenario = ''invivo'';\nfiles = {''%s''};\nfiles_ref = {};\nfiles_w = {};\n', ...
                'files_nii = {};\nfile_stat = '''';\noutputFolder = ''%s'';\n'], nii, outDir);
fid = fopen(jobFile, 'w'); fprintf(fid, '%s', body); fprintf(fid, '%s', tail); fclose(fid);
end
