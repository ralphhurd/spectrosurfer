function osprey_mrsi_grids(niiFiles, outDir, ospreyRoot, basisFile, procFile, extraOpts)
%OSPREY_MRSI_GRIDS  Osprey-MRSI's native MRSI processing and gLCM fit on our NIfTI-MRS
%   grids (sim_cortical), per voxel (RH, 2026-11-02; benchmark plan phase 2).
%
%   For each grid a job is written from Osprey's GE TE 30 MRSI example
%   (exampledata/mrsi/GE/TE_30/jobMRSI_TE_30_P_NII.m): L2-basis water and lipid
%   removal, CC frequency alignment with lipid removal, first-point phasing, the
%   3Step_Spline_invivo_Reg_Optim_MRSI.json metabolite procedure and
%   1Step_water_in_vivo.json, zero-fill on. Coregistration and segmentation are
%   skipped (no T1; SPM12 not installed), so the fit mask is the whole grid (pass a
%   PRESS-box crop). Writes <outDir>/<stem>_osprey_voxels.csv: x, y (Osprey's voxel
%   indices, 1-based), metabolite, amplitude, relCRLB, plus the raw first point of
%   each voxel so the indices can be matched to the file.
%
%   osprey_mrsi_grids({'.../sim_cortical_8_mrsi_box.nii.gz', ...}, outDir, ospreyRoot[, basisFile[, procFile]])
%   basisFile: an Osprey BASIS .mat (default: its GE sLASER TE 30); procFile: a metabolite
%   model-procedure JSON (default: the example's 3Step_Spline_invivo_Reg_Optim_MRSI.json);
%   extraOpts: job lines appended after the example's options, e.g.
%   "opts.MRSI.NuisanceRemoval.lipid.type = 'none';" (processing ablations).
%
%   Run headless with stdin closed: matlab -batch "..." < /dev/null. With stdin open the
%   run waited forever inside OspreyLoad (a prompt); closed, it runs: sim_cortical_8,
%   165 voxels, 376 s on this Mac. MRSI_gLCM_wrapper restarts its own pool on all cores.

addpath(genpath(ospreyRoot));
if isempty(which('spm_check_version'))
    addpath(fullfile(fileparts(mfilename('fullpath')), 'matlab_shims'));
end
if nargin < 4 || isempty(basisFile)
    basisFile = fullfile(ospreyRoot, 'fit', 'basissets', 'mrsi', 'BASIS_GE_UnEdited_sLASER_GABA30_noMM.mat');
end
if nargin < 5, procFile = ''; end
if nargin < 6, extraOpts = ''; end
if ischar(niiFiles), niiFiles = {niiFiles}; end
if ~exist(outDir, 'dir'), mkdir(outDir); end
for f = 1:numel(niiFiles)
    nii = niiFiles{f};
    [~, stem] = fileparts(erase(nii, '.gz'));
    jobDir = fullfile(outDir, stem);
    if ~exist(jobDir, 'dir'), mkdir(jobDir); end
    jobFile = fullfile(jobDir, ['job_' stem '.m']);
    write_job(jobFile, nii, jobDir, basisFile, procFile, extraOpts);
    t0 = tic;
    MRSCont = OspreyJob(jobFile, 0, '11');
    MRSCont = OspreyLoad(MRSCont);
    MRSCont = OspreyProcess(MRSCont);
    A = MRSCont.processed.A{1};
    MRSCont.MRSImask = ones(A.nXvoxels, A.nYvoxels, A.nZvoxels);
    MRSCont = MRSI_gLCM_wrapper(MRSCont, MRSCont.opts.MRSI.LCM.ModelProcedureFileMetabolites, ...
        MRSCont.opts.MRSI.LCM.ModelProcedureFileWater, MRSCont.opts.MRSI.LCM.BasisSetFile, ...
        MRSCont.opts.MRSI.LCM.MetabSpecName, 1, MRSCont.opts.MRSI.LCM.zerofill);
    R = get_MRSI_amplitudes(MRSCont.fit.metab);
    names = MRSCont.fit.metab{find(~cellfun('isempty', MRSCont.fit.metab), 1)}.Model{end}.CRLB.Properties.VariableNames;
    raw = MRSCont.raw{1};
    fid = fopen(fullfile(outDir, [stem '_osprey_voxels.csv']), 'w');
    fprintf(fid, 'x,y,metabolite,amplitude,relCRLB,raw_fid0_re,raw_fid0_im\n');
    for x = 1:A.nXvoxels
        for y = 1:A.nYvoxels
            if isempty(MRSCont.fit.metab{x, y, 1}), continue, end
            f0 = raw.fids(1, x, y);
            for m = 1:numel(names)
                fprintf(fid, '%d,%d,%s,%.8g,%.6g,%.8g,%.8g\n', x, y, names{m}, R.amplitudes(m, x, y, 1), ...
                        R.relCRLBs(m, x, y, 1), real(f0), imag(f0));
            end
        end
    end
    fclose(fid);
    fprintf('%s: %dx%d voxels fitted in %.0f s\n', stem, A.nXvoxels, A.nYvoxels, toc(t0));
end
end

function write_job(jobFile, nii, outDir, basisFile, procFile, extraOpts)
ex = fileread(which(fullfile('exampledata', 'mrsi', 'GE', 'TE_30', 'jobMRSI_TE_30_P_NII.m')));
% keep the example's processing/model options; replace data, anatomy, mask and output
cut = strfind(ex, '%%% 3. SPECIFY MRS DATA AND STRUCTURAL IMAGING FILES');
body = ex(1:cut - 1);
body = strrep(body, "opts.MRSI.LCM.BasisSetFile = {which('/fit/basissets/mrsi/BASIS_GE_UnEdited_sLASER_GABA30_noMM.mat')};", ...
              sprintf("opts.MRSI.LCM.BasisSetFile = {'%s'};", basisFile));
if ~isempty(procFile)
    body = strrep(body, "opts.MRSI.LCM.ModelProcedureFileMetabolites = which('/model-procedures/mrsi/3Step_Spline_invivo_Reg_Optim_MRSI.json');", ...
                  sprintf("opts.MRSI.LCM.ModelProcedureFileMetabolites = '%s';", procFile));
    assert(contains(body, procFile), 'procedure line not found in the example job');
end
body = [body newline extraOpts newline];   % job lines appended after the example's options
tail = sprintf(['dataScenario = ''invivo'';\nfiles = {''%s''};\nfiles_ref = {};\nfiles_w = {};\n', ...
                'files_nii = {};\nfile_stat = '''';\noutputFolder = ''%s'';\n'], nii, outDir);
fid = fopen(jobFile, 'w'); fprintf(fid, '%s', body); fprintf(fid, '%s', tail); fclose(fid);
end
