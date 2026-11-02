function osprey_speed(nii, t1, outDir, ospreyRoot, nWorkers, basisFile, procFile)
%OSPREY_SPEED  Time Osprey-MRSI's stages on one in vivo MRSI grid (RH, 2026-11-02).
%
%   Speed benchmark against SpectroSurfer (scripts/benchmark/speed_benchmark.py).
%   Input is our NIfTI-MRS box export (Osprey cannot reconstruct a GE MRSI P-file:
%   its k-space path reads Philips DATA/LIST only), plus the T1 as NIfTI for its SPM
%   coregistration and segmentation. The job is the GE TE 30 MRSI example's
%   (osprey_mrsi_grids.m), with the T1 added.
%
%   Stages timed (osprey_pipeline.m, Osprey's own OspreyMRSI order): job, load, coreg,
%   seg, process (Osprey's "recon" for a reconstructed grid), fit (MRSI_gLCM_wrapper,
%   including its pool start; the segmentation's brain mask, as Osprey's default),
%   quantify, overview (atlas analysis) and report. Writes <outDir>/osprey_timings.json.
%
%   Pool size: MRSI_gLCM_wrapper deletes any pool and calls parpool() on the default
%   profile (all 18 cores here). For an equal-core comparison the 'Processes'
%   profile's NumWorkers is set to nWorkers for the run and restored on exit.
%
%   matlab -batch "osprey_speed(nii, t1, outDir, ospreyRoot, 10)" < /dev/null

addpath(genpath(ospreyRoot));
if nargin < 6 || isempty(basisFile)
    basisFile = fullfile(ospreyRoot, 'fit', 'basissets', 'mrsi', 'BASIS_GE_UnEdited_sLASER_GABA30_noMM.mat');
end
if nargin < 7, procFile = ''; end
if ~exist(outDir, 'dir'), mkdir(outDir); end

c = parcluster('Processes');
oldN = c.NumWorkers;
c.NumWorkers = nWorkers; saveProfile(c);
restore = onCleanup(@() restore_profile(oldN));
maxNumCompThreads(nWorkers);
delete(gcp('nocreate'));

[~, stem] = fileparts(erase(nii, '.gz'));
jobDir = fullfile(outDir, stem);
if ~exist(jobDir, 'dir'), mkdir(jobDir); end
jobFile = fullfile(jobDir, ['job_' stem '.m']);
write_job(jobFile, nii, t1, jobDir, basisFile, procFile);

[MRSCont, T] = osprey_pipeline(jobFile);
A = MRSCont.processed.A{1};
T.grid = [A.nXvoxels, A.nYvoxels];
fid = fopen(fullfile(outDir, 'osprey_timings.json'), 'w');
fprintf(fid, '%s', jsonencode(T, 'PrettyPrint', true)); fclose(fid);
disp(T);
end

function restore_profile(n)
delete(gcp('nocreate'));
c = parcluster('Processes'); c.NumWorkers = n; saveProfile(c);
end

function write_job(jobFile, nii, t1, outDir, basisFile, procFile)
ex = fileread(which(fullfile('exampledata', 'mrsi', 'GE', 'TE_30', 'jobMRSI_TE_30_P_NII.m')));
cut = strfind(ex, '%%% 3. SPECIFY MRS DATA AND STRUCTURAL IMAGING FILES');
body = ex(1:cut - 1);
body = strrep(body, "opts.MRSI.LCM.BasisSetFile = {which('/fit/basissets/mrsi/BASIS_GE_UnEdited_sLASER_GABA30_noMM.mat')};", ...
              sprintf("opts.MRSI.LCM.BasisSetFile = {'%s'};", basisFile));
if ~isempty(procFile)
    body = strrep(body, "opts.MRSI.LCM.ModelProcedureFileMetabolites = which('/model-procedures/mrsi/3Step_Spline_invivo_Reg_Optim_MRSI.json');", ...
                  sprintf("opts.MRSI.LCM.ModelProcedureFileMetabolites = '%s';", procFile));
    assert(contains(body, procFile), 'procedure line not found in the example job');
end
tail = sprintf(['dataScenario = ''invivo'';\nfiles = {''%s''};\nfiles_ref = {};\nfiles_w = {};\n', ...
                'files_nii = {''%s''};\nfile_stat = '''';\noutputFolder = ''%s'';\n'], nii, t1, outDir);
fid = fopen(jobFile, 'w'); fprintf(fid, '%s', body); fprintf(fid, '%s', tail); fclose(fid);
end
