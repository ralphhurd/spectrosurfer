function [MRSCont, T] = osprey_pipeline(jobFile, maskAll)
%OSPREY_PIPELINE  Osprey-MRSI's own MRSI pipeline (mrsi/OspreyMRSI.m), stage by stage and
%   timed, without its interactive windows (RH, 2026-11-02).
%
%   Same order and defaults as OspreyMRSI: job, load, raw quick maps, coreg, outer-mask
%   defaults, seg, process, processed quick maps, fit (mask = the segmentation's brain
%   mask unless the job sets one; maskAll = true fits every voxel, a number fits that slice
%   only), quantify, overview
%   (representative spectra, global concentrations, atlas analysis) and the HTML
%   report. The last three are its regional/reporting stages; a failure there is
%   recorded in T.errors and does not lose the fit.

if nargin < 2, maskAll = false; end
T = struct(); T.errors = {};
t = tic; MRSCont = OspreyJob(jobFile, 0, '11');            T.job = toc(t);
t = tic; MRSCont = OspreyLoad(MRSCont);                    T.load = toc(t);
t = tic;
MRSCont = quickmaps(MRSCont, 1);
MRSCont = OspreyCoreg(MRSCont);                            T.coreg = toc(t);
o = MRSCont.opts.MRSI.outerMask;
if isempty(o.x), MRSCont.opts.MRSI.outerMask.x = [1, MRSCont.raw{1}.nXvoxels]; end
if isempty(o.y), MRSCont.opts.MRSI.outerMask.y = [1, MRSCont.raw{1}.nYvoxels]; end
if isempty(o.z), MRSCont.opts.MRSI.outerMask.z = [1, MRSCont.raw{1}.nZvoxels]; end
t = tic;
if ~MRSCont.flags.isPhantom, MRSCont = OspreySeg(MRSCont); end
T.seg = toc(t);
t = tic; MRSCont = OspreyProcess(MRSCont);
MRSCont = quickmaps(MRSCont, 2);                           T.process = toc(t);
if maskAll
    A = MRSCont.processed.A{1};
    MRSCont.MRSImask = ones(A.nXvoxels, A.nYvoxels, A.nZvoxels);
    if ~islogical(maskAll)                % a slice number: that slice only
        MRSCont.MRSImask(:) = 0;
        MRSCont.MRSImask(:, :, maskAll) = 1;
    end
elseif isempty(MRSCont.opts.MRSI.MRSImask)
    MRSCont.MRSImask = flip(flip(squeeze(MRSCont.seg.tissue.brain(1,:,:,:)),1),3);
else
    MRSCont.MRSImask = MRSCont.opts.MRSI.MRSImask;
end
t = tic;
MRSCont = MRSI_gLCM_wrapper(MRSCont, MRSCont.opts.MRSI.LCM.ModelProcedureFileMetabolites, ...
    MRSCont.opts.MRSI.LCM.ModelProcedureFileWater, MRSCont.opts.MRSI.LCM.BasisSetFile, ...
    MRSCont.opts.MRSI.LCM.MetabSpecName, MRSCont.opts.MRSI.LCM.parallelComputing, MRSCont.opts.MRSI.LCM.zerofill);
T.fit = toc(t);
T.voxels_fitted = nnz(~cellfun('isempty', MRSCont.fit.metab(:, :, 1)));
MRSCont.opts.MRSI.Quantify.QC.SNRThreshold = 3;
MRSCont.opts.MRSI.Quantify.QC.FWHMThreshold = 14;
MRSCont.opts.MRSI.Quantify.QC.CRLBThreshold = 25;
MRSCont.opts.MRSI.Quantify.QC.PercentileThreshold = 97;
[MRSCont, dt, T] = stage(@() OspreyQuantifyMRSI(MRSCont, 'metab'), MRSCont, T, 'quantify'); T.quantify = dt;
[MRSCont, dt, T] = stage(@() OspreyMRSIOverview(MRSCont), MRSCont, T, 'overview'); T.overview = dt;
[MRSCont, dt, T] = stage(@() OspreyMRSIHTMLReport(MRSCont, 1), MRSCont, T, 'report'); T.report = dt;
p = gcp('nocreate');
T.pool_workers = 0;
if ~isempty(p), T.pool_workers = p.NumWorkers; end
end

function MRSCont = quickmaps(MRSCont, k)
f = fieldnames(MRSCont.opts.MRSI.quickMapsList{k});
for ff = 1:numel(f)
    MRSCont.opts.MRSI.quickMaps.(f{ff}) = MRSCont.opts.MRSI.quickMapsList{k}.(f{ff});
end
MRSCont = create_quickMaps(MRSCont);
end

function [MRSCont, dt, T] = stage(fn, MRSCont, T, name)
t = tic;
try
    MRSCont = fn();
catch e
    T.errors{end+1} = sprintf('%s: %s', name, e.message);
    fprintf(2, 'osprey_pipeline: %s failed: %s\n', name, e.message);
end
dt = toc(t);
end
