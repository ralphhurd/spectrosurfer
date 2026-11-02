function BASIS = osprey_basis_from_lcmodel(lcmBasisFile, outMat, ospreyRoot)
%OSPREY_BASIS_FROM_LCMODEL  Our LCModel .basis as an Osprey/FID-A BASIS struct (2026-11-02).
%   Non-interactive version of Osprey's io_LCMBasis (which prompts for every name):
%   io_readlcmraw_basis, the same BASIS fields and DC correction, LCModel names mapped
%   to Osprey's (so the model procedure's include list finds them), and the ppm axis
%   relabelled from LCModel's 4.65 reference to Osprey's 4.68, the axis Osprey gives the
%   data (both FIDs share 0 Hz = water). CrCH2, which LCModel builds internally and our
%   .basis does not hold, is taken from Osprey's GE sLASER TE 30 basis.
%
%   osprey_basis_from_lcmodel(lcmBasisFile, outMat, ospreyRoot)

addpath(genpath(ospreyRoot));
R = io_readlcmraw_basis(lcmBasisFile);
map = struct('ASC', 'Asc', 'ASP', 'Asp', 'Cre', 'Cr', 'MYO', 'mI', 'Pch', 'PCh', 'SCY', 'sI');
names = fieldnames(R);
first = R.(names{1});
shift = 4.68 - first.centerFreq;                % 4.65 -> 4.68 reference
BASIS = struct();
BASIS.spectralwidth = first.spectralwidth;
BASIS.dwelltime = 1 / first.spectralwidth;
BASIS.n = first.n;
BASIS.linewidth = first.linewidth;
BASIS.Bo = first.Bo;
BASIS.seq = {'unedited'};
BASIS.te = 30;                                  % the .basis header's te is not the TE (reads 168)
BASIS.centerFreq = 4.68;
BASIS.t = first.t;
BASIS.flags = first.flags;
BASIS.nMM = 0;
for k = 1:numel(names)
    m = R.(names{k});
    m.ppm = m.ppm + shift;
    m.centerFreq = 4.68;
    m = op_dccorr(m, 'p');
    BASIS.fids(:, k) = m.fids;
    BASIS.specs(:, k) = m.specs;
    if isfield(map, names{k}), BASIS.name{k} = map.(names{k}); else, BASIS.name{k} = names{k}; end
end
BASIS.ppm = m.ppm;
% CrCH2 from Osprey's own basis, resampled onto ours
G = load(fullfile(ospreyRoot, 'fit', 'basissets', 'mrsi', 'BASIS_GE_UnEdited_sLASER_GABA30_noMM.mat'));
G = G.BASIS;
iG = find(strcmp(G.name, 'CrCH2'));
ref = struct('spectralwidth', BASIS.spectralwidth, 'dwelltime', BASIS.dwelltime, 'n', BASIS.n, ...
             'sz', [BASIS.n 1], 'ppm', BASIS.ppm, 't', BASIS.t, 'centerFreq', 4.68, 'Bo', BASIS.Bo, 'txfrq', BASIS.Bo * 42.577e6);
Gr = fit_resampleBasis(ref, G);
BASIS.fids(:, end + 1) = Gr.fids(:, iG);
BASIS.specs(:, end + 1) = Gr.specs(:, iG);
BASIS.name{end + 1} = 'CrCH2';
% H2O, which Osprey's MM/lipid definitions are scaled against (2 protons), built as
% io_LCMBasis does: a Lorentzian of twice the one-proton area, the one-proton area being
% our Cr CH3 singlet's (+-0.2 ppm about 3.027) over 3.
hzppm = BASIS.Bo * 42.577;
iCr = find(strcmp(BASIS.name, 'Cr'));
win = BASIS.ppm(:) > 3.027 - 0.2 & BASIS.ppm(:) < 3.027 + 0.2;
oneProtonArea = sum(real(BASIS.specs(win, iCr))) / 3;
testL = op_dccorr(op_lorentzianPeak(BASIS.n, BASIS.spectralwidth, BASIS.Bo, 4.68, 0.1 * hzppm, 0, 1), 'p');
H2O = op_dccorr(op_lorentzianPeak(BASIS.n, BASIS.spectralwidth, BASIS.Bo, 4.68, 0.01 * hzppm, 4.68, ...
                                  2 * oneProtonArea / sum(real(testL.specs))), 'p');
BASIS.fids(:, end + 1) = H2O.fids;
BASIS.specs(:, end + 1) = H2O.specs;
BASIS.name{end + 1} = 'H2O';
BASIS.nMets = numel(BASIS.name);
BASIS.sz = [BASIS.n BASIS.nMets];
BASIS.dims = struct('t', 1, 'coils', 0, 'averages', 0, 'subSpecs', 0, 'extras', 0);
BASIS.scale = 1;
[~, k] = max(real(BASIS.specs(:, strcmp(BASIS.name, 'NAA'))));
fprintf('basis: %d functions (%s); NAA max at %.3f ppm on the 4.68 axis\n', BASIS.nMets, ...
        strjoin(BASIS.name, ' '), BASIS.ppm(k));
save(outMat, 'BASIS');
end
