% GE Orchestra (MATLAB SDK 3.0.3) spatial recon of a GE MRSI P-file, per channel, for the
% recon benchmark (RH, 2026-12-08). Runs on cnivoxel, where the SDK is installed.
%
% Per channel, Orchestra's own Spectro.Mcsi steps in GE's order: sort the views (x fastest),
% chop along x when params.chopX, BaselineCorrection, Orient, Zerofill (FID length x2,
% spatial matrix to a power of 2), SpatialTransform (no spatial apodization). Stops before
% SpectralTransform: that step apodizes with Orchestra's spectral filter and the product
% output is cropped to 256 points, which LCModel cannot take (docs/recon-plan.md §2.4a).
% The coil combination is ours (orchestra_combine.py): GE's Accumulate needs a calibration
% scan, which the testcsi protocol does not acquire.
%
% Env: ORCH_FILE (P-file), ORCH_OUT (output stem). Writes
%   <stem>_coils.bin  complex single, interleaved little-endian, MATLAB order
%                     (re/im, points, x, y, channel); only the acquired FID length is kept,
%                     after checking the zero-filled tail is exactly zero
%   <stem>.json       Mcsi parameters, channel count, Orchestra's spectral filter (as used
%                     by SpectralTransform, on the zero-filled length)
addpath('/usr/local/orchestra-sdk/3.0.3/matlab');
f = getenv('ORCH_FILE'); o = getenv('ORCH_OUT');
h = GERecon('Pfile.Load', f);
p = GERecon('Spectro.Mcsi.Parameters');
assert(p.acquiredZRes == 1, 'single-slice MRSI only');
n = p.acquiredFidLength; nx = p.acquiredXRes; ny = p.acquiredYRes;
fid = fopen([o '_coils.bin'], 'w', 'ieee-le');
for ch = 1:h.channels
  k = GERecon('Pfile.KSpace', 1, 1, ch);               % [points, views], view = x + y*nx
  s = reshape(k, n, nx, ny, 1);
  if p.chopX, s(:, 2:2:end, :, :) = -s(:, 2:2:end, :, :); end
  d = GERecon('Spectro.Mcsi.BaselineCorrection', s);
  d = GERecon('Spectro.Mcsi.Orient', d);
  d = GERecon('Spectro.Mcsi.Zerofill', d);
  d = GERecon('Spectro.Mcsi.SpatialTransform', d);
  assert(size(d, 1) >= n && all(d(n+1:end, :) == 0, 'all'), 'zero-filled FID tail is not zero');
  assert(all(isfinite(d(:))), 'non-finite Orchestra output');
  d = single(d(1:n, :, :));
  if ch == 1, sz = size(d); end
  assert(isequal(size(d), sz), 'channel volumes differ in size');
  v = zeros(2, numel(d), 'single'); v(1, :) = real(d(:)); v(2, :) = imag(d(:));
  fwrite(fid, v, 'single');
end
fclose(fid);
meta = struct('params', p, 'channels', h.channels, 'shape', sz, ...
              'spectral_filter', double(GERecon('Spectro.Mcsi.SpectralFilter')), ...
              'sdk', '3.0.3', 'matlab', version);
fh = fopen([o '.json'], 'w'); fwrite(fh, jsonencode(meta)); fclose(fh);
fprintf('ORCHESTRA_RECON_OK %s %d\n', mat2str(sz), h.channels);
