# spant reconstruction of a GE MRSI P-file, for the recon benchmark (RH, 2026-12-06).
#
# spant (Wilson, CRAN) reads the P-file and returns the spatial grid (read_pfile Fourier
# transforms the 2D k-space and applies the alternate-line sign correction). Each arm then
# uses spant's own functions with their defaults:
#   default : comb_coils(metab)                 -- first-point phasing, sig/noise^2 weights
#   gls     : comb_coils_mrsi_gls(metab)        -- An et al. JMRI 2013 GLS combination
#   zf      : comb_coils, then apodise_xy (Hamming, on the acquired k-space), then zf_xy x2
# No geometry is attached by spant (affine NULL): recon_benchmark.py supplies ours.
#
# Writes <out>.bin (complex128 as interleaved little-endian doubles, R array order
# x fastest, then y, then points) and <out>.json (dims, dwell, frequency, arm, version).
#
#   Rscript scripts/benchmark/spant_recon.R <pfile> <default|gls|zf> <out stem>

.libPaths(c("~/Library/R/library", .libPaths()))
suppressMessages(library(spant))
args <- commandArgs(trailingOnly = TRUE)
pfile <- args[1]; arm <- args[2]; out <- args[3]

x <- read_mrs(pfile, format = "pfile")
metab <- x$metab
comb <- switch(arm,
  default = comb_coils(metab),
  gls     = comb_coils_mrsi_gls(metab),
  zf      = zf_xy(apodise_xy(comb_coils(metab)), 2),
  stop("unknown arm ", arm))
if (is.list(comb) && !inherits(comb, "mrs_data") && !is.null(comb$metab)) comb <- comb$metab
d <- comb$data                      # [1, x, y, z, dyn, coil, pts]
stopifnot(dim(d)[4] == 1, dim(d)[5] == 1, dim(d)[6] == 1)
v <- d[1, , , 1, 1, 1, ]            # [x, y, pts]
n <- dim(v)
con <- file(paste0(out, ".bin"), "wb")
writeBin(as.vector(rbind(Re(as.vector(v)), Im(as.vector(v)))), con, size = 8, endian = "little")
close(con)
writeLines(sprintf('{"nx": %d, "ny": %d, "npts": %d, "dwell_s": %.10g, "ft_hz": %.10g, "arm": "%s", "spant": "%s"}',
                   n[1], n[2], n[3], comb$resolution[7], comb$ft, arm,
                   as.character(packageVersion("spant"))),
           paste0(out, ".json"))
