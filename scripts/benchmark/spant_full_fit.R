# ABfit (spant) on the full-spant-pipeline spectra (RH, 2026-12-07).
#
# Each input is a NIfTI-MRS file from spant_full_pipeline.py: one draw's spectra along
# DIM_DYN (the in-region voxels of spant's own 16x16 recon, or the four regional sums).
# Basis as abfit_six_ways.R's "ourbasis" arm: our LCModel basis (slaser_30ms_37c_no_mm_pol_
# Oct_22, names from METABO, resampled to the data) + spant's simulated MM/lipid set; ABfit
# defaults. Writes <input stem>_abfit.csv: spant's res_tab (one row per dynamic, amplitudes
# and their .sd columns, SNR, FWHM ...) as is.
#
#   Rscript scripts/benchmark/spant_full_fit.R <cores> <in.nii.gz> [...]

.libPaths(c("~/Library/R/library", .libPaths()))
suppressMessages(library(spant))
args <- commandArgs(trailingOnly = TRUE)
CORES <- as.integer(args[1]); FILES <- args[-1]
BF <- path.expand("~/Desktop/local_lcmodel/basis-sets/slaser_30ms_37c_no_mm_pol_Oct_22.basis")

lcm_basis <- function(f, m) {
  b <- read_basis(f, sort_basis = FALSE)
  lines <- readLines(f)
  b$names <- gsub("METABO = '|'", "", regmatches(lines, regexpr("METABO = '[^']+'", lines)))
  resample_basis(b, m)
}

res <- parallel::mclapply(FILES, function(f) {
  out <- sub("\\.nii(\\.gz)?$", "_abfit.csv", f)
  if (file.exists(out)) return(out)
  m <- read_mrs(f)
  basis <- append_basis(lcm_basis(BF, m), sim_basis_mm_lip_lcm(get_acq_paras(m)))
  fit <- fit_mrs(m, basis = basis, method = "ABFIT", progress = "none", time = FALSE)
  tmp <- paste0(out, ".tmp")
  write.csv(fit$res_tab, tmp, row.names = FALSE)
  file.rename(tmp, out)
  out
}, mc.cores = CORES)
bad <- sapply(res, function(x) inherits(x, "try-error"))
if (any(bad)) stop(paste("failed:", paste(FILES[bad], collapse = ", "), res[bad][[1]]))
cat(length(res), "files fitted\n")
