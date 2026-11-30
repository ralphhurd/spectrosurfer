# ABfit (spant) on the six-ways background sets (RH, 2026-11-30).
#
# spant (Wilson, CRAN; ABfit = adaptive-baseline fitting, Wilson 2021 MRM) fits the same
# NIfTI-MRS draws the other fitters saw: <set>/nifti_mrs/<bg>_<fwhm>_{noiseless,draws}.nii.gz.
# Arms:
#   ourbasis: our LCModel basis (slaser_30ms_37c_no_mm_pol_Oct_22) + spant's LCModel-style
#             simulated MM/lipid set (sim_basis_mm_lip_lcm), the equivalent of our control's
#             NSIMUL; ABfit default options (4.0-0.2 ppm, its adaptive baseline).
#   default:  spant's own default when no basis is given (simulated PRESS brain basis at the
#             data's TE, with MM/lipids), ABfit defaults.
# Our basis's names are in METABO (its ID fields are blank, which spant's read_basis uses),
# and it is sampled at 10 kHz: names are taken from METABO and the basis is resampled to the
# data (resample_basis).
#
# Writes <set>/abfit/abfit_<arm>_fits.csv (condition, draw [0 = noiseless, 1..100],
# metabolite in score_six_ways.py's Osprey vocabulary, amplitude, relCRLB) and one
# <set>/abfit/<arm>/<condition>.rds per condition (the fit objects, curves included).
#
#   Rscript scripts/benchmark/abfit_six_ways.R <set dir> <ourbasis|default> [cores]

.libPaths(c("~/Library/R/library", .libPaths()))
suppressMessages(library(spant))
args <- commandArgs(trailingOnly = TRUE)
SET <- path.expand(args[1]); ARM <- args[2]
CORES <- if (length(args) > 2) as.integer(args[3]) else 6
BF <- path.expand("~/Desktop/local_lcmodel/basis-sets/slaser_30ms_37c_no_mm_pol_Oct_22.basis")
RENAME <- c(Cre = "Cr", Pch = "PCh", MYO = "mI", Ins = "mI", ASP = "Asp", ASC = "Asc")

our_basis <- function(m) {
  b <- read_basis(BF, sort_basis = FALSE)
  lines <- readLines(BF)
  b$names <- gsub("METABO = '|'", "", regmatches(lines, regexpr("METABO = '[^']+'", lines)))
  append_basis(resample_basis(b, m), sim_basis_mm_lip_lcm(get_acq_paras(m)))
}

fit_one <- function(m) {
  if (ARM == "ourbasis") fit_mrs(m, basis = our_basis(m), method = "ABFIT", progress = "none", time = FALSE)
  else suppressWarnings(fit_mrs(m, method = "ABFIT", progress = "none", time = FALSE))
}

rows_of <- function(f, cond, draw0) {
  r <- f$res_tab
  sig <- setdiff(colnames(r)[!grepl("\\.sd$", colnames(r))],
                 c("X", "Y", "Z", "Dynamic", "Coil", "Echo", "phase", "phi1", "shift", "damping", "bl_ed_pppm",
                   "SNR", "SRR", "FQN", "FWHM", "lw", "asym", "fit_pts", "ppm_range", "res.sd", "full_res.sd",
                   "tNAA", "tCr", "tCho", "Glx", "tLM09", "tLM13", "tLM20", "tMM", "tLip"))
  sig <- sig[sapply(sig, function(s) paste0(s, ".sd") %in% colnames(r))]
  out <- list()
  for (i in seq_len(nrow(r))) {
    for (s in sig) {
      a <- r[i, s]; sd <- r[i, paste0(s, ".sd")]
      nm <- if (s %in% names(RENAME)) RENAME[[s]] else s
      out[[length(out) + 1]] <- data.frame(condition = cond, draw = draw0 + i - 1, metabolite = nm,
                                           amplitude = a, relCRLB = ifelse(a > 0, sd / a, NA))
    }
  }
  do.call(rbind, out)
}

man <- jsonlite::fromJSON(file.path(SET, "benchmark_manifest.json"))
conds <- man$conditions$condition
dir.create(file.path(SET, "abfit", ARM), recursive = TRUE, showWarnings = FALSE)
res <- parallel::mclapply(conds, function(cond) {
  stem <- sub("_fwhm", "_fwhm", cond)
  nl <- read_mrs(file.path(SET, "nifti_mrs", paste0(stem, "_noiseless.nii.gz")))
  dr <- read_mrs(file.path(SET, "nifti_mrs", paste0(stem, "_draws.nii.gz")))
  f0 <- fit_one(nl); f1 <- fit_one(dr)
  saveRDS(list(noiseless = f0, draws = f1), file.path(SET, "abfit", ARM, paste0(cond, ".rds")))
  rbind(rows_of(f0, cond, 0), rows_of(f1, cond, 1))
}, mc.cores = CORES)
bad <- sapply(res, function(x) inherits(x, "try-error"))
if (any(bad)) stop(paste("failed:", paste(conds[bad], collapse = ", "), res[bad][[1]]))
tab <- do.call(rbind, res)
out <- file.path(SET, "abfit", paste0("abfit_", ARM, "_fits.csv"))
write.csv(tab, out, row.names = FALSE)
cat(ARM, ":", length(unique(paste(tab$condition, tab$draw))), "fits ->", out, "\n")
