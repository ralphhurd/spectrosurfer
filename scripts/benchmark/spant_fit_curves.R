# ABfit fitted curves for the recon-story example fits (recon_fit_examples.py, RH 2026-12-07).
#
# The same fit as spant_full_fit.R (our LCModel basis + spant's simulated MM/lipids, ABfit
# defaults), but writes the fitted curves rather than res_tab: one row per point per
# dynamic -- dynamic, ppm, data, fit, baseline (real parts, as spant plots them) -- and the
# res_tab alongside, so the amplitudes can be checked against the benchmark's own fit.
#
#   Rscript scripts/benchmark/spant_fit_curves.R <in.nii.gz> <dyn,dyn,...> <out_stem>

.libPaths(c("~/Library/R/library", .libPaths()))
suppressMessages(library(spant))
args <- commandArgs(trailingOnly = TRUE)
f <- args[1]; dyns <- as.integer(strsplit(args[2], ",")[[1]]); stem <- args[3]
BF <- path.expand("~/Desktop/local_lcmodel/basis-sets/slaser_30ms_37c_no_mm_pol_Oct_22.basis")

b <- read_basis(BF, sort_basis = FALSE)
lines <- readLines(BF)
b$names <- gsub("METABO = '|'", "", regmatches(lines, regexpr("METABO = '[^']+'", lines)))
m <- get_dyns(read_mrs(f), dyns)
basis <- append_basis(resample_basis(b, m), sim_basis_mm_lip_lcm(get_acq_paras(m)))
fit <- fit_mrs(m, basis = basis, method = "ABFIT", progress = "none", time = FALSE)

curves <- do.call(rbind, lapply(seq_along(dyns), function(i) {
  x <- fit$fits[[i]]
  data.frame(dynamic = dyns[i], ppm = x$PPMScale, data = x$Data, fit = x$Fit,
             baseline = x$Baseline)
}))
write.csv(curves, paste0(stem, "_curves.csv"), row.names = FALSE)
tab <- fit$res_tab; tab$Dynamic <- dyns
write.csv(tab, paste0(stem, "_restab.csv"), row.names = FALSE)
cat(length(dyns), "dynamics fitted\n")
