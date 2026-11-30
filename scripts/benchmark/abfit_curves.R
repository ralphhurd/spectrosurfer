# ABfit curves for the separation figures (RH, 2026-11-30): from abfit_six_ways.R's .rds,
# per condition the noiseless fit and the first N draws as
#   <set>/abfit/<arm>/<condition>_curves.csv: draw, ppm, data, fit, nonmet, met
# fit = spant's Fit (basis signals) + Baseline (its adaptive spline); nonmet = Baseline + the
# MM/lipid signals; met = the metabolite signals (spant's '-CrCH2' correction counts with
# them). Frequency domain, real part, ABfit's phased frame -- the background figure maps the
# truth into each fitter's frame (background_residual_figure.align).
#
#   Rscript scripts/benchmark/abfit_curves.R <set dir> <arm> [N draws, default 30]

.libPaths(c("~/Library/R/library", .libPaths()))
suppressMessages(library(spant))
args <- commandArgs(trailingOnly = TRUE)
SET <- path.expand(args[1]); ARM <- args[2]
N <- if (length(args) > 2) as.integer(args[3]) else 30
d <- file.path(SET, "abfit", ARM)
for (f in list.files(d, pattern = "\\.rds$", full.names = TRUE)) {
  r <- readRDS(f)
  one <- function(x, k) {
    sig <- setdiff(colnames(x), c("PPMScale", "Data", "Fit", "Baseline"))
    nm <- grepl("^(MM|Lip)", sig)
    data.frame(draw = k, ppm = x$PPMScale, data = x$Data, fit = x$Fit + x$Baseline,
               nonmet = x$Baseline + rowSums(as.matrix(x[, sig[nm], drop = FALSE])),
               met = rowSums(as.matrix(x[, sig[!nm], drop = FALSE])),
               check = x$Fit - rowSums(as.matrix(x[, sig, drop = FALSE])))
  }
  rows <- list(one(r$noiseless$fits[[1]], 0))
  for (k in seq_len(min(N, length(r$draws$fits)))) rows[[k + 1]] <- one(r$draws$fits[[k]], k)
  out <- do.call(rbind, rows)
  cat(basename(f), ": max |Fit - sum of signals| / max |Fit| =",
      signif(max(abs(out$check)) / max(abs(out$fit)), 3), "\n")
  out$check <- NULL
  write.csv(out, sub("\\.rds$", "_curves.csv", f), row.names = FALSE)
}
