# =============================================================================
# run_dfm.R — Run the DFM on the November 2026 data (107 series, data through 2026M10)
#
# From this folder:   Rscript run_dfm.R
# (RStudio: open this file, then Source)
#
# Options (edit below):
#   REESTIMATE = "annual" : re-estimate once a year (each Q1, data through the
#                           previous December); Kalman update in between.
#                           Expected runtime: ~6-8 EM estimations.
#                "every"  : re-estimate at every quarter (thesis design; slow)
#                "once"   : estimate once (fastest; for quick checks)
# =============================================================================

REESTIMATE <- "annual"
TEST_END   <- "2026-09-01"   # last quarter nowcast (2026Q3, GDP not yet published)

# Project folder (must contain Models/DMF.R). If detection fails, write the
# path here, e.g. BASE_DIR_MANUAL <- "C:/Users/me/ESA-gdp-nowcasting"
BASE_DIR_MANUAL <- ""

candidates <- c(BASE_DIR_MANUAL, getwd())
args     <- commandArgs(trailingOnly = FALSE)
file_arg <- sub("^--file=", "", args[grep("^--file=", args)])
if (length(file_arg)) candidates <- c(candidates, dirname(normalizePath(file_arg)))
src <- tryCatch(dirname(normalizePath(sys.frame(1)$ofile)), error = function(e) "")
candidates <- c(candidates, src)
if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable())
  candidates <- c(candidates, tryCatch(dirname(rstudioapi::getSourceEditorContext()$path),
                                       error = function(e) ""))
candidates <- candidates[nzchar(candidates)]
ok <- candidates[file.exists(file.path(candidates, "Models", "DMF.R"))]
if (!length(ok)) stop("Project folder not found. Set BASE_DIR_MANUAL at the top of run_dfm.R ",
                      "to the folder that contains Models/DMF.R")
base_dir <- normalizePath(ok[1], winslash = "/")

# Packages (installed only if missing)
need <- c("tidyverse", "remotes")
for (p in need) if (!requireNamespace(p, quietly = TRUE)) install.packages(p)
if (!requireNamespace("nowcastDFM", quietly = TRUE))
  remotes::install_github("dhopp1/nowcastDFM", upgrade = "never")

Sys.setenv(ESA_BASE_DIR       = base_dir,
           ESA_TEST_END       = TEST_END,
           ESA_DFM_REESTIMATE = REESTIMATE)

cat("Base dir   :", base_dir, "\nRe-estimate:", REESTIMATE, "\nStart      :", format(Sys.time()), "\n")
source(file.path(base_dir, "Models", "DMF.R"), echo = FALSE)
cat("Finished   :", format(Sys.time()), "\nResults in : Models/results/dfm/\n")
