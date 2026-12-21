# Test 5 data, R part: Kumar 2014 (DuoClustering2018), exported like final4/prep_r.R.
suppressMessages({ library(SummarizedExperiment); library(Matrix); library(DuoClustering2018) })
dir.create("raw", showWarnings = FALSE)
failed <- c()
tryCatch({
  sce <- sce_full_Kumar()
  lab <- as.character(colData(sce)$phenoid); ok <- !is.na(lab)
  Matrix::writeMM(as(assay(sce, "counts")[, ok], "CsparseMatrix"), "raw/kumar2014_counts.mtx")
  write.csv(data.frame(label = lab[ok]), "raw/kumar2014_labels.csv", row.names = FALSE)
  cat("kumar2014", sum(ok), "cells:", paste(names(table(lab[ok])), collapse = ", "), "\n")
}, error = function(e) { cat("FAILED kumar2014", conditionMessage(e), "\n"); failed <<- c(failed, paste("kumar2014", conditionMessage(e))) })
writeLines(failed, "raw/r_failed.txt")
