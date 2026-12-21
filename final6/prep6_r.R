# Test 6 data, R part: Stoeckius 2018 cell-hashing mixture (scRNAseq). Uses the package's cell-line label if it has one;
# otherwise the dataset fails here and is dropped before any model runs (DATASETS.md rule).
suppressMessages({ library(SummarizedExperiment); library(Matrix); library(scRNAseq) })
dir.create("raw", showWarnings = FALSE)
failed <- c()
tryCatch({
  sce <- StoeckiusHashingData(type = "mixed")
  cd <- as.data.frame(colData(sce))
  cat("colData columns:", paste(names(cd), collapse = ", "), "\n")
  hit <- names(cd)[sapply(cd, function(v) any(grepl("HEK|K562|KG1|THP", as.character(v))))]
  if (length(hit) == 0) stop("no cell-line label column in colData")
  lab <- as.character(cd[[hit[1]]]); ok <- !is.na(lab) & grepl("HEK|K562|KG1|THP", lab)
  Matrix::writeMM(as(assay(sce, "counts")[, ok], "CsparseMatrix"), "raw/stoeckius_counts.mtx")
  write.csv(data.frame(label = lab[ok]), "raw/stoeckius_labels.csv", row.names = FALSE)
  cat("stoeckius", sum(ok), "cells, label column", hit[1], ":", paste(names(table(lab[ok])), collapse = ", "), "\n")
}, error = function(e) { cat("FAILED stoeckius", conditionMessage(e), "\n"); failed <<- c(failed, paste("stoeckius", conditionMessage(e))) })
writeLines(failed, "raw/r_failed.txt")
