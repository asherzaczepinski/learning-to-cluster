# Test 4 data, R part (Bioconductor): export the cytometry and single-cell datasets of DATASETS.md as plain files.
# Cytometry -> raw/<name>.csv.gz (arcsinh-transformed markers + label column). scRNA-seq -> raw/<name>_counts.mtx
# (genes x cells, Matrix Market) + raw/<name>_labels.csv. Any dataset that fails is reported in raw/r_failed.txt.
suppressMessages({ library(SummarizedExperiment); library(Matrix) })
dir.create("raw", showWarnings = FALSE)
failed <- c()
note <- function(...) cat(format(Sys.time(), "%H:%M:%S"), ..., "\n")

cyto <- function(name, getter, donor = NULL) {
  tryCatch({
    se <- getter()
    rd <- as.data.frame(rowData(se))
    keep <- rep(TRUE, nrow(rd))
    if (!is.null(donor)) keep <- rd$patient_id == donor
    mk <- colData(se)$marker_class != "none"
    x <- asinh(assay(se, "exprs")[keep, mk, drop = FALSE] / 5)
    lab <- as.character(rd$population_id[keep])
    out <- data.frame(x, label = lab, check.names = FALSE)
    data.table::fwrite(out, file.path("raw", paste0(name, ".csv.gz")))
    note(name, nrow(out), "cells,", sum(mk), "markers,", length(unique(lab)), "labels (incl. unassigned)")
  }, error = function(e) { note("FAILED", name, conditionMessage(e)); failed <<- c(failed, paste(name, conditionMessage(e))) })
}

sc <- function(name, getter, labelcol) {
  tryCatch({
    sce <- getter()
    cnt <- assay(sce, "counts")
    cd <- as.data.frame(colData(sce))
    col <- labelcol(cd)
    lab <- as.character(cd[[col]])
    ok <- !is.na(lab) & lab != ""
    Matrix::writeMM(as(cnt[, ok], "CsparseMatrix"), file.path("raw", paste0(name, "_counts.mtx")))
    write.csv(data.frame(label = lab[ok]), file.path("raw", paste0(name, "_labels.csv")), row.names = FALSE)
    note(name, sum(ok), "cells,", nrow(cnt), "genes, label column", col, ":", paste(names(table(lab[ok])), collapse = ", "))
  }, error = function(e) { note("FAILED", name, conditionMessage(e)); failed <<- c(failed, paste(name, conditionMessage(e))) })
}

# ---- kind 1: cytometry
suppressMessages(library(HDCytoData))
cyto("levine32_H1", Levine_32dim_SE, donor = "H1")
cyto("levine13", Levine_13dim_SE)
cyto("samusik01", Samusik_01_SE)

# ---- kind 2: single-cell RNA-seq
suppressMessages(library(DuoClustering2018))
sc("zhengmix4eq", sce_full_Zhengmix4eq, function(cd) "phenoid")
sc("koh2016", sce_full_Koh, function(cd) "phenoid")
suppressMessages(library(scRNAseq))
sc("kolodziejczyk", KolodziejczykESCData, function(cd) {   # the culture-condition column (serum / 2i / a2i)
  hit <- names(cd)[sapply(cd, function(v) any(grepl("2i", as.character(v))) && length(unique(v)) <= 5)]
  if (length(hit) == 0) stop("no culture-condition column; columns: ", paste(names(cd), collapse = ","))
  hit[1]
})

# CellBench (sc_mixology on GitHub): three-line platforms pooled; five-line 10x
dl <- function(url, f) if (!file.exists(f)) download.file(url, f, mode = "wb", quiet = TRUE)
tryCatch({
  dl("https://github.com/LuyiTian/sc_mixology/raw/master/data/sincell_with_class.RData", "raw/sincell_with_class.RData")
  e <- new.env(); load("raw/sincell_with_class.RData", envir = e)
  objs <- c("sce_sc_10x_qc", "sce_sc_CELseq2_qc", "sce_sc_Dropseq_qc")
  genes <- Reduce(intersect, lapply(objs, function(o) rownames(get(o, e))))
  cnt <- do.call(cbind, lapply(objs, function(o) counts(get(o, e))[genes, ]))
  lab <- unlist(lapply(objs, function(o) as.character(colData(get(o, e))$cell_line_demuxlet)))
  ok <- !is.na(lab)
  Matrix::writeMM(as(cnt[, ok], "CsparseMatrix"), "raw/cellbench3_counts.mtx")
  write.csv(data.frame(label = lab[ok]), "raw/cellbench3_labels.csv", row.names = FALSE)
  note("cellbench3", sum(ok), "cells,", length(genes), "shared genes:", paste(names(table(lab[ok])), collapse = ", "))
}, error = function(err) { note("FAILED cellbench3", conditionMessage(err)); failed <<- c(failed, paste("cellbench3", conditionMessage(err))) })
tryCatch({
  dl("https://github.com/LuyiTian/sc_mixology/raw/master/data/sincell_with_class_5cl.RData", "raw/sincell_with_class_5cl.RData")
  e <- new.env(); load("raw/sincell_with_class_5cl.RData", envir = e)
  s <- get("sce_sc_10x_5cl_qc", e)
  lab <- as.character(colData(s)$cell_line_demuxlet)
  ok <- !is.na(lab)
  Matrix::writeMM(as(counts(s)[, ok], "CsparseMatrix"), "raw/cellbench5_counts.mtx")
  write.csv(data.frame(label = lab[ok]), "raw/cellbench5_labels.csv", row.names = FALSE)
  note("cellbench5", sum(ok), "cells:", paste(names(table(lab[ok])), collapse = ", "))
}, error = function(err) { note("FAILED cellbench5", conditionMessage(err)); failed <<- c(failed, paste("cellbench5", conditionMessage(err))) })

writeLines(failed, "raw/r_failed.txt")
note("R part done;", length(failed), "failed")
