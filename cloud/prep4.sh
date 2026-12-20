#!/bin/bash
# Test 4 data preparation (Dec 20): R env for the Bioconductor datasets, then prep_r.R, then prep.py (CLIP + text
# embeddings on the GPU). Produces final4/data/*.npz, manifest.json, failed.txt and final4/FROZEN_SHA256.txt.
cd /root/ltc/final4
LOG=/root/ltc/final4/prep_log.txt
: > $LOG
echo "== $(date -u +%H:%M) conda R env" >> $LOG
conda create -y -q -n rbio -c conda-forge -c bioconda r-base bioconductor-hdcytodata bioconductor-duoclustering2018 \
  bioconductor-scrnaseq r-data.table r-matrix >> $LOG 2>&1 || echo "conda R env FAILED" >> $LOG
echo "== $(date -u +%H:%M) R export" >> $LOG
conda run -n rbio Rscript prep_r.R >> $LOG 2>&1 || echo "R part exited with an error" >> $LOG
echo "== $(date -u +%H:%M) python packages" >> $LOG
pip install -q open_clip_torch sentence-transformers datasets pandas scipy scikit-learn >> $LOG 2>&1
echo "== $(date -u +%H:%M) python build" >> $LOG
python prep.py >> $LOG 2>&1
echo "== $(date -u +%H:%M) done" >> $LOG
touch /root/DONE2
