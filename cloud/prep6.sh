#!/bin/bash
# Test 6 data preparation (Dec 20): Stoeckius via R, everything else in prep6.py (CLIP / mpnet / CLAP on the GPU).
cd /root/ltc/final6
ulimit -n 65536
LOG=/root/ltc/final6/prep_log.txt
: > $LOG
conda create -y -q -n rbio -c conda-forge -c bioconda r-base bioconductor-scrnaseq bioconductor-summarizedexperiment bioconductor-singlecellexperiment r-matrix >> $LOG 2>&1 || echo "conda R env FAILED" >> $LOG
conda run -n rbio Rscript prep6_r.R >> $LOG 2>&1 || echo "R part exited with an error" >> $LOG
pip install -q open_clip_torch sentence-transformers datasets pandas scipy scikit-learn openpyxl xlrd librosa soundfile transformers >> $LOG 2>&1
python prep6.py >> $LOG 2>&1
echo "== done" >> $LOG
touch /root/DONE2
