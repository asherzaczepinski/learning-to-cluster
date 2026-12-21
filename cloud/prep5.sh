#!/bin/bash
# Test 5 data preparation (Dec 20): Kumar via R, everything else in prep5.py (CLIP / mpnet on the GPU).
cd /root/ltc/final5
ulimit -n 65536
LOG=/root/ltc/final5/prep_log.txt
: > $LOG
conda create -y -q -n rbio -c conda-forge -c bioconda r-base bioconductor-duoclustering2018 bioconductor-summarizedexperiment bioconductor-singlecellexperiment r-matrix >> $LOG 2>&1 || echo "conda R env FAILED" >> $LOG
conda run -n rbio Rscript prep5_r.R >> $LOG 2>&1 || echo "R part exited with an error" >> $LOG
apt-get install -y -q ncompress >> $LOG 2>&1
pip install -q open_clip_torch sentence-transformers datasets pandas scipy scikit-learn >> $LOG 2>&1
python prep5.py coil100 gtsrb caltech101 food101 flowers102 kumar2014 synthetic >> $LOG 2>&1
echo "== done" >> $LOG
touch /root/DONE2
