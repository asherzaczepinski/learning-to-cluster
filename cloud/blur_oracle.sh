#!/bin/bash
# Small box (Dec 20): Asher's blur -> heat map -> hills idea, perfect-blur ceiling on DEV data (mean shift, CPU only).
cd /root/ltc/proto
OMP_NUM_THREADS=1 PROCS=20 python blur_oracle.py > blur_oracle_log.txt 2>&1
touch /root/DONE2
