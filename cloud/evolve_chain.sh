#!/bin/bash
# Box 1 (Dec 20): after the views run (DONE4), wait for the views control and graphs checkpoints (copied in from
# boxes 2 and 5; up to 3 h, then go without them), cache every model's answers on the dev data, run the evolution.
cd /root/ltc/proto
while [ ! -f /root/DONE4 ]; do sleep 30; done
for i in $(seq 1 360); do [ -f ckpt_vbig_control.pt ] && [ -f ckpt_graphs.pt ] && [ -f /root/ckpts_ready ] && break; sleep 30; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python evolve.py cache > evolve_cache_log.txt 2>&1
python evolve.py run > evolve_log.txt 2>&1
touch /root/DONE5
