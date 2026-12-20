#!/bin/bash
# Box 8 (Dec 20): Asher's "pick the blur, then pick the method" (proto/blur_picker.py).
cd /root/ltc/proto
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python blur_picker.py gen 3000 > blur_picker_gen_log.txt 2>&1
OMP_NUM_THREADS=4 python blur_picker.py train > blur_picker_train_log.txt 2>&1
python blur_picker.py eval > blur_picker_eval_log.txt 2>&1
touch /root/DONE2
