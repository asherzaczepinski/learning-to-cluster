#!/bin/bash
# Combined method on DEV data (Dec 20): blur + method picker with the extra-trained big model (views control, 4 h
# checkpoint) on 800 sampled points as the main model. Candidate to freeze for test 4.
cd /root/ltc/proto
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CKPT=ckpt_vbig_control_q2.pt NPTS=800 TAG=_big4h800
python blur_picker.py gen 3000 > blur_picker_big4h800_gen_log.txt 2>&1
OMP_NUM_THREADS=4 python blur_picker.py train > blur_picker_big4h800_train_log.txt 2>&1
python blur_picker.py eval > blur_picker_big4h800_eval_log.txt 2>&1
touch /root/DONE2
