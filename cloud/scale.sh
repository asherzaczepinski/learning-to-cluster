#!/bin/bash
# Runs ON the rented GPU (Dec 18 night, Asher: "do vast", "do everything"):
#  A) scale-up: a 21.6M-parameter switch model (d 384, 12 layers) trained FROM SCRATCH on the switch mix
#     + 15% overlapping Gaussians, bf16;
#  B) at the same time, 3 ensemble members fine-tuned from s1 (Gaussian share 0.15 / 0.3 / 0, different seeds).
cd /root/ltc/proto
ulimit -n 65536
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# CPU quota, not nproc (nproc obeys OMP_NUM_THREADS=1 and the box shows 112 host cores but allows ~15)
NC=$(python -c "q=open('/sys/fs/cgroup/cpu.max').read().split(); print(int(int(q[0])/int(q[1])) if q[0]!='max' else __import__('os').cpu_count())" 2>/dev/null || echo 16)
WA=$(( NC / 2 )); WB=$(( NC - WA - 2 )); [ $WA -lt 2 ] && WA=2; [ $WB -lt 2 ] && WB=2
python train_convention.py --scratch --d 384 --layers 12 --heads 8 --amp --gauss-frac 0.15 --minutes ${BIG_MIN:-150} --bs 48 --workers $WA --lr 3e-4 --out ckpt_big.pt > /root/big.log 2>&1 &
(
  i=1
  for g in 0.15 0.3 0.0; do
    python train_convention.py --init ckpt_conv_s1.pt --gauss-frac $g --seed $((i + 10)) --amp --minutes ${ENS_MIN:-45} --bs 48 --workers $WB --lr 1.5e-4 --out ckpt_ens$i.pt > /root/ens$i.log 2>&1
    i=$((i + 1))
  done
) &
wait
for f in big ens1 ens2 ens3; do echo "== $f"; cat /root/$f.log; done > /root/ltc/proto/scale_log.txt
touch /root/DONE2
