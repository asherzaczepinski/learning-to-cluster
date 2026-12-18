#!/bin/bash
# Runs ON the rented GPU: train the universal clusterer (big model, every puzzle type, 2-16 dims).
cd /root/ltc/proto
ulimit -n 65536
python train_universal.py --minutes ${UNI_MIN:-70} --d 256 --layers 8 --heads 8 --bs 64 --lr 4e-4 > /root/uni.log 2>&1
cp /root/uni.log /root/ltc/proto/uni_log.txt
tail -3 /root/uni.log
touch /root/DONE2
