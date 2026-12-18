#!/bin/bash
# Download the 2-D datasets from Gagolewski's clustering benchmark battery
# (https://clustering-benchmarks.gagolewski.com, github.com/gagolews/clustering-data-v1).
cd "$(dirname "$0")" && mkdir -p data && cd data
B=https://raw.githubusercontent.com/gagolews/clustering-data-v1/master
for spec in sipu:a1,a2,a3,aggregation,compound,d31,flame,jain,pathbased,r15,s1,s2,s3,s4,spiral,unbalance wut:circles,cross,graph,isolation,labirynth,mk1,mk2,mk3,mk4,olympic,smile,stripes,trajectories,trapped_lovers,twosplashes,windows,x1,x2,x3,z1,z2,z3 graves:dense,fuzzyx,line,parabolic,ring,ring_noisy,ring_outliers,zigzag,zigzag_noisy,zigzag_outliers fcps:engytime,hepta,lsun,target,twodiamonds,wingnut other:chameleon_t4_8k,chameleon_t5_8k,chameleon_t7_10k,chameleon_t8_8k,hdbscan,square; do
  b=${spec%%:*}
  for d in $(echo "${spec#*:}" | tr , ' '); do
    curl -s -f -o "${b}__$d.data.gz" "$B/$b/$d.data.gz" && curl -s -f -o "${b}__$d.labels0.gz" "$B/$b/$d.labels0.gz"
  done
done
for spec in uci:ecoli,glass,ionosphere,sonar,statlog,wdbc,wine,yeast fcps:atom,chainlink,hepta,tetra; do b=${spec%%:*}; for d in $(echo "${spec#*:}" | tr , " "); do curl -s -f -o "hd_${b}__$d.data.gz" "$B/$b/$d.data.gz" && curl -s -f -o "hd_${b}__$d.labels0.gz" "$B/$b/$d.labels0.gz"; done; done
ls | wc -l
