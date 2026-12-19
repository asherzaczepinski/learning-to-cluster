#!/bin/bash
# Download every dataset of Gagolewski's clustering-data-v1 suite that is NOT among the 71 dev
# datasets in ../../realdata/data (see ../README.md). Files named <battery>__<name>.<ext>.
cd "$(dirname "$0")"
B=https://raw.githubusercontent.com/gagolews/clustering-data-v1/master
while read -r src dst; do
  [ -s "$dst" ] || curl -s -f -o "$dst" "$B/$src" || echo "FAILED $src"
done < filelist.txt
