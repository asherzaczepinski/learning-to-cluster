# Test 7 results (plan in PREREGISTRATION.md, committed and pushed before the run)

14 real datasets, 40 fresh synthetic shape datasets; ARI on all points, mean of 3 samples of 800.

| | Question | Five experts | Other | Difference [95% CI] | Verdict |
|---|---|---:|---:|---:|---|
| H1 | better than GMM on real data | 0.256 | 0.256 | +0.000 [-0.075, +0.082] | not significant |
| H2 | better than GMM on fresh shapes | 0.871 | 0.651 | +0.220 [+0.137, +0.304] | **better** |
| H3 | better than its graph expert alone on real data | 0.256 | 0.158 | +0.098 [+0.026, +0.200] | **better** |
| H4 | not worse than GMM on real data (margin 0.05) | | | +0.000 [-0.075, +0.082] | not shown |

**Claim not met. The gate adds more than its best expert.**

## Every method (secondary)

| Method | Real | Shapes |
|---|---:|---:|
| FULL | 0.256 | 0.871 |
| GRAPH | 0.158 | 0.309 |
| GMM + BIC | 0.256 | 0.651 |
| OLD MODEL | 0.151 | 0.901 |
| expert alone: bells | 0.028 | 0.418 |
| expert alone: sphere | 0.217 | 0.402 |
| expert alone: neighbours | 0.005 | 0.010 |
| HDBSCAN | 0.161 | 0.680 |
| TabClustPFN | 0.223 | 0.590 |

## Real datasets (ARI; groups found in brackets)

| Dataset | n | true groups | FULL | GRAPH | GMM + BIC | OLD MODEL | expert alone: bells | expert alone: sphere | expert alone: neighbours | HDBSCAN | TabClustPFN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| kmnist | 10,000 | 10 | 0.037 (4) | 0.022 (5) | 0.051 (3) | 0.015 (4) | 0.005 (1) | 0.040 (3) | 0.009 (800) | 0.000 (1) | 0.064 (10) |
| tf_flowers | 3,670 | 5 | 0.614 (21) | 0.633 (21) | 0.627 (5) | 0.032 (3) | 0.000 (1) | 0.448 (5) | 0.010 (798) | 0.699 (5) | 0.634 (10) |
| rock_paper_scissors | 2,892 | 3 | 0.116 (41) | 0.107 (48) | 0.198 (10) | 0.042 (3) | 0.000 (1) | 0.210 (10) | 0.006 (800) | 0.154 (16) | 0.177 (7) |
| horses_humans | 1,283 | 2 | 0.155 (29) | 0.072 (43) | 0.250 (10) | 0.555 (3) | 0.000 (1) | 0.236 (9) | 0.002 (796) | 0.225 (22) | 0.278 (7) |
| beans | 1,295 | 3 | 0.422 (13) | 0.282 (12) | 0.419 (3) | 0.287 (2) | 0.000 (1) | 0.477 (3) | 0.003 (800) | 0.128 (2) | 0.312 (10) |
| emotion | 20,000 | 6 | 0.000 (2) | -0.001 (1) | 0.001 (1) | -0.000 (2) | 0.000 (1) | 0.001 (1) | 0.002 (800) | 0.002 (1) | 0.032 (10) |
| imdb | 20,000 | 2 | 0.001 (2) | 0.000 (2) | 0.012 (2) | 0.001 (2) | 0.000 (1) | 0.000 (1) | 0.001 (800) | 0.000 (1) | 0.041 (2) |
| pubmed_rct | 20,000 | 5 | 0.027 (13) | 0.022 (8) | 0.007 (2) | -0.003 (2) | 0.000 (1) | 0.015 (2) | 0.001 (799) | 0.000 (1) | 0.019 (10) |
| arxiv11 | 2,500 | 11 | 0.461 (52) | 0.473 (32) | 0.313 (5) | 0.022 (2) | 0.165 (3) | 0.241 (4) | 0.023 (746) | 0.261 (5) | 0.075 (2) |
| tweet_topic | 6,908 | 6 | 0.191 (15) | 0.123 (8) | 0.348 (3) | 0.118 (2) | 0.217 (2) | 0.363 (3) | 0.005 (796) | -0.006 (2) | 0.067 (5) |
| land_mines | 338 | 5 | 0.108 (4) | 0.079 (9) | 0.066 (10) | 0.071 (3) | 0.002 (2) | 0.090 (14) | 0.000 (338) | 0.021 (2) | 0.002 (2) |
| room_occupancy | 10,129 | 4 | 0.708 (3) | 0.019 (21) | 0.303 (8) | 0.759 (3) | 0.000 (1) | 0.216 (5) | 0.002 (800) | 0.771 (3) | 0.875 (2) |
| forest_fires_dz | 243 | 2 | 0.443 (3) | 0.280 (5) | 0.383 (6) | 0.000 (1) | 0.000 (1) | 0.458 (3) | 0.000 (243) | 0.000 (1) | 0.276 (7) |
| rt_iot | 20,000 | 12 | 0.305 (2) | 0.105 (12) | 0.603 (8) | 0.210 (5) | 0.000 (1) | 0.241 (5) | 0.002 (800) | 0.003 (26) | 0.267 (2) |
