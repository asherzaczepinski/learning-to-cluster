# Size test: results

Plan fixed in final3/PREREGISTRATION.md before any run. ARI on non-noise points, full datasets.
Run: {'grid_ckpt': 'ckpt_grid.pt', 'hdbscan_impl': 'hdbscan (McInnes et al.)', 'hdb_limit_s': 900, 'cpus': 24, 'njobs': 6, 'gpu': 'NVIDIA GeForce RTX 4090'}

## Pre-registered comparisons (family-weighted, paired bootstrap over families)

| | Comparison | Difference [95% CI] | Verdict | items (DNF dropped) | families |
|---|---|---:|---|---:|---:|
| S1 | grid model (all points) minus HDBSCAN default (mcs=10, all points) | -0.121 [-0.325, +0.065] | inconclusive | 24 (7) | 12 |
| S2 | grid model (all points) minus HDBSCAN scaled (mcs=max(10, n/1000), all points) | -0.125 [-0.321, +0.053] | inconclusive | 23 (8) | 12 |
| S3 | winner, 400 pts + nearest neighbour minus HDBSCAN default (mcs=10, all points) | -0.005 [-0.155, +0.140] | inconclusive | 31 (0) | 12 |
| S4 | winner, 400 pts + nearest neighbour minus HDBSCAN scaled (mcs=max(10, n/1000), all points) | -0.014 [-0.158, +0.130] | inconclusive | 30 (1) | 12 |
| S5 | grid model (all points) minus winner, 400 pts + nearest neighbour | -0.141 [-0.287, -0.026] | worse | 24 (7) | 12 |

Grid model could not run on 7 items (too many occupied cubes even at 2 slices per axis): sipu__worms_64 (32,157 cubes), mnist__digits70k (1,234 cubes), elki__snn_all-relevant_40d (full) (9,082 cubes), elki__snn_10-relevant_40d (full) (8,982 cubes), elki__snn_half-relevant_40d (full) (9,056 cubes), elki__snn_all-dependent_40d (full) (8,566 cubes), elki__snn_10-dependent_40d (full) (7,851 cubes)

Same comparisons with those items scored as ARI 0 for the grid model:

| | Difference [95% CI] | Verdict |
|---|---:|---|
| S1 | -0.132 [-0.331, +0.046] | inconclusive |
| S2 | -0.137 [-0.328, +0.031] | inconclusive |
| S5 | -0.127 [-0.274, -0.020] | worse |

## Mean ARI (family-weighted, items where the method finished)

| Method | mean ARI | DNF |
|---|---:|---:|
| grid model (all points) | 0.384 | 7 |
| winner, 400 pts + nearest neighbour | 0.500 | 0 |
| HDBSCAN default (mcs=10, all points) | 0.505 | 0 |
| HDBSCAN scaled (mcs=max(10, n/1000), all points) | 0.513 | 1 |

## Speed: seconds per dataset

| n | grid model (all points) | winner, 400 pts + nearest neighbour | HDBSCAN default (mcs=10, all points) | HDBSCAN scaled (mcs=max(10, n/1000), all points) |
|---|---|---|---|---|
| 0-20,000 (19 sets) | 0.0 | 0.4 | 0.7 | 0.7 |
| 20,000-200,000 (9 sets) | 0.1 | 0.4 | 2.1 | 2.5 |
| 200,000-1,000,000 (3 sets) | 0.3 | 0.6 | 22.3 | 279.4 |

## Every dataset

| Dataset | n | D | K | grid model (all points) | winner, 400 pts + nearest neighbour | HDBSCAN default (mcs=10, all points) | HDBSCAN scaled (mcs=max(10, n/1000), all points) |
|---|---:|---:|---:|---:|---:|---:|---:|
| sipu__worms_2 | 105,600 | 2 | 35 | 0.274 (0.0s) | 0.265 (0.4s) | 0.018 (2.1s) | 0.003 (2.3s) |
| sipu__worms_64 | 105,000 | 16 | 25 | DNF (0.1s) | 0.000 (0.6s) | 0.063 (24.1s) | 0.036 (37.1s) |
| sipu__birch1 | 100,000 | 2 | 100 | 0.000 (0.1s) | 0.000 (0.4s) | 0.103 (2.1s) | 0.087 (2.4s) |
| sipu__birch2 | 100,000 | 2 | 100 | 0.038 (0.0s) | 0.036 (0.5s) | 0.995 (1.8s) | 0.966 (2.1s) |
| mnist__digits70k | 70,000 | 16 | 10 | DNF (0.1s) | 0.000 (0.4s) | 0.045 (7.1s) | 0.041 (6.5s) |
| mnist__fashion70k | 70,000 | 16 | 10 | 0.001 (0.2s) | 0.357 (0.4s) | 0.106 (4.9s) | 0.051 (4.8s) |
| barton__banana (full) | 4,811 | 2 | 2 | 1.000 (0.0s) | 1.000 (0.4s) | 1.000 (0.5s) | 1.000 (0.5s) |
| barton__dense-disk-5000 (full) | 5,000 | 2 | 2 | 0.000 (0.0s) | 0.798 (0.4s) | 0.863 (0.6s) | 0.863 (0.5s) |
| barton__disk-4000n (full) | 4,000 | 2 | 2 | 0.000 (0.0s) | 0.000 (0.4s) | 0.712 (0.5s) | 0.712 (0.6s) |
| barton__disk-4500n (full) | 4,500 | 2 | 2 | 0.000 (0.0s) | 0.000 (0.4s) | 0.240 (0.6s) | 0.240 (0.5s) |
| barton__disk-4600n (full) | 4,600 | 2 | 2 | 0.000 (0.0s) | 0.000 (0.4s) | 0.700 (0.5s) | 0.700 (0.5s) |
| barton__disk-5000n (full) | 5,000 | 2 | 2 | 0.000 (0.0s) | 0.000 (0.4s) | -0.005 (0.5s) | -0.005 (0.5s) |
| barton__disk-6000n (full) | 6,000 | 2 | 2 | 0.000 (0.0s) | 0.000 (0.4s) | 0.560 (0.6s) | 0.560 (0.6s) |
| elki__snn_all-relevant_10d (full) | 10,000 | 10 | 100 | 0.004 (0.1s) | 0.000 (0.4s) | 0.000 (0.9s) | 0.000 (0.9s) |
| elki__snn_all-relevant_40d (full) | 10,000 | 16 | 100 | DNF (0.0s) | 0.000 (0.6s) | 0.000 (1.0s) | 0.000 (1.0s) |
| elki__snn_10-relevant_40d (full) | 10,000 | 16 | 100 | DNF (0.0s) | 0.000 (0.4s) | 0.000 (1.0s) | 0.000 (1.0s) |
| elki__snn_half-relevant_10d (full) | 10,000 | 10 | 100 | 0.000 (0.0s) | 0.000 (0.4s) | 0.000 (0.9s) | 0.000 (1.0s) |
| elki__snn_half-relevant_40d (full) | 10,000 | 16 | 100 | DNF (0.0s) | 0.000 (0.4s) | 0.000 (1.0s) | 0.000 (1.0s) |
| elki__snn_all-dependent_40d (full) | 10,000 | 16 | 100 | DNF (0.0s) | 0.000 (0.4s) | 0.000 (1.0s) | 0.000 (1.0s) |
| elki__snn_10-dependent_40d (full) | 10,000 | 16 | 100 | DNF (0.0s) | 0.000 (0.4s) | 0.000 (1.0s) | 0.000 (1.0s) |
| uci__anuran_calls (full) | 7,195 | 16 | 10 | 0.622 (0.0s) | 0.905 (0.4s) | 0.735 (0.7s) | 0.735 (0.7s) |
| uci__dry_bean (full) | 13,611 | 16 | 7 | 0.358 (0.1s) | 0.545 (0.4s) | 0.034 (0.8s) | 0.033 (0.8s) |
| gmix 2-D, n=10000 | 10,000 | 2 | 6 | 0.713 (0.0s) | 0.527 (0.4s) | 0.519 (0.6s) | 0.519 (0.6s) |
| gmix 8-D, n=10000 | 10,000 | 8 | 6 | 0.998 (0.1s) | 0.998 (0.4s) | 0.992 (0.7s) | 0.992 (0.7s) |
| shapes 2-D, n=10000 | 10,000 | 2 | 4 | 0.693 (0.0s) | 0.699 (0.4s) | 0.996 (0.6s) | 0.996 (0.6s) |
| gmix 2-D, n=100000 | 100,000 | 2 | 6 | 0.659 (0.1s) | 0.561 (0.4s) | 0.527 (2.1s) | 0.543 (2.5s) |
| gmix 8-D, n=100000 | 100,000 | 8 | 6 | 0.997 (0.1s) | 0.997 (0.4s) | 0.999 (4.1s) | 0.997 (4.6s) |
| shapes 2-D, n=100000 | 100,000 | 2 | 4 | 0.688 (0.1s) | 0.930 (0.4s) | 1.000 (2.1s) | 0.999 (2.3s) |
| gmix 2-D, n=1000000 | 1,000,000 | 2 | 6 | 0.588 (0.3s) | 0.560 (0.5s) | 0.054 (22.3s) | DNF (960.6s) |
| gmix 8-D, n=1000000 | 1,000,000 | 8 | 6 | 0.985 (1.8s) | 0.999 (2.2s) | 1.000 (125.2s) | 0.983 (279.4s) |
| shapes 2-D, n=1000000 | 1,000,000 | 2 | 4 | 0.689 (0.3s) | 0.988 (0.6s) | 0.882 (22.1s) | 0.912 (54.9s) |
