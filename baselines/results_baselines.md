# Published learned clusterers on the project's real-data protocol

Same 72 files, same 3 subsamples of <= 400 points, same seeds and preprocessing as `proto/eval_universal.py`; mean ARI over the 3 subsamples, then over datasets (points with label -1 = noise ignored). Produced by `baselines/run_baselines.py`.

Primary baseline settings (fixed before looking at real data): **TabClustPFN auto K** (their `cluster.py` default: per-column z-norm, K predicted in 2..10) and **Cluster-PFN auto K (hard)** (pfn_hard_2D / pfn_hard_5D, the checkpoints their external-metrics notebook uses). Other rows are secondary.

| Method | Real, 2-D (56) | Real, 3-60 features (15) | Real, 3-60 (project's 16-entry list, hepta x2) |
|---|---:|---:|---:|
| Universal (one pass) | 0.511 | 0.427 | 0.463 |
| HDBSCAN | 0.603 | 0.400 | 0.437 |
| 2-D specialist (clusterer v2) | 0.637 | n/a | n/a |
| Spectral (given K) | 0.696 | 0.619 | 0.643 |
| Switch model (eval_convention, switch=1) | 0.588 | 0.396 | 0.434 |
| Switch model s1 (conv_s1, switch=1) | 0.599 | 0.536 | 0.565 |
| TabClustPFN auto K | 0.436 | 0.420 | 0.457 |
| TabClustPFN given K | 0.496 | 0.515 | 0.527 |
| TabClustPFN auto K, no re-norm | 0.420 | 0.495 | 0.527 |
| Cluster-PFN auto K (hard) | 0.411 | 0.400 | 0.419 |
| Cluster-PFN given K (hard) | 0.469 | 0.474 | 0.495 |
| Cluster-PFN auto K (easy) | 0.413 | 0.272 | 0.293 |
| Cluster-PFN given K (easy) | 0.464 | 0.343 | 0.363 |

## Switch model (eval_convention.json, switch=1) minus baseline: paired bootstrap 95% CI over datasets

| Group | Baseline | Difference [95% CI] |
|---|---|---:|
| Real, 2-D (56) | TabClustPFN auto K | +0.152 [+0.067, +0.236] * |
| Real, 2-D (56) | TabClustPFN given K | +0.092 [+0.003, +0.179] * |
| Real, 2-D (56) | TabClustPFN auto K, no re-norm | +0.167 [+0.082, +0.256] * |
| Real, 2-D (56) | Cluster-PFN auto K (hard) | +0.176 [+0.077, +0.277] * |
| Real, 2-D (56) | Cluster-PFN given K (hard) | +0.119 [+0.029, +0.213] * |
| Real, 2-D (56) | Cluster-PFN auto K (easy) | +0.175 [+0.081, +0.275] * |
| Real, 2-D (56) | Cluster-PFN given K (easy) | +0.124 [+0.032, +0.216] * |
| Real, 3-60 features (15) | TabClustPFN auto K | -0.024 [-0.151, +0.115] |
| Real, 3-60 features (15) | TabClustPFN given K | -0.118 [-0.282, +0.034] |
| Real, 3-60 features (15) | TabClustPFN auto K, no re-norm | -0.099 [-0.242, +0.053] |
| Real, 3-60 features (15) | Cluster-PFN auto K (hard) | -0.004 [-0.130, +0.127] |
| Real, 3-60 features (15) | Cluster-PFN given K (hard) | -0.078 [-0.251, +0.085] |
| Real, 3-60 features (15) | Cluster-PFN auto K (easy) | +0.124 [-0.005, +0.256] |
| Real, 3-60 features (15) | Cluster-PFN given K (easy) | +0.053 [-0.074, +0.183] |

\* = interval excludes zero.

## Caveats

- Both baselines can only output 2..10 (TabClustPFN) or 1..10 (Cluster-PFN) clusters; 9 of the 56 2-D sets have more than 10 true clusters (given-K runs are capped at 10 there). Table below drops them.
- TabClustPFN cannot answer K = 1; given-K with K = 1 is scored as all-one-cluster.
- Cluster-PFN has only 2-D and 5-D checkpoints: 3-4 feature data is min-max scaled then zero-padded to 5 columns (never seen in training); 7-16 feature data is PCA'd to 5 first. Its prior is a plain Gaussian mixture.
- TabClustPFN re-z-normalizes each column (its default), which changes the aspect ratio of 2-D shapes; the 'no re-norm' row feeds the protocol's globally scaled points directly.
- All inputs are <= 400 points (both models' training ranges cover this; TabClustPFN: <= 1000 rows, <= 64 features).

## 2-D group without the 9 datasets with more than 10 true clusters (47 left)

| Method | Mean ARI |
|---|---:|
| Universal (one pass) | 0.491 |
| HDBSCAN | 0.631 |
| 2-D specialist (clusterer v2) | 0.615 |
| Spectral (given K) | 0.661 |
| Switch model (eval_convention, switch=1) | 0.586 |
| Switch model s1 (conv_s1, switch=1) | 0.603 |
| TabClustPFN auto K | 0.444 |
| TabClustPFN given K | 0.514 |
| TabClustPFN auto K, no re-norm | 0.430 |
| Cluster-PFN auto K (hard) | 0.420 |
| Cluster-PFN given K (hard) | 0.488 |
| Cluster-PFN auto K (easy) | 0.435 |
| Cluster-PFN given K (easy) | 0.496 |

## Every dataset

| Dataset | true K | Switch | Universal | HDBSCAN | TabClustPFN auto K | TabClustPFN given K | TabClustPFN auto K, no re-norm | Cluster-PFN auto K (hard) | Cluster-PFN given K (hard) | Cluster-PFN auto K (easy) | Cluster-PFN given K (easy) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real: fcps/engytime (2-D) | 2 | 0.82 | 0.88 | 0.31 | 0.56 | 0.67 | 0.54 | 0.87 | 0.87 | 0.86 | 0.86 |
| real: fcps/hepta (3-D) | 7 | 1.00 | 1.00 | 1.00 | 1.00 | 0.70 | 1.00 | 0.71 | 0.81 | 0.59 | 0.66 |
| real: fcps/lsun (2-D) | 3 | 0.68 | 0.65 | 0.99 | 0.65 | 0.43 | 0.65 | 0.56 | 0.99 | 0.69 | 0.80 |
| real: fcps/target (2-D) | 6 | 1.00 | 1.00 | 1.00 | 0.64 | 0.64 | 0.64 | 0.38 | 0.60 | 0.31 | 0.38 |
| real: fcps/twodiamonds (2-D) | 2 | 0.98 | 0.00 | 0.87 | 0.53 | 0.97 | 0.95 | 0.29 | 0.97 | 0.57 | 0.93 |
| real: fcps/wingnut (2-D) | 2 | 0.43 | 0.00 | 0.29 | 0.30 | 0.47 | 0.53 | 0.12 | 0.08 | 0.11 | 0.13 |
| real: graves/dense (2-D) | 2 | 1.00 | 1.00 | 0.79 | 0.62 | 0.98 | 0.63 | 1.00 | 1.00 | 1.00 | 1.00 |
| real: graves/fuzzyx (2-D) | 5 | 0.57 | 0.00 | 0.24 | 0.54 | 0.69 | 0.53 | 0.40 | 0.39 | 0.40 | 0.40 |
| real: graves/line (2-D) | 2 | 1.00 | 1.00 | 1.00 | 0.13 | -0.01 | 0.13 | 0.55 | 1.00 | 1.00 | 1.00 |
| real: graves/parabolic (2-D) | 2 | 0.84 | 0.00 | 0.43 | 0.31 | 0.49 | 0.27 | 0.22 | 0.56 | 0.27 | 0.52 |
| real: graves/ring (2-D) | 2 | 1.00 | 1.00 | 1.00 | 0.62 | 1.00 | 0.61 | 0.23 | 0.48 | 0.19 | 0.73 |
| real: graves/ring_noisy (2-D) | 2 | 1.00 | 1.00 | 1.00 | 0.58 | 1.00 | 0.59 | 0.23 | 0.60 | 0.19 | 0.76 |
| real: graves/ring_outliers (2-D) | 5 | 1.00 | 1.00 | 0.93 | 0.63 | 0.64 | 0.63 | 0.22 | 0.42 | 0.18 | 0.23 |
| real: graves/zigzag (2-D) | 3 | 0.35 | 0.00 | 1.00 | 0.35 | 0.72 | 0.38 | 0.46 | 0.34 | 0.45 | 0.31 |
| real: graves/zigzag_noisy (2-D) | 3 | 0.27 | 0.19 | 0.99 | 0.35 | 0.19 | 0.35 | 0.33 | 0.35 | 0.40 | 0.21 |
| real: graves/zigzag_outliers (2-D) | 3 | 0.62 | 0.35 | 1.00 | 0.38 | 0.13 | 0.36 | 0.63 | 0.19 | 0.48 | 0.52 |
| real: fcps/atom (3-D) | 2 | 0.32 | 0.57 | 1.00 | 0.62 | 1.00 | 0.74 | 0.56 | 0.90 | 0.45 | 0.75 |
| real: fcps/chainlink (3-D) | 2 | 0.00 | 0.00 | 1.00 | 0.28 | 0.71 | 0.29 | 0.18 | 0.78 | 0.14 | 0.17 |
| real: fcps/tetra (3-D) | 4 | 0.25 | 0.27 | 0.43 | 0.67 | 0.67 | 0.67 | 0.68 | 0.68 | 0.32 | 0.33 |
| real: uci/ecoli (7-D) | 8 | 0.40 | 0.69 | 0.40 | 0.69 | 0.66 | 0.69 | 0.54 | 0.55 | 0.17 | 0.21 |
| real: uci/glass (9-D) | 6 | 0.21 | 0.27 | 0.25 | 0.26 | 0.27 | 0.26 | 0.15 | 0.21 | 0.25 | 0.23 |
| real: uci/ionosphere (16-D) | 2 | 0.24 | 0.18 | 0.08 | 0.33 | 0.59 | 0.30 | 0.14 | -0.03 | 0.12 | -0.04 |
| real: uci/sonar (16-D) | 2 | -0.00 | -0.00 | 0.00 | 0.05 | -0.00 | 0.00 | -0.01 | -0.00 | -0.00 | -0.00 |
| real: uci/statlog (16-D) | 7 | 0.36 | 0.36 | 0.21 | 0.01 | 0.41 | 0.39 | 0.33 | 0.30 | 0.26 | 0.28 |
| real: uci/wdbc (16-D) | 2 | 0.00 | 0.22 | 0.00 | 0.03 | 0.03 | 0.70 | 0.41 | 0.46 | 0.35 | 0.35 |
| real: uci/wine (13-D) | 3 | 0.66 | 0.55 | 0.26 | 0.81 | 0.76 | 0.81 | 0.53 | 0.53 | 0.07 | 0.16 |
| real: uci/yeast (8-D) | 10 | 0.00 | 0.00 | -0.00 | 0.02 | 0.09 | 0.03 | 0.05 | 0.05 | 0.02 | 0.04 |
| real: other/chameleon_t4_8k (2-D) | 6 | 0.00 | 0.00 | 0.45 | 0.49 | 0.53 | 0.48 | 0.33 | 0.38 | 0.26 | 0.26 |
| real: other/chameleon_t5_8k (2-D) | 6 | 0.09 | 0.00 | 0.95 | 0.28 | 0.27 | 0.51 | 0.31 | 0.29 | 0.13 | 0.38 |
| real: other/chameleon_t7_10k (2-D) | 9 | 0.00 | 0.00 | 0.30 | 0.41 | 0.37 | 0.38 | 0.36 | 0.33 | 0.30 | 0.32 |
| real: other/chameleon_t8_8k (2-D) | 8 | 0.00 | 0.00 | 0.35 | 0.49 | 0.49 | 0.41 | 0.49 | 0.46 | 0.50 | 0.47 |
| real: other/hdbscan (2-D) | 6 | 0.72 | 0.77 | 0.77 | 0.40 | 0.62 | 0.41 | 0.52 | 0.59 | 0.53 | 0.56 |
| real: other/square (2-D) | 2 | 0.00 | 0.00 | 0.61 | 0.21 | 0.73 | 0.22 | 0.36 | 0.41 | 0.26 | 0.37 |
| real: sipu/a1 (2-D) | 20 | 0.36 | 0.73 | 0.51 | 0.32 | 0.35 | 0.20 | 0.39 | 0.39 | 0.36 | 0.36 |
| real: sipu/a2 (2-D) | 35 | 0.00 | 0.01 | 0.35 | 0.32 | 0.32 | 0.26 | 0.23 | 0.23 | 0.20 | 0.20 |
| real: sipu/a3 (2-D) | 50 | 0.26 | 0.00 | 0.14 | 0.22 | 0.22 | 0.23 | 0.15 | 0.16 | 0.07 | 0.09 |
| real: sipu/aggregation (2-D) | 7 | 0.96 | 0.91 | 0.85 | 0.56 | 0.61 | 0.49 | 0.70 | 0.82 | 0.79 | 0.81 |
| real: sipu/compound (2-D) | 6 | 0.89 | 0.84 | 0.76 | 0.74 | 0.80 | 0.75 | 0.43 | 0.45 | 0.47 | 0.47 |
| real: sipu/d31 (2-D) | 31 | 0.87 | 0.89 | 0.28 | 0.32 | 0.32 | 0.34 | 0.29 | 0.29 | 0.28 | 0.28 |
| real: sipu/flame (2-D) | 2 | 0.93 | 0.89 | 0.58 | 0.27 | 0.44 | 0.24 | 0.20 | 0.29 | 0.40 | 0.40 |
| real: sipu/jain (2-D) | 2 | 1.00 | 1.00 | 0.90 | 0.24 | 0.42 | 0.23 | 0.05 | 0.03 | 0.11 | 0.10 |
| real: sipu/pathbased (2-D) | 3 | 0.66 | 0.74 | 0.72 | 0.57 | 0.50 | 0.40 | 0.32 | 0.48 | 0.67 | 0.52 |
| real: sipu/r15 (2-D) | 15 | 0.99 | 0.98 | 0.70 | 0.43 | 0.43 | 0.40 | 0.50 | 0.50 | 0.45 | 0.45 |
| real: sipu/s1 (2-D) | 15 | 0.99 | 0.98 | 0.95 | 0.61 | 0.62 | 0.58 | 0.52 | 0.52 | 0.42 | 0.42 |
| real: sipu/s2 (2-D) | 15 | 0.86 | 0.82 | 0.67 | 0.46 | 0.49 | 0.48 | 0.56 | 0.56 | 0.46 | 0.46 |
| real: sipu/s3 (2-D) | 15 | 0.60 | 0.60 | 0.27 | 0.49 | 0.49 | 0.49 | 0.40 | 0.40 | 0.23 | 0.23 |
| real: sipu/s4 (2-D) | 15 | 0.47 | 0.51 | 0.24 | 0.37 | 0.38 | 0.37 | 0.26 | 0.26 | 0.21 | 0.21 |
| real: sipu/spiral (2-D) | 3 | -0.01 | -0.01 | 0.55 | 0.03 | -0.01 | 0.01 | 0.00 | -0.00 | 0.03 | 0.00 |
| real: sipu/unbalance (2-D) | 8 | 0.99 | 0.99 | 0.99 | 0.74 | 0.95 | 0.12 | 0.85 | 0.93 | 1.00 | 0.93 |
| real: wut/circles (2-D) | 4 | 1.00 | 1.00 | 0.91 | 0.43 | 0.57 | 0.43 | 0.18 | 0.02 | 0.24 | 0.09 |
| real: wut/cross (2-D) | 4 | 0.00 | 0.00 | 0.07 | 0.06 | 0.11 | 0.06 | 0.40 | 0.45 | 0.39 | 0.38 |
| real: wut/graph (2-D) | 10 | 0.00 | 0.00 | 0.41 | 0.07 | 0.41 | 0.06 | 0.47 | 0.47 | 0.43 | 0.43 |
| real: wut/isolation (2-D) | 3 | 0.91 | 1.00 | 0.19 | 0.04 | -0.00 | 0.03 | 0.03 | 0.02 | 0.05 | 0.09 |
| real: wut/labirynth (2-D) | 6 | 0.21 | -0.02 | 0.31 | 0.31 | 0.31 | 0.29 | 0.30 | 0.37 | 0.30 | 0.33 |
| real: wut/mk1 (2-D) | 3 | 0.99 | 0.99 | 0.88 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 | 0.99 |
| real: wut/mk2 (2-D) | 2 | 0.00 | -0.00 | 0.05 | 0.01 | 0.00 | 0.01 | 0.01 | 0.00 | 0.00 | 0.00 |
| real: wut/mk3 (3-D) | 3 | 0.85 | 0.84 | 0.47 | 0.86 | 0.86 | 0.86 | 0.54 | 0.49 | 0.56 | 0.51 |
| real: wut/mk4 (3-D) | 3 | 0.89 | 0.88 | 0.49 | 0.44 | 0.55 | 0.44 | 0.95 | 0.98 | 0.55 | 0.99 |
| real: wut/olympic (2-D) | 5 | 0.00 | 0.00 | 0.04 | 0.16 | 0.15 | 0.14 | 0.05 | 0.07 | 0.10 | 0.03 |
| real: wut/smile (2-D) | 6 | 0.93 | 0.66 | 0.94 | 0.57 | 0.56 | 0.61 | 0.40 | 0.36 | 0.51 | 0.52 |
| real: wut/stripes (2-D) | 2 | 0.00 | 0.00 | 0.12 | 0.14 | 0.24 | 0.09 | 0.12 | 0.26 | 0.21 | 0.26 |
| real: wut/trajectories (2-D) | 4 | 0.71 | 0.70 | 0.86 | 0.90 | 0.92 | 0.75 | 0.80 | 0.98 | 0.62 | 0.93 |
| real: wut/trapped_lovers (3-D) | 3 | 0.76 | 0.56 | 0.40 | 0.24 | 0.43 | 0.25 | 0.24 | 0.41 | 0.23 | 0.51 |
| real: wut/twosplashes (2-D) | 2 | 0.00 | 0.00 | 0.42 | 0.46 | 0.01 | 0.23 | 0.38 | 0.16 | 0.32 | 0.67 |
| real: wut/windows (2-D) | 5 | 0.06 | 0.10 | 0.45 | 0.11 | 0.11 | 0.10 | 0.27 | 0.32 | 0.32 | 0.40 |
| real: wut/x1 (2-D) | 3 | 1.00 | 1.00 | 0.99 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| real: wut/x2 (2-D) | 3 | 0.75 | 0.67 | 0.28 | 0.43 | 0.25 | 0.43 | 0.58 | 0.58 | 0.33 | 0.48 |
| real: wut/x3 (2-D) | 4 | 0.89 | 0.84 | 0.47 | 0.71 | 0.69 | 0.70 | 0.72 | 0.69 | 0.54 | 0.61 |
| real: wut/z1 (2-D) | 3 | 0.41 | 0.64 | 0.01 | 0.12 | 0.14 | 0.14 | 0.12 | 0.07 | 0.10 | 0.05 |
| real: wut/z2 (2-D) | 5 | 0.89 | 0.96 | 0.92 | 0.84 | 0.95 | 0.67 | 0.99 | 0.99 | 1.00 | 1.00 |
| real: wut/z3 (2-D) | 4 | 0.98 | 0.33 | 0.69 | 0.98 | 1.00 | 0.97 | 0.51 | 0.81 | 0.44 | 0.65 |
