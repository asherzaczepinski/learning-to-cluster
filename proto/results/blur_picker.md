# Asher: pick the blur, then pick the method (DEV data, 3 x 400 + nearest neighbour)

Blur levels (0.0, 0.05, 0.1, 0.2, 0.35) (x sqrt(features), one mean-shift step); methods ['s1', 'HDBSCAN', 'k-means', 'spectral', 'GMM + BIC', 'mean shift']. Pickers trained on synthetic puzzles only.

| Version | Dev score | 2-D | higher-D |
|---|---:|---:|---:|
| s1 alone | 0.563 | 0.603 | 0.523 |
| method picker (no blur) | 0.566 | 0.594 | 0.538 |
| BLUR + METHOD PICKER | 0.602 | 0.650 | 0.553 |
| best method alone (oracle) | 0.722 | 0.793 | 0.650 |
| best blur + method (oracle) | 0.770 | 0.846 | 0.694 |

method picker (no blur) minus s1: +0.003 [-0.013, +0.021] (higher-D +0.014, 2-D -0.009)

BLUR + METHOD PICKER minus s1: +0.038 [+0.007, +0.077] (higher-D +0.030, 2-D +0.047)

Most chosen pairs on dev: blur 0.0 + s1 (37), blur 0.2 + s1 (34), blur 0.05 + s1 (25), blur 0.1 + s1 (23), blur 0.35 + s1 (21), blur 0.05 + k-means (13), blur 0.0 + GMM + BIC (8), blur 0.1 + GMM + BIC (8)
