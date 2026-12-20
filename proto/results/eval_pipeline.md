# Asher's pipeline on the DEV datasets (all points; 3 samples of 400 + nearest neighbour)

Planner: per-dimension blur + weight (from every dimension's histogram); technique picked per dataset.

| Version | Dev score | 2-D | higher-D |
|---|---:|---:|---:|
| s1 alone (original data) | 0.558 | 0.601 | 0.516 |
| pipeline + s1 | 0.569 | 0.600 | 0.538 |
| pipeline + k-means | 0.393 | 0.415 | 0.371 |
| pipeline + GMM + BIC | 0.510 | 0.537 | 0.483 |
| pipeline + HDBSCAN | 0.565 | 0.673 | 0.456 |
| pipeline + spectral | 0.494 | 0.516 | 0.472 |
| PIPELINE + PICKER | 0.583 | 0.608 | 0.557 |
| oracle (best technique) | 0.720 | 0.790 | 0.649 |

pipeline + s1 minus s1 alone: dev score +0.010 [-0.002, +0.030] (higher-D +0.021, 2-D -0.001)

PIPELINE + PICKER minus s1 alone: dev score +0.024 [-0.002, +0.057] (higher-D +0.041, 2-D +0.008)

Picker's choices: s1 (ours) 163, k-means 17, GMM + BIC 5, HDBSCAN 10, spectral 18
