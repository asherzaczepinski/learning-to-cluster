# Asher: pick the blur, then pick the method (DEV data, 3 x 800 + nearest neighbour; main model ckpt_vbig_control_q2.pt)

Blur levels (0.0, 0.05, 0.1, 0.2, 0.35) (x sqrt(features), one mean-shift step); methods ['s1', 'HDBSCAN', 'k-means', 'spectral', 'GMM + BIC', 'mean shift']. Pickers trained on synthetic puzzles only.

| Version | Dev score | 2-D | higher-D |
|---|---:|---:|---:|
| s1 alone | 0.611 | 0.653 | 0.569 |
| method picker (no blur) | 0.614 | 0.657 | 0.570 |
| BLUR + METHOD PICKER | 0.647 | 0.685 | 0.609 |
| best method alone (oracle) | 0.745 | 0.832 | 0.659 |
| best blur + method (oracle) | 0.784 | 0.864 | 0.703 |

method picker (no blur) minus s1: +0.003 [-0.031, +0.041] (higher-D +0.001, 2-D +0.004)

BLUR + METHOD PICKER minus s1: +0.036 [+0.004, +0.073] (higher-D +0.040, 2-D +0.032)

Most chosen pairs on dev: blur 0.0 + s1 (59), blur 0.1 + s1 (27), blur 0.05 + s1 (22), blur 0.2 + s1 (14), blur 0.0 + HDBSCAN (11), blur 0.35 + s1 (11), blur 0.05 + k-means (8), blur 0.35 + k-means (8)
