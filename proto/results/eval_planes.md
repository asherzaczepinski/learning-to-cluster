# Asher's every-pair model (learned focus over feature-pair planes, s1 frozen): DEV data with 3+ features

3 samples of 400 points per dataset (same as pairs2d.py), nearest neighbour for the rest.

| Model | mean ARI | 3-D sets | 7-16-D sets | vs s1 [95% CI] |
|---|---:|---:|---:|---:|
| s1 alone | 0.530 | 0.823 | 0.273 | +0.000 [+0.000, +0.000] |
| top-k + s1 (hand rule) | 0.571 | 0.919 | 0.267 | +0.041 [-0.012, +0.106] |
| ckpt_planes_q1.pt | 0.501 | 0.777 | 0.260 | -0.029 [-0.080, +0.004] |
| ckpt_planes_q2.pt | 0.507 | 0.801 | 0.250 | -0.022 [-0.057, +0.008] |
| ckpt_planes_q3.pt | 0.523 | 0.779 | 0.298 | -0.007 [-0.055, +0.042] |
| ckpt_planes.pt | 0.529 | 0.794 | 0.298 | -0.000 [-0.051, +0.048] |
