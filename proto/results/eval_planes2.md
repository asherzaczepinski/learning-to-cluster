# Asher's every-pair model (learned focus over feature-pair planes, s1 frozen): DEV data with 3+ features

3 samples of 400 points per dataset (same as pairs2d.py), nearest neighbour for the rest.

| Model | mean ARI | 3-D sets | 7-16-D sets | vs s1 [95% CI] |
|---|---:|---:|---:|---:|
| s1 alone | 0.531 | 0.825 | 0.273 | +0.000 [+0.000, +0.000] |
| top-k + s1 (hand rule) | 0.571 | 0.919 | 0.267 | +0.040 [-0.013, +0.107] |
| ckpt_planes2_q1.pt | 0.545 | 0.855 | 0.273 | +0.014 [-0.003, +0.036] |
| ckpt_planes2_q2.pt | 0.533 | 0.865 | 0.243 | +0.003 [-0.054, +0.049] |
| ckpt_planes2_q3.pt | 0.505 | 0.855 | 0.199 | -0.025 [-0.138, +0.046] |
| ckpt_planes2.pt | 0.557 | 0.867 | 0.286 | +0.027 [-0.017, +0.071] |
