# Hybrid v2 on the DEV datasets (3 x 800 + NN), margin 0.0

| Method | Dev score | 2-D | higher-D |
|---|---:|---:|---:|
| GMM + BIC | 0.499 | 0.516 | 0.483 |
| ours | 0.645 | 0.690 | 0.600 |
| HYBRID v2 | 0.648 | 0.680 | 0.615 |
| perfect switch | 0.695 | 0.757 | 0.633 |

Hybrid v2 minus GMM + BIC: +0.148 [+0.081, +0.221]

Hybrid v2 minus ours: +0.003 [-0.017, +0.024]

Uses ours on 74% of samples
