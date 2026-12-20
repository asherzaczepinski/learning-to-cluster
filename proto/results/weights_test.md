# Asher: shift the ensemble's vote split per dataset (DEV data, 400 points, 8 views, cached answers)

Pool: s1, big, gauss, ab_control, ens1, ens2, ens3, views_8h. Start: big 50% + six s1-family models 50% (the second test's split).
Coordinate descent, 3 passes. Stability = agreement between two independent samples (no answer key).

| Split | Dev score | 2-D | higher-D |
|---|---:|---:|---:|
| fixed split | 0.606 | 0.622 | 0.590 |
| stability-descended split | 0.627 | 0.654 | 0.600 |
| oracle-descended split | 0.655 | 0.694 | 0.616 |

Stability-descended minus fixed: +0.021 [+0.004, +0.042]
