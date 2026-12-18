# Paired comparison inside the zoom loop (same datasets for every method)

Difference = learned test's ARI minus the other method's ARI, with a bootstrap 95% confidence interval. If the interval is entirely above 0, the learned test is better on that kind of data.

## multiscale (200 datasets)

| Split rule | Mean ARI | Learned minus this [95% CI] |
|---|---:|---:|
| Learned test (piece-calibrated) | 0.929 | (reference) |
| Dip test, main direction | 0.897 | +0.032 [+0.025, +0.039] * |
| Dip test, distances | 0.898 | +0.032 [+0.025, +0.038] * |
| G-means (Anderson-Darling) | 0.903 | +0.026 [+0.019, +0.034] * |
| One pass (no zoom) | 0.580 | +0.349 [+0.336, +0.361] * |

## unseen (100 datasets)

| Split rule | Mean ARI | Learned minus this [95% CI] |
|---|---:|---:|
| Learned test (piece-calibrated) | 0.986 | (reference) |
| Dip test, main direction | 0.986 | +0.000 [-0.007, +0.009] |
| Dip test, distances | 0.950 | +0.037 [+0.016, +0.062] * |
| G-means (Anderson-Darling) | 0.824 | +0.163 [+0.127, +0.198] * |
| One pass (no zoom) | 0.965 | +0.022 [+0.000, +0.049] * |

## scenes (100 datasets)

| Split rule | Mean ARI | Learned minus this [95% CI] |
|---|---:|---:|
| Learned test (piece-calibrated) | 0.947 | (reference) |
| Dip test, main direction | 0.945 | +0.001 [-0.006, +0.009] |
| Dip test, distances | 0.949 | -0.002 [-0.008, +0.003] |
| G-means (Anderson-Darling) | 0.950 | -0.004 [-0.010, +0.004] |
| One pass (no zoom) | 0.948 | -0.002 [-0.018, +0.009] |

## noisy (100 datasets)

| Split rule | Mean ARI | Learned minus this [95% CI] |
|---|---:|---:|
| Learned test (piece-calibrated) | 0.876 | (reference) |
| Dip test, main direction | 0.881 | -0.005 [-0.016, +0.003] |
| Dip test, distances | 0.881 | -0.005 [-0.017, +0.004] |
| G-means (Anderson-Darling) | 0.886 | -0.010 [-0.022, +0.000] |
| One pass (no zoom) | 0.882 | -0.006 [-0.020, +0.007] |

\* = the learned test is significantly better (interval above zero).
