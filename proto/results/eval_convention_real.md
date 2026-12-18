# Definition switch: universal model fine-tuned with a gap/component switch (ckpt_real.pt)

## Synthetic (no regressions?)

| Group | Universal (before) | Switch = gap (0) | Switch = component (1) |
|---|---:|---:|---:|
| 2-D classics | 0.972 | 0.974 | 0.974 |
| Multi-scale | 0.965 | 0.957 | 0.960 |
| New puzzle types (2-D) | 0.958 | 0.964 | 0.947 |
| Higher dimensions (3-16) | 0.925 | 0.924 | 0.923 |
| Says 'one cluster' on single clusters | 100% | 100% | 100% |

## Real benchmarks (switch = component, fixed in advance)

| Data | Switch model | Universal | 2-D / high-D specialist | HDBSCAN | Switch minus universal [95% CI] | Switch minus HDBSCAN [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Real, 2-D (56) | 0.552 | 0.511 | 0.637 | 0.603 | +0.041 [-0.022, +0.112] | -0.051 [-0.150, +0.049] |
| Real, 3-60 features (15) | 0.514 | 0.427 | 0.510 | 0.400 | +0.087 [-0.071, +0.253] | +0.115 [-0.054, +0.280] |

Switch minus specialist: Real, 2-D (56): -0.085 [-0.140, -0.026]; Real, 3-60 features (15): +0.004 [-0.069, +0.078]
