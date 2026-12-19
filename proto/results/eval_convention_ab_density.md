# Definition switch: universal model fine-tuned with a gap/component switch (ckpt_ab_density.pt)

## Synthetic (no regressions?)

| Group | Universal (before) | Switch = gap (0) | Switch = component (1) |
|---|---:|---:|---:|
| 2-D classics | 0.972 | 0.973 | 0.977 |
| Multi-scale | 0.965 | 0.962 | 0.957 |
| New puzzle types (2-D) | 0.958 | 0.953 | 0.952 |
| Higher dimensions (3-16) | 0.925 | 0.918 | 0.920 |
| Says 'one cluster' on single clusters | 100% | 100% | 100% |

## Real benchmarks (switch = component, fixed in advance)

| Data | Switch model | Universal | 2-D / high-D specialist | HDBSCAN | Switch minus universal [95% CI] | Switch minus HDBSCAN [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Real, 2-D (56) | 0.597 | 0.511 | 0.637 | 0.603 | +0.087 [+0.024, +0.156] | -0.006 [-0.096, +0.080] |
| Real, 3-60 features (15) | 0.523 | 0.427 | 0.510 | 0.400 | +0.096 [-0.035, +0.247] | +0.124 [-0.017, +0.262] |

Switch minus specialist: Real, 2-D (56): -0.040 [-0.111, +0.029]; Real, 3-60 features (15): +0.013 [-0.096, +0.114]
