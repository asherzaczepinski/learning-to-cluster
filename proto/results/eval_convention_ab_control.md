# Definition switch: universal model fine-tuned with a gap/component switch (ckpt_ab_control.pt)

## Synthetic (no regressions?)

| Group | Universal (before) | Switch = gap (0) | Switch = component (1) |
|---|---:|---:|---:|
| 2-D classics | 0.972 | 0.980 | 0.981 |
| Multi-scale | 0.965 | 0.951 | 0.950 |
| New puzzle types (2-D) | 0.958 | 0.961 | 0.952 |
| Higher dimensions (3-16) | 0.925 | 0.919 | 0.922 |
| Says 'one cluster' on single clusters | 100% | 100% | 100% |

## Real benchmarks (switch = component, fixed in advance)

| Data | Switch model | Universal | 2-D / high-D specialist | HDBSCAN | Switch minus universal [95% CI] | Switch minus HDBSCAN [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Real, 2-D (56) | 0.594 | 0.511 | 0.637 | 0.603 | +0.083 [+0.024, +0.155] | -0.010 [-0.104, +0.083] |
| Real, 3-60 features (15) | 0.545 | 0.427 | 0.510 | 0.400 | +0.118 [-0.033, +0.295] | +0.146 [+0.029, +0.267] |

Switch minus specialist: Real, 2-D (56): -0.043 [-0.108, +0.019]; Real, 3-60 features (15): +0.035 [-0.104, +0.157]
