# Definition switch: universal model fine-tuned with a gap/component switch (ckpt_adapt_best.pt)

## Synthetic (no regressions?)

| Group | Universal (before) | Switch = gap (0) | Switch = component (1) |
|---|---:|---:|---:|
| 2-D classics | 0.972 | 0.974 | 0.977 |
| Multi-scale | 0.965 | 0.964 | 0.955 |
| New puzzle types (2-D) | 0.958 | 0.961 | 0.953 |
| Higher dimensions (3-16) | 0.925 | 0.921 | 0.921 |
| Says 'one cluster' on single clusters | 100% | 100% | 100% |

## Real benchmarks (switch = component, fixed in advance)

| Data | Switch model | Universal | 2-D / high-D specialist | HDBSCAN | Switch minus universal [95% CI] | Switch minus HDBSCAN [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Real, 2-D (56) | 0.599 | 0.511 | 0.637 | 0.603 | +0.088 [+0.033, +0.153] | -0.004 [-0.098, +0.086] |
| Real, 3-60 features (15) | 0.533 | 0.427 | 0.510 | 0.400 | +0.106 [-0.037, +0.272] | +0.133 [-0.002, +0.272] |

Switch minus specialist: Real, 2-D (56): -0.038 [-0.103, +0.023]; Real, 3-60 features (15): +0.023 [-0.114, +0.144]
