# Definition switch: universal model fine-tuned with a gap/component switch (ckpt_conv_s1.pt)

## Synthetic (no regressions?)

| Group | Universal (before) | Switch = gap (0) | Switch = component (1) |
|---|---:|---:|---:|
| 2-D classics | 0.972 | 0.967 | 0.974 |
| Multi-scale | 0.965 | 0.959 | 0.961 |
| New puzzle types (2-D) | 0.958 | 0.954 | 0.946 |
| Higher dimensions (3-16) | 0.925 | 0.919 | 0.920 |
| Says 'one cluster' on single clusters | 100% | 100% | 100% |

## Real benchmarks (switch = component, fixed in advance)

| Data | Switch model | Universal | 2-D / high-D specialist | HDBSCAN | Switch minus universal [95% CI] | Switch minus HDBSCAN [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Real, 2-D (56) | 0.599 | 0.511 | 0.637 | 0.603 | +0.088 [+0.031, +0.155] | -0.005 [-0.097, +0.088] |
| Real, 3-60 features (15) | 0.536 | 0.427 | 0.510 | 0.400 | +0.109 [+0.004, +0.241] | +0.136 [-0.014, +0.271] |

Switch minus specialist: Real, 2-D (56): -0.038 [-0.105, +0.028]; Real, 3-60 features (15): +0.025 [-0.061, +0.110]
