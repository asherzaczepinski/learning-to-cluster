# Definition switch: universal model fine-tuned with a gap/component switch (ckpt_conv2.pt)

## Synthetic (no regressions?)

| Group | Universal (before) | Switch = gap (0) | Switch = component (1) |
|---|---:|---:|---:|
| 2-D classics | 0.972 | 0.965 | 0.982 |
| Multi-scale | 0.965 | 0.965 | 0.962 |
| New puzzle types (2-D) | 0.958 | 0.958 | 0.959 |
| Higher dimensions (3-16) | 0.925 | 0.922 | 0.919 |
| Says 'one cluster' on single clusters | 100% | 100% | 100% |

## Real benchmarks (switch = component, fixed in advance)

| Data | Switch model | Universal | 2-D / high-D specialist | HDBSCAN | Switch minus universal [95% CI] | Switch minus HDBSCAN [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Real, 2-D (56) | 0.586 | 0.511 | 0.637 | 0.603 | +0.075 [+0.018, +0.142] | -0.017 [-0.108, +0.073] |
| Real, 3-60 features (15) | 0.562 | 0.463 | 0.541 | 0.437 | +0.100 [-0.005, +0.235] | +0.125 [-0.001, +0.241] |

Switch minus specialist: Real, 2-D (56): -0.051 [-0.115, +0.011]; Real, 3-60 features (15): +0.022 [-0.056, +0.095]
