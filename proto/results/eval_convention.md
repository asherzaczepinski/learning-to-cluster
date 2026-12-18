# Definition switch: universal model fine-tuned with a gap/component switch

## Synthetic (no regressions?)

| Group | Universal (before) | Switch = gap (0) | Switch = component (1) |
|---|---:|---:|---:|
| 2-D classics | 0.972 | 0.974 | 0.978 |
| Multi-scale | 0.965 | 0.964 | 0.964 |
| New puzzle types (2-D) | 0.958 | 0.957 | 0.958 |
| Higher dimensions (3-16) | 0.925 | 0.923 | 0.922 |
| Says 'one cluster' on single clusters | 100% | 100% | 100% |

## Real benchmarks (switch = component, fixed in advance)

| Data | Switch model | Universal | 2-D / high-D specialist | HDBSCAN | Switch minus universal [95% CI] | Switch minus HDBSCAN [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| Real, 2-D (56) | 0.588 | 0.511 | 0.637 | 0.603 | +0.077 [+0.022, +0.142] | -0.015 [-0.103, +0.071] |
| Real, 3-60 features (12) | 0.434 | 0.463 | 0.541 | 0.437 | -0.029 [-0.090, +0.029] | -0.003 [-0.202, +0.159] |

Switch minus specialist: Real, 2-D (56): -0.049 [-0.114, +0.016]; Real, 3-60 features (12): -0.107 [-0.271, +0.043]
