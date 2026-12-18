# Merge judge (learned agglomeration) vs probability averaging

Same clusterer for both (definition-switch model run 2, switch = component). Paired; bootstrap 95% CI.

| Data | Probability averaging | Merge judge | Judge minus averaging [95% CI] |
|---|---:|---:|---:|
| 2-D: scenes (25) | 0.949 | 0.943 | -0.006 [-0.023, +0.007] |
| 2-D: moons (25) | 0.999 | 0.999 | -0.000 [-0.001, +0.000] |
| 2-D: rings (25) | 0.998 | 0.991 | -0.007 [-0.021, +0.000] |
| 2-D: never-seen shapes (25) | 1.000 | 0.953 | -0.047 [-0.104, -0.008] |
| 2-D: multi-scale (25) | 0.980 | 0.968 | -0.012 [-0.022, -0.005] |
| touching shapes (25) | 0.732 | 0.565 | -0.167 [-0.233, -0.108] |
| tiny clusters (20-50) (25) | 0.988 | 0.900 | -0.088 [-0.132, -0.051] |
| overlap (25) | 0.842 | 0.777 | -0.065 [-0.101, -0.035] |
| 10-D: shapes bent in high-D (25) | 0.971 | 0.937 | -0.034 [-0.073, -0.006] |
| 10-D: hidden clusters (25) | 0.752 | 0.490 | -0.261 [-0.351, -0.172] |
| **Real, 2-D (56)** | 0.599 | 0.557 | -0.042 [-0.101, +0.018] |
| **Real, 3-60 features (15)** | 0.536 | 0.432 | -0.104 [-0.167, -0.043] |
