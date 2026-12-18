# Merge judge (learned agglomeration) vs probability averaging

Same clusterer for both (definition-switch model run 2, switch = component). Paired; bootstrap 95% CI.

| Data | Probability averaging | Merge judge | Judge minus averaging [95% CI] |
|---|---:|---:|---:|
| 2-D: scenes (25) | 0.949 | 0.933 | -0.015 [-0.037, +0.000] |
| 2-D: moons (25) | 0.999 | 0.999 | -0.000 [-0.001, +0.000] |
| 2-D: rings (25) | 0.998 | 0.991 | -0.007 [-0.021, +0.000] |
| 2-D: never-seen shapes (25) | 1.000 | 0.945 | -0.055 [-0.113, -0.013] |
| 2-D: multi-scale (25) | 0.980 | 0.968 | -0.013 [-0.022, -0.005] |
| touching shapes (25) | 0.732 | 0.606 | -0.126 [-0.189, -0.067] |
| tiny clusters (20-50) (25) | 0.988 | 0.915 | -0.074 [-0.119, -0.036] |
| overlap (25) | 0.842 | 0.783 | -0.060 [-0.084, -0.037] |
| 10-D: shapes bent in high-D (25) | 0.971 | 0.945 | -0.026 [-0.059, -0.004] |
| 10-D: hidden clusters (25) | 0.752 | 0.472 | -0.279 [-0.375, -0.185] |
| **Real, 2-D (56)** | 0.599 | 0.576 | -0.023 [-0.081, +0.036] |
| **Real, 3-60 features (15)** | 0.536 | 0.452 | -0.084 [-0.144, -0.034] |
