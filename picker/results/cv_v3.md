# Picker v3 (Asher's weighting + GMM default) vs v2: leave-family-out CV, same problems and folds

Weights by kind {'real-whole': 1.0, 'real-subset': 1.0, 'dev-whole': 1.0, 'dev-subset': 1.0, 'synthetic': 0.5, 'pool': 0.25}; margin 0.05 (fixed before the run). Whole real sets: 50.

| Version | whole real | vs GMM [95% CI] | vs v2 [95% CI] | worst loss to GMM | shapes | GMM picked |
|---|---:|---:|---:|---:|---:|---:|
| v2 | 0.410 | +0.053 [+0.020, +0.086] | +0.000 [+0.000, +0.000] | -0.392 | 0.917 | 22% |
| v3a weights | 0.405 | +0.048 [+0.015, +0.081] | -0.005 [-0.015, +0.004] | -0.392 | 0.916 | 22% |
| v3b GMM default | 0.398 | +0.041 [+0.012, +0.068] | -0.012 [-0.024, -0.002] | -0.392 | 0.915 | 52% |
| v3 both | 0.405 | +0.048 [+0.016, +0.081] | -0.005 [-0.016, +0.005] | -0.392 | 0.915 | 51% |
| (v3 both, margin 0.02) | 0.408 | +0.051 [+0.017, +0.084] | -0.002 [-0.013, +0.007] | -0.392 | 0.916 | 35% |
| (v3 both, margin 0.1) | 0.392 | +0.035 [+0.003, +0.066] | -0.018 [-0.031, -0.007] | -0.392 | 0.911 | 67% |

GMM + BIC alone: whole real 0.357.

**Adoption rule (fixed before the run): v3 ('both') replaces v2 for the NEXT test only if it passes the gate and beats v2 on whole real sets: v2.** Test 8 uses v2 regardless (frozen).
