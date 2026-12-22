# Picker v11: arms on the same leave-family-out folds (plan, gate: picker11/PLAN.md)

1458 practice problems (0 from test 10's spent sets), 585 families; whole real sets scored: 106 (0 of them test 10's).

| Arm | whole real | vs R0 (v5) [95% CI] | vs LEIDEN alone [95% CI] | worst loss to LEIDEN | test-10 sets only | shapes |
|---|---:|---:|---:|---:|---:|---:|
| R0 v5 (pairwise + vote) | 0.421 | +0.000 [+0.000, +0.000] | +0.034 [+0.009, +0.064] | -0.330 | nan | 0.903 |
| A1 cautious pairwise + vote | 0.425 | +0.004 [-0.004, +0.013] | +0.038 [+0.016, +0.066] | -0.170 | nan | 0.902 |
| A2 Leiden unless surely better + vote | 0.407 | -0.014 [-0.037, +0.003] | +0.020 [+0.004, +0.041] | -0.124 | nan | 0.896 |
| B attention + bad heads + vote | 0.407 | -0.013 [-0.028, +0.001] | +0.021 [-0.006, +0.051] | -0.287 | nan | 0.732 |
| B- attention, no bad heads + vote | 0.411 | -0.010 [-0.025, +0.004] | +0.024 [-0.002, +0.055] | -0.287 | nan | 0.792 |

LEIDEN alone 0.387 (test-10 sets nan); GMM 0.347; perfect pick 0.491.

Best arm: A1 cautious pairwise + vote. Rule (fixed before the run): interval vs R0 above 0, interval vs LEIDEN above 0, shapes not more than 0.01 below R0 -> **v5 (keep)**. B- is a descriptive check of the bad heads, never chosen.

How often each arm picks LEIDEN on whole real sets: R0 51%, A1 66%, A2 90%, B 36%, B- 42%
