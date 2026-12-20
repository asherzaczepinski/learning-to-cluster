# Asher's every-pair idea, quick test (no training): s1 in every 2-D feature pair, DEV data with 3+ features

15 datasets, 3 samples of 400 points each, nearest neighbour for the rest. k = number of features.

| Rule | mean ARI | wins vs s1 all-at-once |
|---|---:|---:|
| s1, all features at once | 0.525 | 0/15 |
| all pairs | 0.419 | 4/15 |
| top-k | 0.504 | 6/15 |
| weighted | 0.510 | 7/15 |
| top-k + s1 | 0.571 | 5/15 |
