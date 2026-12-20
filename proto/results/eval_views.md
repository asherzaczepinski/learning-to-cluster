# Asher's views idea, test 1 (no training): grid model on several 2-D views, DEV data with 3+ features

15 dev datasets. Mean ARI on all points (full data, capped at 50,000). Views: pca1 = top-2 principal axes;
pca = all 6 pairs of the top-4 axes; pca+rand = those + 6 random 2-D projections. Rule: how the views' pair
probabilities are combined (mean; min = split if any view splits; q25 = split if a quarter of views split).
Slices: 32 per axis, or 16 (blurrier).

| Method | mean ARI | wins vs grid (all dims) |
|---|---:|---:|
| grid (all dims) | 0.495 | 0/15 |
| s1 + TTA, 400 + NN | 0.543 | 8/15 |
| pca1 / mean / 32 | 0.289 | 2/15 |
| pca1 / mean / 16 | 0.343 | 3/15 |
| pca / mean / 32 | 0.391 | 3/15 |
| pca / mean / 16 | 0.381 | 3/15 |
| pca / min / 32 | 0.327 | 4/15 |
| pca / min / 16 | 0.331 | 3/15 |
| pca / q25 / 32 | 0.376 | 4/15 |
| pca / q25 / 16 | 0.398 | 5/15 |
| pca+rand / mean / 32 | 0.337 | 4/15 |
| pca+rand / mean / 16 | 0.387 | 4/15 |
| pca+rand / min / 32 | 0.260 | 2/15 |
| pca+rand / min / 16 | 0.237 | 2/15 |
| pca+rand / q25 / 32 | 0.364 | 4/15 |
| pca+rand / q25 / 16 | 0.350 | 4/15 |
