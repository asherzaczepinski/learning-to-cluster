# Asher's per-feature idea, quick test (no training): DEV data, all points

Transform (raw / PCA whitened / ICA), then cut each axis's smoothed histogram at valleys deeper than the given
ratio of the lower neighbouring peak; a point's code = its bump on every axis; codes with >= 1% of points are
clusters, the rest join the nearest big-code point. Dev score = mean of the 2-D and higher-D averages.

| Method | Dev score | 2-D | higher-D |
|---|---:|---:|---:|
| grid (all dims) | 0.575 | 0.655 | 0.495 |
| s1 + TTA, 400 + NN | 0.573 | 0.602 | 0.543 |
| HDBSCAN | 0.580 | 0.703 | 0.457 |
| raw / valley 0.5 / smooth 3 | 0.264 | 0.312 | 0.216 |
| raw / valley 0.5 / smooth 6 | 0.243 | 0.314 | 0.172 |
| raw / valley 0.75 / smooth 3 | 0.290 | 0.362 | 0.218 |
| raw / valley 0.75 / smooth 6 | 0.320 | 0.387 | 0.252 |
| pca / valley 0.5 / smooth 3 | 0.268 | 0.342 | 0.194 |
| pca / valley 0.5 / smooth 6 | 0.230 | 0.279 | 0.181 |
| pca / valley 0.75 / smooth 3 | 0.281 | 0.374 | 0.188 |
| pca / valley 0.75 / smooth 6 | 0.347 | 0.412 | 0.282 |
| ica / valley 0.5 / smooth 3 | 0.273 | 0.354 | 0.192 |
| ica / valley 0.5 / smooth 6 | 0.269 | 0.332 | 0.206 |
| ica / valley 0.75 / smooth 3 | 0.290 | 0.399 | 0.180 |
| ica / valley 0.75 / smooth 6 | 0.359 | 0.471 | 0.247 |
