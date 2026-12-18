# Zoom-in clustering (40 fresh datasets per column, 300 points, mean ARI)

| Method | Multi-scale (tiny groups + big ones) | Random scenes | + noise | Moons | Rings | Spirals | Never-seen shapes | Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zoom-in (split + merge) | 0.96 | 0.94 | 0.91 | 0.99 | 0.97 | 1.00 | 0.97 | **0.96** |
| Zoom-in (split only) | 0.95 | 0.94 | 0.91 | 1.00 | 0.99 | 1.00 | 0.94 | **0.96** |
| One pass (transformer) | 0.61 | 0.93 | 0.91 | 1.00 | 0.99 | 1.00 | 0.97 | **0.92** |
| HDBSCAN | 0.89 | 0.81 | 0.89 | 0.76 | 0.51 | 0.96 | 1.00 | **0.83** |
| Dip-test splitting (DipMeans-style) | 0.83 | 0.68 | 0.76 | 0.18 | 0.00 | 0.36 | 0.97 | **0.54** |
| k-means (given true K) | 0.46 | 0.85 | 0.87 | 0.18 | 0.00 | 0.55 | 1.00 | **0.56** |

## Right number of clusters

| Method | Multi-scale (tiny groups + big ones) | Random scenes | + noise | Moons | Rings | Spirals | Never-seen shapes | One blob says 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Zoom-in (split + merge) | 68% | 52% | 62% | 100% | 92% | 92% | 70% | 100% |
| Zoom-in (split only) | 70% | 57% | 57% | 100% | 98% | 92% | 68% | 100% |
| One pass (transformer) | 2% | 57% | 65% | 100% | 98% | 100% | 92% | 100% |
| HDBSCAN | 38% | 38% | 55% | 35% | 18% | 82% | 95% | 0% |
| Dip-test splitting (DipMeans-style) | 30% | 10% | 30% | 42% | 22% | 18% | 75% | 50% |

## Time per dataset

- Zoom-in (split + merge): 57 ms
- Zoom-in (split only): 27 ms
- One pass (transformer): 10 ms
- HDBSCAN: 1 ms
- Dip-test splitting (DipMeans-style): 3 ms
- k-means (given true K): 1 ms
