# Scores (model after 12,900 training steps)

Mean ARI over 50 fresh datasets per column, 250 points each. Higher is better; 1.00 is perfect.

| Method | Mixed shapes (like training) | Mixed shapes + 10% noise | Two moons | Concentric rings | Interlocking spirals | Never-seen shapes | Average |
|---|---:|---:|---:|---:|---:|---:|---:|
| Transformer (ours) | 0.95 | 0.89 | 1.00 | 0.99 | 1.00 | 0.96 | **0.97** |
| HDBSCAN | 0.79 | 0.83 | 0.77 | 0.46 | 0.94 | 0.99 | **0.80** |
| GMM + BIC | 0.58 | 0.68 | 0.23 | 0.13 | 0.25 | 0.50 | **0.40** |
| k-means + silhouette | 0.72 | 0.80 | 0.19 | 0.11 | 0.45 | 0.95 | **0.54** |
| k-means (oracle K) | 0.84 | 0.88 | 0.18 | 0.00 | 0.57 | 0.99 | **0.58** |
| Spectral (oracle K) | 0.83 | 0.70 | 0.46 | 0.45 | 0.79 | 0.95 | **0.69** |

## Did it find the right number of clusters?

Share of datasets where the method's cluster count (clusters holding at least 2% of points) matched the truth.
Oracle methods are given K, so they are left out.

| Method | Mixed shapes (like training) | Mixed shapes + 10% noise | Two moons | Concentric rings | Interlocking spirals | Never-seen shapes | Single-blob data says 1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Transformer (ours) | 72% | 62% | 100% | 96% | 100% | 88% | 100% |
| HDBSCAN | 32% | 40% | 46% | 12% | 80% | 90% | 0% |
| GMM + BIC | 12% | 16% | 0% | 6% | 0% | 2% | 36% |
| k-means + silhouette | 30% | 40% | 22% | 10% | 24% | 80% | n/a (min K=2) |

## Speed

Average time per dataset on this Mac (the model runs on the M4 GPU).

- Transformer (ours): 18 ms
- HDBSCAN: 3 ms
- GMM + BIC: 267 ms
- k-means + silhouette: 85 ms
- k-means (oracle K): 5 ms
- Spectral (oracle K): 8 ms
