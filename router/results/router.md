# Router vs picking one algorithm (60 fresh datasets per column, 200 points, mean ARI)

| Method | Mixed-type scenes | Random scenes | + noise | Moons | Rings | Spirals | Never-seen shapes | Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Router (classic experts only) | 0.88 | 0.86 | 0.86 | 0.84 | 0.53 | 0.98 | 0.91 | **0.84** |
| Global router (one trust vector per dataset) | 0.84 | 0.84 | 0.85 | 0.72 | 0.45 | 0.97 | 0.93 | **0.80** |
| Best single algorithm (oracle) | 0.87 | 0.89 | 0.88 | 0.84 | 0.52 | 0.99 | 1.00 | **0.86** |
| LWCA 2018 (given true K) | 0.77 | 0.89 | 0.93 | 0.65 | 0.07 | 0.89 | 0.99 | **0.74** |
| Equal-weight blend (given true K) | 0.77 | 0.90 | 0.93 | 0.58 | 0.11 | 0.84 | 1.00 | **0.73** |
| End-to-end transformer | 0.87 | 0.93 | 0.91 | 1.00 | 0.99 | 1.00 | 0.98 | **0.95** |
| k-means K=2 | 0.42 | 0.53 | 0.54 | 0.17 | 0.00 | 0.49 | 0.62 | **0.40** |
| k-means K=3 | 0.66 | 0.65 | 0.63 | 0.19 | 0.01 | 0.47 | 0.83 | **0.49** |
| k-means K=4 | 0.75 | 0.63 | 0.68 | 0.22 | 0.03 | 0.42 | 0.78 | **0.50** |
| k-means K=5 | 0.75 | 0.63 | 0.65 | 0.23 | 0.06 | 0.37 | 0.71 | **0.48** |
| k-means K=6 | 0.68 | 0.62 | 0.61 | 0.22 | 0.08 | 0.34 | 0.59 | **0.45** |
| k-means K=8 | 0.60 | 0.51 | 0.55 | 0.18 | 0.11 | 0.27 | 0.46 | **0.38** |
| HDBSCAN fine | 0.78 | 0.75 | 0.80 | 0.63 | 0.31 | 0.90 | 0.90 | **0.73** |
| HDBSCAN coarse | 0.83 | 0.77 | 0.77 | 0.42 | 0.18 | 0.83 | 0.96 | **0.68** |
| Spectral K=2 | 0.31 | 0.47 | 0.44 | 0.56 | 0.28 | 0.64 | 0.58 | **0.47** |
| Spectral K=3 | 0.60 | 0.61 | 0.54 | 0.44 | 0.20 | 0.62 | 0.77 | **0.54** |
| Spectral K=4 | 0.70 | 0.63 | 0.60 | 0.33 | 0.21 | 0.47 | 0.80 | **0.53** |

## Which algorithms the router leans on (average trust per point)

| Expert | Mixed-type scenes | Random scenes | + noise | Moons | Rings | Spirals | Never-seen shapes |
|---|---:|---:|---:|---:|---:|---:|---:|
| k-means K=2 | 0% | 7% | 7% | 39% | 12% | 15% | 1% |
| k-means K=3 | 0% | 1% | 1% | 0% | 2% | 0% | 1% |
| k-means K=4 | 0% | 1% | 1% | 0% | 0% | 0% | 2% |
| k-means K=5 | 2% | 2% | 2% | 0% | 1% | 0% | 3% |
| k-means K=6 | 8% | 6% | 5% | 0% | 1% | 0% | 7% |
| k-means K=8 | 10% | 6% | 10% | 0% | 1% | 1% | 8% |
| HDBSCAN fine | 11% | 15% | 17% | 14% | 26% | 14% | 13% |
| HDBSCAN coarse | 64% | 49% | 47% | 5% | 6% | 44% | 52% |
| Spectral K=2 | 0% | 4% | 3% | 19% | 36% | 7% | 1% |
| Spectral K=3 | 1% | 4% | 4% | 11% | 6% | 10% | 5% |
| Spectral K=4 | 4% | 5% | 4% | 11% | 9% | 8% | 9% |
