# Router vs picking one algorithm (60 fresh datasets per column, 200 points, mean ARI)

| Method | Hard mixed (touching blobs + moons) | Mixed-type scenes | Random scenes | + noise | Moons | Rings | Spirals | Never-seen shapes | Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Router v2 (smooth, hard-scene training) | 0.93 | 0.89 | 0.86 | 0.79 | 0.80 | 0.49 | 0.99 | 0.93 | **0.83** |
| Global router v2 | 0.79 | 0.83 | 0.83 | 0.76 | 0.70 | 0.42 | 0.96 | 0.92 | **0.78** |
| Router (classic experts only) | 0.82 | 0.89 | 0.86 | 0.78 | 0.83 | 0.49 | 0.99 | 0.92 | **0.82** |
| Global router (one trust vector per dataset) | 0.76 | 0.82 | 0.85 | 0.77 | 0.68 | 0.41 | 0.97 | 0.91 | **0.77** |
| Best single algorithm (oracle) | 0.80 | 0.88 | 0.88 | 0.84 | 0.78 | 0.50 | 0.98 | 1.00 | **0.83** |
| LWCA 2018 (given true K) | 0.76 | 0.76 | 0.93 | 0.90 | 0.60 | 0.03 | 0.88 | 0.97 | **0.73** |
| Equal-weight blend (given true K) | 0.75 | 0.75 | 0.92 | 0.89 | 0.54 | 0.05 | 0.88 | 0.99 | **0.72** |
| End-to-end transformer | 0.83 | 0.86 | 0.96 | 0.85 | 1.00 | 0.99 | 1.00 | 0.93 | **0.93** |
| k-means K=2 | 0.31 | 0.42 | 0.52 | 0.49 | 0.17 | 0.00 | 0.57 | 0.64 | **0.39** |
| k-means K=3 | 0.62 | 0.67 | 0.62 | 0.56 | 0.19 | 0.01 | 0.47 | 0.73 | **0.48** |
| k-means K=4 | 0.70 | 0.72 | 0.63 | 0.55 | 0.20 | 0.02 | 0.43 | 0.74 | **0.50** |
| k-means K=5 | 0.71 | 0.72 | 0.63 | 0.57 | 0.23 | 0.04 | 0.38 | 0.65 | **0.49** |
| k-means K=6 | 0.73 | 0.67 | 0.58 | 0.55 | 0.22 | 0.07 | 0.35 | 0.55 | **0.47** |
| k-means K=8 | 0.72 | 0.59 | 0.50 | 0.49 | 0.18 | 0.11 | 0.29 | 0.43 | **0.41** |
| HDBSCAN fine | 0.76 | 0.81 | 0.78 | 0.72 | 0.62 | 0.34 | 0.86 | 0.95 | **0.73** |
| HDBSCAN coarse | 0.60 | 0.81 | 0.75 | 0.67 | 0.39 | 0.13 | 0.91 | 0.90 | **0.64** |
| Spectral K=2 | 0.28 | 0.33 | 0.47 | 0.39 | 0.43 | 0.18 | 0.76 | 0.56 | **0.42** |
| Spectral K=3 | 0.56 | 0.60 | 0.57 | 0.50 | 0.40 | 0.14 | 0.62 | 0.71 | **0.51** |
| Spectral K=4 | 0.71 | 0.69 | 0.60 | 0.50 | 0.30 | 0.15 | 0.49 | 0.71 | **0.52** |

## Which algorithms the router leans on (average trust per point)

| Expert | Hard mixed (touching blobs + moons) | Mixed-type scenes | Random scenes | + noise | Moons | Rings | Spirals | Never-seen shapes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| k-means K=2 | 0% | 0% | 5% | 10% | 16% | 14% | 3% | 2% |
| k-means K=3 | 0% | 0% | 0% | 1% | 0% | 2% | 0% | 1% |
| k-means K=4 | 0% | 0% | 0% | 1% | 0% | 0% | 0% | 1% |
| k-means K=5 | 2% | 2% | 2% | 2% | 0% | 1% | 0% | 2% |
| k-means K=6 | 13% | 8% | 5% | 5% | 0% | 1% | 0% | 6% |
| k-means K=8 | 22% | 10% | 6% | 11% | 0% | 2% | 0% | 8% |
| HDBSCAN fine | 14% | 9% | 15% | 23% | 29% | 35% | 12% | 16% |
| HDBSCAN coarse | 35% | 64% | 52% | 34% | 9% | 7% | 63% | 54% |
| Spectral K=2 | 0% | 0% | 4% | 5% | 30% | 27% | 9% | 1% |
| Spectral K=3 | 0% | 0% | 4% | 4% | 7% | 4% | 2% | 2% |
| Spectral K=4 | 14% | 6% | 6% | 4% | 9% | 8% | 9% | 8% |
