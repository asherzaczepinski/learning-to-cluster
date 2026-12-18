# Zoom-in v2: calibration on pieces + classic-test ablation (40 fresh datasets per column, mean ARI)

Selection-bias check: on 2,328 true single-cluster pieces cut out by the clusterer, the original 'sure' threshold (1% on clean clusters) false-alarmed 5.6%; the 5% threshold 13.2%.

| Method | Multi-scale (tiny groups + big ones) | Random scenes | + noise | Moons | Rings | Spirals | Never-seen shapes | Avg | Right K (avg) | One blob says 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Zoom-in, learned test, calibrated on pieces (99%) | 0.92 | 0.96 | 0.85 | 1.00 | 0.97 | 1.00 | 0.99 | **0.95** | 84% | 100% |
| Zoom-in, learned test, calibrated on pieces (95%) | 0.91 | 0.96 | 0.85 | 0.99 | 0.97 | 1.00 | 0.96 | **0.95** | 78% | 100% |
| Zoom-in, learned test, original threshold | 0.90 | 0.96 | 0.85 | 0.99 | 0.97 | 1.00 | 0.95 | **0.94** | 77% | 100% |
| Zoom-in, Dip test, main direction | 0.88 | 0.96 | 0.85 | 0.99 | 0.97 | 1.00 | 1.00 | **0.95** | 81% | 100% |
| Zoom-in, Dip test, distances | 0.88 | 0.96 | 0.84 | 0.98 | 0.97 | 1.00 | 0.97 | **0.94** | 79% | 100% |
| Zoom-in, G-means (Anderson-Darling) | 0.90 | 0.96 | 0.85 | 0.99 | 0.97 | 1.00 | 0.80 | **0.93** | 73% | 100% |
| One pass (transformer) | 0.57 | 0.96 | 0.85 | 1.00 | 0.99 | 1.00 | 0.96 | **0.91** | 76% | 100% |
| HDBSCAN | 0.85 | 0.80 | 0.82 | 0.80 | 0.52 | 0.98 | 1.00 | **0.82** | 52% | 0% |
| Dip-test splitting with k-means (DipMeans-style) | 0.76 | 0.72 | 0.63 | 0.18 | 0.00 | 0.38 | 0.92 | **0.51** | 31% | 70% |
