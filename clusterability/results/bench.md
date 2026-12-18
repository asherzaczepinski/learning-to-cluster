# Clusterability benchmark (n = 250 points, 100 fresh datasets per row)

## False alarms on ONE-cluster data (lower is better; a valid 5% test should stay near 5%)

| One-cluster shape | Learned test | Learned clusterer K>1 | Dip test (distances) | Dip test (PCA) | Gap statistic | GMM + BIC | Hopkins > 0.75 | Learned test (pooled cal.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [train] Gaussian blob | 0% | 0% | 0% | 0% | 0% | 0% | 9% | 10% |
| [train] Stretched blob | 4% | 1% | 0% | 0% | 0% | 0% | 77% | 25% |
| [train] Arc | 1% | 0% | 49% | 87% | 100% | 100% | 99% | 1% |
| [train] Ring | 0% | 0% | 4% | 100% | 69% | 100% | 87% | 0% |
| [train] Line | 0% | 0% | 0% | 5% | 40% | 88% | 79% | 0% |
| [train] Wave | 0% | 0% | 39% | 15% | 69% | 100% | 100% | 0% |
| [train] Spiral arm | 0% | 0% | 12% | 94% | 100% | 100% | 100% | 0% |
| [held-out] Uniform square | 87% | 65% | 0% | 5% | 17% | 94% | 13% | 100% |
| [held-out] Uniform disk | 96% | 82% | 0% | 3% | 3% | 70% | 0% | 100% |
| [held-out] Triangle outline | 100% | 95% | 37% | 16% | 30% | 100% | 100% | 100% |
| [held-out] Heavy-tailed (t) | 98% | 28% | 4% | 0% | 0% | 100% | 97% | 100% |
| [held-out] Skewed (log-normal) | 100% | 98% | 0% | 0% | 0% | 100% | 91% | 100% |
| [held-out] L-shape | 0% | 0% | 10% | 8% | 63% | 100% | 100% | 0% |
| [held-out] Cross | 100% | 100% | 0% | 0% | 0% | 100% | 100% | 100% |
| [held-out] Uneven-density arc | 99% | 94% | 88% | 7% | 100% | 100% | 100% | 100% |
| **Worst training shape** | **4%** | **1%** | **49%** | **100%** | **100%** | **100%** | **100%** | **25%** |
| **Worst held-out shape** | **100%** | **100%** | **88%** | **16%** | **100%** | **100%** | **100%** | **100%** |
| **Average, held-out shapes** | **85%** | **70%** | **17%** | **5%** | **27%** | **96%** | **75%** | **88%** |

## Detection rate on data WITH clusters (higher is better)

| Multi-cluster data | Learned test | Learned clusterer K>1 | Dip test (distances) | Dip test (PCA) | Gap statistic | GMM + BIC | Hopkins > 0.75 | Learned test (pooled cal.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 Gaussians, d=0 | 0% | 0% | 0% | 0% | 0% | 0% | 15% | 9% |
| 2 Gaussians, d=1 | 1% | 0% | 0% | 0% | 0% | 0% | 15% | 38% |
| 2 Gaussians, d=2 | 96% | 72% | 0% | 0% | 11% | 0% | 6% | 100% |
| 2 Gaussians, d=2.5 | 100% | 99% | 0% | 5% | 49% | 9% | 6% | 100% |
| 2 Gaussians, d=3 | 100% | 100% | 0% | 36% | 87% | 67% | 12% | 100% |
| 2 Gaussians, d=3.5 | 100% | 100% | 0% | 83% | 97% | 98% | 18% | 100% |
| 2 Gaussians, d=4 | 100% | 100% | 0% | 100% | 100% | 100% | 19% | 100% |
| 2 Gaussians, d=5 | 100% | 100% | 98% | 100% | 100% | 100% | 43% | 100% |
| 2 Gaussians, d=6 | 100% | 100% | 100% | 100% | 100% | 100% | 65% | 100% |
| Mixed scene, K=2..6 | 100% | 99% | 96% | 98% | 86% | 100% | 99% | 100% |
| Two moons | 100% | 97% | 34% | 76% | 25% | 100% | 76% | 100% |
| Concentric rings | 100% | 100% | 96% | 50% | 13% | 85% | 15% | 100% |
| Interlocking spirals | 100% | 100% | 97% | 75% | 61% | 100% | 100% | 100% |
| Held-out shapes, K=2..4 | 100% | 100% | 100% | 100% | 91% | 100% | 100% | 100% |
