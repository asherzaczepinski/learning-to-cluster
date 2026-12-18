# Clusterability benchmark v2 (100 fresh datasets of 250 points per row)

## False alarms on ONE-cluster data (lower is better; target about 5%)

| One-cluster shape | Learned test v2 (rich prior) | Learned test v1 | Dip test (distances) | Dip test (PCA) | Gap statistic | GMM + BIC | Hopkins > 0.75 |
|---|---:|---:|---:|---:|---:|---:|---:|
| [v1 train] Gaussian blob | 0% | 0% | 0% | 0% | 0% | 0% | 9% |
| [v1 train] Stretched blob | 0% | 4% | 0% | 0% | 0% | 0% | 77% |
| [v1 train] Arc | 0% | 1% | 49% | 87% | 100% | 100% | 99% |
| [v1 train] Ring | 0% | 0% | 4% | 100% | 69% | 100% | 87% |
| [v1 train] Line | 0% | 0% | 0% | 5% | 40% | 88% | 79% |
| [v1 train] Wave | 0% | 0% | 39% | 15% | 69% | 100% | 100% |
| [v1 train] Spiral arm | 1% | 0% | 12% | 94% | 100% | 100% | 100% |
| [v1 held-out] Uniform square | 0% | 87% | 0% | 5% | 17% | 94% | 13% |
| [v1 held-out] Uniform disk | 0% | 96% | 0% | 3% | 3% | 70% | 0% |
| [v1 held-out] Triangle outline | 0% | 100% | 37% | 16% | 30% | 100% | 100% |
| [v1 held-out] Heavy-tailed (t) | 0% | 98% | 4% | 0% | 0% | 100% | 97% |
| [v1 held-out] Skewed (log-normal) | 0% | 100% | 0% | 0% | 0% | 100% | 91% |
| [v1 held-out] L-shape | 0% | 0% | 10% | 8% | 63% | 100% | 100% |
| [v1 held-out] Cross | 34% | 100% | 0% | 0% | 0% | 100% | 100% |
| [v1 held-out] Uneven-density arc | 95% | 99% | 88% | 7% | 100% | 100% | 100% |
| [never seen by either] Rose curve | 29% | 70% | 42% | 36% | 7% | 93% | 78% |
| [never seen by either] Sierpinski gasket | 0% | 100% | 19% | 9% | 9% | 100% | 96% |
| [never seen by either] Letter S | 96% | 100% | 5% | 99% | 30% | 100% | 100% |
| [never seen by either] Core on a plateau | 0% | 3% | 58% | 0% | 0% | 99% | 14% |
| [never seen by either] Annulus, uneven density | 0% | 46% | 100% | 72% | 100% | 100% | 70% |
| [never seen by either] Square with a hole | 39% | 100% | 0% | 46% | 47% | 100% | 2% |
| [never seen by either] Thick Swiss roll | 32% | 100% | 3% | 35% | 19% | 100% | 0% |
| [never seen by either] Zigzag | 5% | 0% | 29% | 2% | 41% | 100% | 100% |
| **Average, v1 held-out** | **16%** | **85%** | **17%** | **5%** | **27%** | **96%** | **75%** |
| **Worst, v1 held-out** | **95%** | **100%** | **88%** | **16%** | **100%** | **100%** | **100%** |
| **Average, never seen by either** | **25%** | **65%** | **32%** | **37%** | **32%** | **99%** | **57%** |
| **Worst, never seen by either** | **96%** | **100%** | **100%** | **99%** | **100%** | **100%** | **100%** |

## Detection rate on data WITH clusters (higher is better)

| Multi-cluster data | Learned test v2 (rich prior) | Learned test v1 | Dip test (distances) | Dip test (PCA) | Gap statistic | GMM + BIC | Hopkins > 0.75 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 Gaussians, d=0 | 0% | 0% | 0% | 0% | 0% | 0% | 15% |
| 2 Gaussians, d=1 | 0% | 1% | 0% | 0% | 0% | 0% | 15% |
| 2 Gaussians, d=2 | 0% | 96% | 0% | 0% | 11% | 0% | 6% |
| 2 Gaussians, d=2.5 | 7% | 100% | 0% | 5% | 49% | 9% | 6% |
| 2 Gaussians, d=3 | 79% | 100% | 0% | 36% | 87% | 67% | 12% |
| 2 Gaussians, d=3.5 | 100% | 100% | 0% | 83% | 97% | 98% | 18% |
| 2 Gaussians, d=4 | 100% | 100% | 0% | 100% | 100% | 100% | 19% |
| 2 Gaussians, d=5 | 100% | 100% | 98% | 100% | 100% | 100% | 43% |
| 2 Gaussians, d=6 | 100% | 100% | 100% | 100% | 100% | 100% | 65% |
| Mixed scene, K=2..6 | 100% | 100% | 96% | 98% | 86% | 100% | 99% |
| Two moons | 100% | 100% | 34% | 76% | 25% | 100% | 76% |
| Concentric rings | 100% | 100% | 96% | 50% | 13% | 85% | 15% |
| Interlocking spirals | 100% | 100% | 97% | 75% | 61% | 100% | 100% |
| Held-out shapes, K=2..4 | 100% | 100% | 100% | 100% | 91% | 100% | 100% |
| Never-seen shapes, K=2..4 | 100% | 100% | 100% | 100% | 93% | 100% | 99% |
