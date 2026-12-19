| Method | Single cluster, synthetic | Single cluster, real | Several clusters: says >= 2 | Balanced |
|---|---:|---:|---:|---:|
| s1 + TTA | 92% | 32% | 100% | 81% |
| HDBSCAN (default) | 48% | 33% | 100% | 70% |
| GMM + BIC | 48% | 15% | 100% | 66% |

{'one synthetic': 120, 'one real': 60, 'many': 120}; TabClustPFN predicts K in 2..10 and Cluster-PFN/k-means/spectral/Genie need or assume K >= 2: they cannot say one.
