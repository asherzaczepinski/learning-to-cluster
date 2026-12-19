# Final pre-registered results

Model and tests fixed in PREREGISTRATION.md before any run on this data.
ARI, mean over 3 subsamples then datasets; paired bootstrap 95% CI over datasets.

### POOLED REAL (primary) (47 datasets)

| Method | Mean ARI |
|---|---:|
| k-means (given K) | 0.576 |
| adapt + TTA (given K) | 0.509 |
| A/B density + TTA (given K) | 0.508 |
| Genie (given K) | 0.506 |
| HDBSCAN, best settings per dataset (oracle upper bound) | 0.496 |
| Spectral (given K) | 0.484 |
| s1 (given K) | 0.476 |
| **s1 + TTA (given K)** | 0.459 |
| TabClustPFN given K | 0.457 |
| GMM + BIC | 0.426 |
| **s1 + TTA (auto K)** | 0.416 |
| TabClustPFN auto K | 0.415 |
| A/B density + TTA (auto K) | 0.400 |
| TabClustPFN auto K, no re-norm | 0.396 |
| s1 (auto K) | 0.394 |
| Cluster-PFN given K (hard) | 0.357 |
| adapt + TTA (auto K) | 0.356 |
| HDBSCAN (default, min_cluster_size=10) | 0.331 |
| Cluster-PFN auto K (hard) | 0.315 |
| Cluster-PFN auto K (easy) | 0.302 |
| Cluster-PFN given K (easy) | 0.300 |

| Comparison | Difference [95% CI] | Verdict |
|---|---:|---|
| H1: s1 + TTA (auto K) minus HDBSCAN (default, min_cluster_size=10) | +0.084 [+0.010, +0.162] | **better** |
| H3: s1 + TTA (auto K) minus Cluster-PFN auto K (hard) | +0.101 [+0.011, +0.188] | **better** |
| H4a: s1 + TTA (given K) minus Spectral (given K) | -0.025 [-0.111, +0.063] | no significant difference |
| H4b: s1 + TTA (given K) minus Genie (given K) | -0.046 [-0.113, +0.020] | no significant difference |

### TabClustPFN's own benchmark, clean subset (24 datasets)

| Method | Mean ARI |
|---|---:|
| k-means (given K) | 0.514 |
| TabClustPFN given K | 0.398 |
| TabClustPFN auto K, no re-norm | 0.380 |
| TabClustPFN auto K | 0.346 |
| A/B density + TTA (given K) | 0.344 |
| adapt + TTA (given K) | 0.344 |
| Spectral (given K) | 0.336 |
| Genie (given K) | 0.325 |
| HDBSCAN, best settings per dataset (oracle upper bound) | 0.318 |
| GMM + BIC | 0.303 |
| s1 (given K) | 0.303 |
| Cluster-PFN given K (hard) | 0.267 |
| **s1 + TTA (given K)** | 0.262 |
| A/B density + TTA (auto K) | 0.253 |
| s1 (auto K) | 0.248 |
| **s1 + TTA (auto K)** | 0.233 |
| adapt + TTA (auto K) | 0.222 |
| Cluster-PFN auto K (hard) | 0.218 |
| Cluster-PFN auto K (easy) | 0.200 |
| Cluster-PFN given K (easy) | 0.193 |
| HDBSCAN (default, min_cluster_size=10) | 0.163 |

| Comparison | Difference [95% CI] | Verdict |
|---|---:|---|
| H2: s1 + TTA (auto K) minus TabClustPFN auto K | -0.113 [-0.225, +0.010] | no significant difference |

### Pooled real, 2-D only (secondary) (15 datasets)

| Method | Mean ARI |
|---|---:|
| adapt + TTA (given K) | 0.886 |
| **s1 + TTA (given K)** | 0.878 |
| A/B density + TTA (given K) | 0.873 |
| s1 (given K) | 0.871 |
| HDBSCAN, best settings per dataset (oracle upper bound) | 0.843 |
| Genie (given K) | 0.798 |
| k-means (given K) | 0.718 |
| Spectral (given K) | 0.718 |
| **s1 + TTA (auto K)** | 0.715 |
| s1 (auto K) | 0.706 |
| A/B density + TTA (auto K) | 0.695 |
| adapt + TTA (auto K) | 0.679 |
| HDBSCAN (default, min_cluster_size=10) | 0.679 |
| GMM + BIC | 0.583 |
| Cluster-PFN given K (hard) | 0.568 |
| TabClustPFN given K | 0.555 |
| TabClustPFN auto K | 0.549 |
| Cluster-PFN given K (easy) | 0.517 |
| Cluster-PFN auto K (hard) | 0.507 |
| Cluster-PFN auto K (easy) | 0.494 |
| TabClustPFN auto K, no re-norm | 0.419 |

| Comparison | Difference [95% CI] | Verdict |
|---|---:|---|
| vs HDBSCAN: s1 + TTA (auto K) minus HDBSCAN (default, min_cluster_size=10) | +0.036 [-0.074, +0.177] | no significant difference |

### Pooled real, 3+ features (secondary) (32 datasets)

| Method | Mean ARI |
|---|---:|
| k-means (given K) | 0.510 |
| TabClustPFN given K | 0.411 |
| TabClustPFN auto K, no re-norm | 0.384 |
| Spectral (given K) | 0.374 |
| Genie (given K) | 0.369 |
| TabClustPFN auto K | 0.353 |
| GMM + BIC | 0.352 |
| A/B density + TTA (given K) | 0.336 |
| HDBSCAN, best settings per dataset (oracle upper bound) | 0.333 |
| adapt + TTA (given K) | 0.332 |
| s1 (given K) | 0.291 |
| **s1 + TTA (auto K)** | 0.276 |
| **s1 + TTA (given K)** | 0.263 |
| A/B density + TTA (auto K) | 0.261 |
| Cluster-PFN given K (hard) | 0.258 |
| s1 (auto K) | 0.248 |
| Cluster-PFN auto K (hard) | 0.224 |
| Cluster-PFN auto K (easy) | 0.212 |
| adapt + TTA (auto K) | 0.205 |
| Cluster-PFN given K (easy) | 0.198 |
| HDBSCAN (default, min_cluster_size=10) | 0.168 |

| Comparison | Difference [95% CI] | Verdict |
|---|---:|---|
| vs HDBSCAN: s1 + TTA (auto K) minus HDBSCAN (default, min_cluster_size=10) | +0.107 [+0.014, +0.209] | **better** |

### real_untouched_gagolewski (secondary) (20 datasets)

| Method | Mean ARI |
|---|---:|
| adapt + TTA (given K) | 0.712 |
| Genie (given K) | 0.705 |
| A/B density + TTA (given K) | 0.703 |
| **s1 + TTA (given K)** | 0.700 |
| s1 (given K) | 0.696 |
| HDBSCAN, best settings per dataset (oracle upper bound) | 0.684 |
| Spectral (given K) | 0.648 |
| k-means (given K) | 0.647 |
| **s1 + TTA (auto K)** | 0.598 |
| s1 (auto K) | 0.569 |
| A/B density + TTA (auto K) | 0.556 |
| adapt + TTA (auto K) | 0.545 |
| HDBSCAN (default, min_cluster_size=10) | 0.539 |
| GMM + BIC | 0.525 |
| TabClustPFN given K | 0.501 |
| TabClustPFN auto K | 0.473 |
| Cluster-PFN given K (hard) | 0.471 |
| Cluster-PFN given K (easy) | 0.422 |
| Cluster-PFN auto K (hard) | 0.422 |
| Cluster-PFN auto K (easy) | 0.406 |
| TabClustPFN auto K, no re-norm | 0.374 |

| Comparison | Difference [95% CI] | Verdict |
|---|---:|---|
| vs HDBSCAN: s1 + TTA (auto K) minus HDBSCAN (default, min_cluster_size=10) | +0.058 [-0.045, +0.183] | no significant difference |

### clusterpfn (secondary) (4 datasets)

| Method | Mean ARI |
|---|---:|
| GMM + BIC | 0.695 |
| TabClustPFN auto K, no re-norm | 0.659 |
| HDBSCAN, best settings per dataset (oracle upper bound) | 0.639 |
| **s1 + TTA (auto K)** | 0.635 |
| TabClustPFN given K | 0.631 |
| Genie (given K) | 0.629 |
| k-means (given K) | 0.606 |
| TabClustPFN auto K | 0.604 |
| Spectral (given K) | 0.537 |
| A/B density + TTA (auto K) | 0.536 |
| A/B density + TTA (given K) | 0.523 |
| adapt + TTA (given K) | 0.499 |
| **s1 + TTA (given K)** | 0.468 |
| Cluster-PFN auto K (easy) | 0.452 |
| s1 (given K) | 0.441 |
| s1 (auto K) | 0.437 |
| Cluster-PFN auto K (hard) | 0.420 |
| Cluster-PFN given K (hard) | 0.377 |
| Cluster-PFN given K (easy) | 0.365 |
| HDBSCAN (default, min_cluster_size=10) | 0.353 |
| adapt + TTA (auto K) | 0.264 |

| Comparison | Difference [95% CI] | Verdict |
|---|---:|---|
| vs HDBSCAN: s1 + TTA (auto K) minus HDBSCAN (default, min_cluster_size=10) | +0.282 [+0.062, +0.562] | **better** |

### g2mg (secondary) (72 datasets)

| Method | Mean ARI |
|---|---:|
| k-means (given K) | 0.667 |
| Spectral (given K) | 0.602 |
| TabClustPFN given K | 0.588 |
| TabClustPFN auto K, no re-norm | 0.586 |
| TabClustPFN auto K | 0.568 |
| A/B density + TTA (given K) | 0.449 |
| adapt + TTA (given K) | 0.433 |
| Genie (given K) | 0.418 |
| Cluster-PFN given K (hard) | 0.401 |
| **s1 + TTA (given K)** | 0.382 |
| s1 (given K) | 0.373 |
| Cluster-PFN auto K (hard) | 0.366 |
| A/B density + TTA (auto K) | 0.358 |
| adapt + TTA (auto K) | 0.354 |
| Cluster-PFN given K (easy) | 0.344 |
| Cluster-PFN auto K (easy) | 0.330 |
| s1 (auto K) | 0.305 |
| **s1 + TTA (auto K)** | 0.305 |
| HDBSCAN, best settings per dataset (oracle upper bound) | 0.286 |
| GMM + BIC | 0.269 |
| HDBSCAN (default, min_cluster_size=10) | 0.200 |

| Comparison | Difference [95% CI] | Verdict |
|---|---:|---|
| vs HDBSCAN: s1 + TTA (auto K) minus HDBSCAN (default, min_cluster_size=10) | +0.105 [+0.049, +0.165] | **better** |

### h2mg (secondary) (72 datasets)

| Method | Mean ARI |
|---|---:|
| Spectral (given K) | 0.585 |
| k-means (given K) | 0.562 |
| Genie (given K) | 0.480 |
| HDBSCAN, best settings per dataset (oracle upper bound) | 0.304 |
| adapt + TTA (given K) | 0.288 |
| A/B density + TTA (given K) | 0.284 |
| **s1 + TTA (given K)** | 0.271 |
| TabClustPFN auto K, no re-norm | 0.265 |
| s1 (given K) | 0.254 |
| TabClustPFN auto K | 0.229 |
| TabClustPFN given K | 0.225 |
| HDBSCAN (default, min_cluster_size=10) | 0.213 |
| GMM + BIC | 0.193 |
| A/B density + TTA (auto K) | 0.191 |
| Cluster-PFN auto K (easy) | 0.180 |
| adapt + TTA (auto K) | 0.176 |
| Cluster-PFN auto K (hard) | 0.169 |
| Cluster-PFN given K (easy) | 0.164 |
| **s1 + TTA (auto K)** | 0.157 |
| s1 (auto K) | 0.151 |
| Cluster-PFN given K (hard) | 0.135 |

| Comparison | Difference [95% CI] | Verdict |
|---|---:|---|
| vs HDBSCAN: s1 + TTA (auto K) minus HDBSCAN (default, min_cluster_size=10) | -0.056 [-0.104, -0.000] | worse |

### One-cluster capability test

| Method | Single cluster, synthetic | Single cluster, real | Several clusters: says >= 2 | Balanced |
|---|---:|---:|---:|---:|
| s1 + TTA | 92% | 32% | 100% | 81% |
| HDBSCAN (default) | 48% | 33% | 100% | 70% |
| GMM + BIC | 48% | 15% | 100% | 66% |

{'one synthetic': 120, 'one real': 60, 'many': 120}; TabClustPFN predicts K in 2..10 and Cluster-PFN/k-means/spectral/Genie need or assume K >= 2: they cannot say one.


### Per-dataset (pooled real): primary vs HDBSCAN

| Dataset | s1 + TTA | HDBSCAN |
|---|---:|---:|
| clusterpfn: gls1 (3-D) | 0.688 | 0.707 |
| clusterpfn: gls2 (5-D) | 0.594 | 0.451 |
| clusterpfn: gls3 (5-D) | 0.701 | 0.000 |
| clusterpfn: rna (16-D) | 0.556 | 0.253 |
| real_untouched_gagolewski: cdc/DS1 (2-D) | 1.000 | 0.972 |
| real_untouched_gagolewski: cdc/DS10 (2-D) | 0.977 | 0.982 |
| real_untouched_gagolewski: cdc/DS11 (2-D) | 0.746 | 0.964 |
| real_untouched_gagolewski: cdc/DS12 (2-D) | 0.980 | 0.979 |
| real_untouched_gagolewski: cdc/DS13 (2-D) | 0.976 | 0.983 |
| real_untouched_gagolewski: cdc/DS15 (2-D) | 1.000 | 0.196 |
| real_untouched_gagolewski: cdc/DS16 (2-D) | 0.699 | 0.792 |
| real_untouched_gagolewski: cdc/DS17 (2-D) | 1.000 | 0.965 |
| real_untouched_gagolewski: cdc/DS4 (2-D) | 0.994 | 0.975 |
| real_untouched_gagolewski: cdc/DS6 (2-D) | 0.998 | 0.994 |
| real_untouched_gagolewski: cdc/DS7 (2-D) | 0.987 | 0.588 |
| real_untouched_gagolewski: cdc/DS8 (2-D) | 0.287 | 0.617 |
| real_untouched_gagolewski: mnist/digits10k (16-D) | 0.031 | 0.031 |
| real_untouched_gagolewski: mnist/digits70k (16-D) | 0.026 | 0.000 |
| real_untouched_gagolewski: other/iris (4-D) | 0.552 | 0.539 |
| real_untouched_gagolewski: other/iris5 (4-D) | 0.630 | 0.000 |
| real_untouched_gagolewski: sipu/birch1 (2-D) | 0.000 | 0.024 |
| real_untouched_gagolewski: sipu/birch2 (2-D) | 0.026 | 0.093 |
| real_untouched_gagolewski: sipu/worms_2 (2-D) | 0.048 | 0.058 |
| real_untouched_gagolewski: sipu/worms_64 (16-D) | 0.001 | 0.038 |
| tabclustpfn_clean: breast (9-D) | 0.166 | -0.054 |
| tabclustpfn_clean: dermatology (16-D) | 0.773 | 0.262 |
| tabclustpfn_clean: haberman (14-D) | -0.020 | 0.002 |
| tabclustpfn_clean: heart (13-D) | 0.122 | 0.092 |
| tabclustpfn_clean: openml-1495 (16-D) | 0.968 | 0.209 |
| tabclustpfn_clean: openml-40705 (16-D) | 0.182 | 0.172 |
| tabclustpfn_clean: openml-40981 (16-D) | 0.004 | -0.005 |
| tabclustpfn_clean: openml-42585 (11-D) | 0.284 | 0.283 |
| tabclustpfn_clean: openml-481 (14-D) | 0.001 | 0.071 |
| tabclustpfn_clean: openml-51 (16-D) | 0.007 | 0.063 |
| tabclustpfn_clean: openml-53 (13-D) | 0.005 | 0.070 |
| tabclustpfn_clean: openml-721 (10-D) | 0.000 | 0.000 |
| tabclustpfn_clean: openml-733 (6-D) | 0.000 | 0.341 |
| tabclustpfn_clean: openml-756 (15-D) | 0.184 | 0.341 |
| tabclustpfn_clean: openml-796 (16-D) | 0.066 | -0.015 |
| tabclustpfn_clean: openml-820 (12-D) | 0.349 | 0.000 |
| tabclustpfn_clean: openml-840 (16-D) | 0.194 | 0.088 |
| tabclustpfn_clean: openml-854 (15-D) | 0.133 | 0.104 |
| tabclustpfn_clean: seeds (7-D) | 0.000 | 0.306 |
| tabclustpfn_clean: thyroid (5-D) | 0.000 | 0.000 |
| tabclustpfn_clean: vote (16-D) | 0.402 | 0.337 |
| tabclustpfn_clean: wisc (9-D) | 0.649 | -0.042 |
| tabclustpfn_clean: zoo (16-D) | 0.569 | 0.742 |
