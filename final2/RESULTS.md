# Second pre-registered test: results

Plan, model and analysis fixed in final2/PREREGISTRATION.md before any run on this data.
ARI on non-noise points, mean over 3 subsamples of <= 400 points; family-weighted means; paired bootstrap over families.

### ALL 99 (primary) (99 datasets, 66 families)

| Method | Mean ARI (family-weighted) | Mean ARI (per dataset) |
|---|---:|---:|
| **winner: big + ens-all + TTA (given K)** | 0.801 | 0.729 |
| s1 + TTA (given K) | 0.775 | 0.711 |
| Spectral (given K) | 0.736 | 0.655 |
| HDBSCAN, best settings per dataset (oracle upper bound) | 0.736 | 0.670 |
| **winner: big + ens-all + TTA (auto K)** | 0.713 | 0.631 |
| s1 + TTA (auto K) | 0.693 | 0.621 |
| Genie (given K) | 0.689 | 0.611 |
| grid model, Asher's cubes (auto K) | 0.654 | 0.584 |
| k-means (given K) | 0.636 | 0.547 |
| GMM + BIC | 0.621 | 0.550 |
| TabClustPFN given K | 0.596 | 0.522 |
| HDBSCAN (default, min_cluster_size=10) | 0.587 | 0.539 |
| TabClustPFN auto K | 0.541 | 0.492 |
| TabClustPFN auto K, no re-norm | 0.497 | 0.450 |

| Comparison | Difference [95% CI], families | Verdict |
|---|---:|---|
| H1: winner: big + ens-all + TTA (auto K) minus HDBSCAN (default, min_cluster_size=10) | +0.125 [+0.067, +0.185] | **better** |
| H2: winner: big + ens-all + TTA (auto K) minus GMM + BIC | +0.092 [+0.033, +0.153] | **better** |
| H3: winner: big + ens-all + TTA (auto K) minus TabClustPFN auto K | +0.172 [+0.102, +0.242] | **better** |
| H4: winner: big + ens-all + TTA (auto K) minus s1 + TTA (auto K) | +0.019 [-0.005, +0.045] | no significant difference |

### Real-world data only (secondary) (10 datasets, 10 families)

| Method | Mean ARI (family-weighted) | Mean ARI (per dataset) |
|---|---:|---:|
| **winner: big + ens-all + TTA (given K)** | 0.809 | 0.809 |
| s1 + TTA (given K) | 0.756 | 0.756 |
| TabClustPFN given K | 0.706 | 0.706 |
| Spectral (given K) | 0.702 | 0.702 |
| **winner: big + ens-all + TTA (auto K)** | 0.684 | 0.684 |
| k-means (given K) | 0.649 | 0.649 |
| Genie (given K) | 0.643 | 0.643 |
| TabClustPFN auto K | 0.638 | 0.638 |
| TabClustPFN auto K, no re-norm | 0.627 | 0.627 |
| HDBSCAN, best settings per dataset (oracle upper bound) | 0.624 | 0.624 |
| grid model, Asher's cubes (auto K) | 0.595 | 0.595 |
| GMM + BIC | 0.594 | 0.594 |
| s1 + TTA (auto K) | 0.571 | 0.571 |
| HDBSCAN (default, min_cluster_size=10) | 0.311 | 0.311 |

| Comparison | Difference [95% CI], families | Verdict |
|---|---:|---|
| H1-sec: winner: big + ens-all + TTA (auto K) minus HDBSCAN (default, min_cluster_size=10) | +0.373 [+0.165, +0.578] | **better** |
| H2-sec: winner: big + ens-all + TTA (auto K) minus GMM + BIC | +0.089 [-0.077, +0.278] | no significant difference |
| H3-sec: winner: big + ens-all + TTA (auto K) minus TabClustPFN auto K | +0.046 [-0.048, +0.158] | no significant difference |
| H4-sec: winner: big + ens-all + TTA (auto K) minus s1 + TTA (auto K) | +0.112 [+0.020, +0.226] | **better** |

### 2-D (secondary) (71 datasets, 48 families)

| Method | Mean ARI (family-weighted) | Mean ARI (per dataset) |
|---|---:|---:|
| **winner: big + ens-all + TTA (given K)** | 0.818 | 0.797 |
| s1 + TTA (given K) | 0.797 | 0.781 |
| HDBSCAN, best settings per dataset (oracle upper bound) | 0.773 | 0.746 |
| Spectral (given K) | 0.749 | 0.705 |
| s1 + TTA (auto K) | 0.738 | 0.696 |
| **winner: big + ens-all + TTA (auto K)** | 0.735 | 0.687 |
| Genie (given K) | 0.705 | 0.660 |
| grid model, Asher's cubes (auto K) | 0.686 | 0.644 |
| HDBSCAN (default, min_cluster_size=10) | 0.636 | 0.609 |
| GMM + BIC | 0.635 | 0.596 |
| k-means (given K) | 0.631 | 0.567 |
| TabClustPFN given K | 0.585 | 0.547 |
| TabClustPFN auto K | 0.536 | 0.530 |
| TabClustPFN auto K, no re-norm | 0.479 | 0.472 |

| Comparison | Difference [95% CI], families | Verdict |
|---|---:|---|
| H1-sec: winner: big + ens-all + TTA (auto K) minus HDBSCAN (default, min_cluster_size=10) | +0.099 [+0.047, +0.154] | **better** |
| H2-sec: winner: big + ens-all + TTA (auto K) minus GMM + BIC | +0.100 [+0.031, +0.169] | **better** |
| H3-sec: winner: big + ens-all + TTA (auto K) minus TabClustPFN auto K | +0.198 [+0.112, +0.281] | **better** |
| H4-sec: winner: big + ens-all + TTA (auto K) minus s1 + TTA (auto K) | -0.003 [-0.026, +0.017] | no significant difference |

### 3+ features (secondary) (28 datasets, 19 families)

| Method | Mean ARI (family-weighted) | Mean ARI (per dataset) |
|---|---:|---:|
| **winner: big + ens-all + TTA (given K)** | 0.766 | 0.558 |
| s1 + TTA (given K) | 0.730 | 0.534 |
| Spectral (given K) | 0.714 | 0.526 |
| **winner: big + ens-all + TTA (auto K)** | 0.669 | 0.490 |
| k-means (given K) | 0.667 | 0.494 |
| Genie (given K) | 0.664 | 0.487 |
| HDBSCAN, best settings per dataset (oracle upper bound) | 0.652 | 0.479 |
| TabClustPFN given K | 0.643 | 0.459 |
| GMM + BIC | 0.602 | 0.432 |
| s1 + TTA (auto K) | 0.592 | 0.431 |
| grid model, Asher's cubes (auto K) | 0.589 | 0.431 |
| TabClustPFN auto K | 0.575 | 0.394 |
| TabClustPFN auto K, no re-norm | 0.569 | 0.391 |
| HDBSCAN (default, min_cluster_size=10) | 0.479 | 0.361 |

| Comparison | Difference [95% CI], families | Verdict |
|---|---:|---|
| H1-sec: winner: big + ens-all + TTA (auto K) minus HDBSCAN (default, min_cluster_size=10) | +0.190 [+0.042, +0.346] | **better** |
| H2-sec: winner: big + ens-all + TTA (auto K) minus GMM + BIC | +0.067 [-0.038, +0.178] | no significant difference |
| H3-sec: winner: big + ens-all + TTA (auto K) minus TabClustPFN auto K | +0.094 [-0.008, +0.221] | no significant difference |
| H4-sec: winner: big + ens-all + TTA (auto K) minus s1 + TTA (auto K) | +0.077 [+0.024, +0.144] | **better** |

### source: barton (secondary) (72 datasets, 48 families)

| Method | Mean ARI (family-weighted) | Mean ARI (per dataset) |
|---|---:|---:|
| **winner: big + ens-all + TTA (given K)** | 0.814 | 0.796 |
| s1 + TTA (given K) | 0.791 | 0.780 |
| HDBSCAN, best settings per dataset (oracle upper bound) | 0.780 | 0.753 |
| Spectral (given K) | 0.757 | 0.714 |
| s1 + TTA (auto K) | 0.727 | 0.691 |
| **winner: big + ens-all + TTA (auto K)** | 0.720 | 0.681 |
| Genie (given K) | 0.702 | 0.662 |
| grid model, Asher's cubes (auto K) | 0.677 | 0.642 |
| HDBSCAN (default, min_cluster_size=10) | 0.665 | 0.632 |
| k-means (given K) | 0.639 | 0.578 |
| GMM + BIC | 0.607 | 0.582 |
| TabClustPFN given K | 0.587 | 0.554 |
| TabClustPFN auto K | 0.548 | 0.544 |
| TabClustPFN auto K, no re-norm | 0.486 | 0.485 |

### source: sipu (secondary) (5 datasets, 4 families)

| Method | Mean ARI (family-weighted) | Mean ARI (per dataset) |
|---|---:|---:|
| **winner: big + ens-all + TTA (given K)** | 0.899 | 0.919 |
| s1 + TTA (given K) | 0.898 | 0.918 |
| **winner: big + ens-all + TTA (auto K)** | 0.890 | 0.912 |
| Genie (given K) | 0.866 | 0.893 |
| Spectral (given K) | 0.856 | 0.885 |
| s1 + TTA (auto K) | 0.841 | 0.837 |
| k-means (given K) | 0.837 | 0.870 |
| grid model, Asher's cubes (auto K) | 0.833 | 0.844 |
| GMM + BIC | 0.802 | 0.773 |
| HDBSCAN, best settings per dataset (oracle upper bound) | 0.790 | 0.832 |
| HDBSCAN (default, min_cluster_size=10) | 0.638 | 0.711 |
| TabClustPFN given K | 0.607 | 0.598 |
| TabClustPFN auto K, no re-norm | 0.469 | 0.398 |
| TabClustPFN auto K | 0.408 | 0.347 |

### source: elki (secondary) (11 datasets, 3 families)

| Method | Mean ARI (family-weighted) | Mean ARI (per dataset) |
|---|---:|---:|
| GMM + BIC | 0.651 | 0.178 |
| s1 + TTA (given K) | 0.645 | 0.183 |
| **winner: big + ens-all + TTA (given K)** | 0.644 | 0.183 |
| s1 + TTA (auto K) | 0.585 | 0.160 |
| **winner: big + ens-all + TTA (auto K)** | 0.581 | 0.159 |
| Genie (given K) | 0.580 | 0.159 |
| Spectral (given K) | 0.575 | 0.173 |
| HDBSCAN, best settings per dataset (oracle upper bound) | 0.546 | 0.150 |
| k-means (given K) | 0.477 | 0.145 |
| TabClustPFN given K | 0.423 | 0.121 |
| HDBSCAN (default, min_cluster_size=10) | 0.390 | 0.106 |
| grid model, Asher's cubes (auto K) | 0.360 | 0.099 |
| TabClustPFN auto K, no re-norm | 0.346 | 0.096 |
| TabClustPFN auto K | 0.344 | 0.095 |

### Families

2d-10c (1), 2d-20c-no (1), 2d-3c-no (1), 2d-4c-no (2), 2dnormals (1), 2sp2glob (1), 3mc (1), aml (1), anuran_calls (1), asymmetric (1), banana (1), blobs (1), cassini (1), circle (1), coffee (1), crabs (1), cuboids (1), cure-t (1), curves (1), dartboard (2), dense-disk (2), diabetes_reaven_miller (1), dim (2), disk (7), donut (2), donutcurves (1), dry_bean (1), ds (1), ds3c3sc (1), ds4c2sc (1), elki snn (9), elliptical (1), elly-2d10c13s (1), flea (1), fourty (1), gaussians (1), hawks (1), hypercube (1), impossible (1), insect (1), long (1), longsquare (1), mclust_cross (1), mouse (1), olive (1), overlap (1), pmf (1), pov (1), rings (1), shapes (1), simplex (1), sizes (1), skewed (1), smile (3), spherical (3), spiralsquare (1), square (5), st (1), swiss_banknote (1), threenorm (1), triangle (2), twenty (1), wifi_localization (1), xclara (1), xor (1), zelnik (6)

### Per dataset: winner vs HDBSCAN vs s1 + TTA

| Dataset | winner | HDBSCAN | s1 + TTA |
|---|---:|---:|---:|
| barton__2d-10c (2-D) | 1.000 | 0.999 | 1.000 |
| barton__2d-20c-no0 (2-D) | 0.977 | 0.813 | 0.977 |
| barton__2d-3c-no123 (2-D) | 0.958 | 0.745 | 0.941 |
| barton__2d-4c-no4 (2-D) | 0.997 | 0.832 | 0.997 |
| barton__2d-4c-no9 (2-D) | 0.992 | 0.871 | 0.985 |
| barton__2dnormals (2-D) | 0.000 | 0.034 | 0.000 |
| barton__2sp2glob (2-D) | 0.726 | 0.726 | 0.726 |
| barton__3MC (2-D) | 1.000 | 1.000 | 1.000 |
| barton__DS-850 (2-D) | 0.935 | 0.909 | 0.929 |
| barton__aml28 (2-D) | 0.976 | 0.997 | 0.993 |
| barton__banana (2-D) | 1.000 | 0.945 | 1.000 |
| barton__blobs (2-D) | 0.885 | 0.484 | 0.885 |
| barton__cassini (2-D) | 0.998 | 0.630 | 0.974 |
| barton__circle (2-D) | 0.000 | 0.096 | 0.000 |
| barton__cuboids (3-D) | 0.703 | 1.000 | 0.660 |
| barton__cure-t0-2000n-2D (2-D) | 0.620 | 1.000 | 1.000 |
| barton__curves1 (2-D) | 1.000 | 1.000 | 1.000 |
| barton__dartboard1 (2-D) | 0.805 | 0.715 | 0.805 |
| barton__dartboard2 (2-D) | 0.500 | 0.675 | 0.500 |
| barton__dense-disk-3000 (2-D) | 0.000 | -0.053 | 0.000 |
| barton__dense-disk-5000 (2-D) | 0.000 | 0.281 | 0.000 |
| barton__disk-1000n (2-D) | 0.000 | 0.137 | 0.000 |
| barton__disk-3000n (2-D) | 0.000 | 0.290 | 0.000 |
| barton__disk-4000n (2-D) | 0.000 | -0.040 | 0.000 |
| barton__disk-4500n (2-D) | 0.000 | 0.055 | 0.000 |
| barton__disk-4600n (2-D) | 0.000 | -0.029 | 0.000 |
| barton__disk-5000n (2-D) | 0.000 | -0.017 | 0.000 |
| barton__disk-6000n (2-D) | 0.000 | -0.038 | 0.000 |
| barton__donut1 (2-D) | 1.000 | 1.000 | 1.000 |
| barton__donut3 (2-D) | 0.933 | 0.905 | 0.983 |
| barton__donutcurves (2-D) | 0.711 | 0.711 | 0.711 |
| barton__ds3c3sc6 (2-D) | 0.658 | 0.404 | 0.650 |
| barton__ds4c2sc8 (2-D) | 0.504 | 0.199 | 0.589 |
| barton__elliptical_10_2 (2-D) | 0.855 | 0.641 | 0.898 |
| barton__elly-2d10c13s (2-D) | 0.478 | 0.182 | 0.488 |
| barton__fourty (2-D) | 0.996 | 0.343 | 0.768 |
| barton__gaussians1 (2-D) | 1.000 | 1.000 | 1.000 |
| barton__hypercube (3-D) | 1.000 | 1.000 | 1.000 |
| barton__impossible (2-D) | 0.635 | 0.626 | 0.632 |
| barton__insect (3-D) | 0.354 | 0.000 | 0.300 |
| barton__long1 (2-D) | 1.000 | 0.935 | 1.000 |
| barton__longsquare (2-D) | 0.976 | 0.826 | 0.938 |
| barton__pmf (3-D) | 0.774 | 0.968 | 0.829 |
| barton__rings (2-D) | 0.447 | 0.451 | 0.440 |
| barton__shapes (2-D) | 0.808 | 0.969 | 0.797 |
| barton__simplex (3-D) | 1.000 | 1.000 | 1.000 |
| barton__sizes5 (2-D) | 0.972 | 0.853 | 0.970 |
| barton__smile1 (2-D) | 1.000 | 0.861 | 0.977 |
| barton__smile2 (2-D) | 1.000 | 0.798 | 1.000 |
| barton__smile3 (2-D) | 0.721 | 1.000 | 0.752 |
| barton__spherical_4_3 (3-D) | 1.000 | 1.000 | 0.918 |
| barton__spherical_5_2 (2-D) | 0.725 | 0.131 | 0.808 |
| barton__spherical_6_2 (2-D) | 1.000 | 1.000 | 1.000 |
| barton__spiralsquare (2-D) | 0.532 | 0.444 | 0.538 |
| barton__square1 (2-D) | 0.944 | 0.806 | 0.947 |
| barton__square2 (2-D) | 0.892 | 0.665 | 0.882 |
| barton__square3 (2-D) | 0.810 | 0.551 | 0.817 |
| barton__square4 (2-D) | 0.731 | 0.282 | 0.674 |
| barton__square5 (2-D) | 0.000 | 0.130 | 0.252 |
| barton__st900 (2-D) | 0.000 | 0.247 | 0.000 |
| barton__threenorm (2-D) | 0.055 | 0.151 | 0.149 |
| barton__triangle1 (2-D) | 1.000 | 0.996 | 1.000 |
| barton__triangle2 (2-D) | 0.995 | 0.889 | 0.966 |
| barton__twenty (2-D) | 1.000 | 0.997 | 1.000 |
| barton__xclara (2-D) | 0.996 | 0.952 | 0.996 |
| barton__xor (3-D) | 0.045 | 0.032 | 0.002 |
| barton__zelnik1 (2-D) | 0.630 | 1.000 | 1.000 |
| barton__zelnik2 (2-D) | 0.787 | 0.785 | 0.804 |
| barton__zelnik3 (2-D) | 1.000 | 1.000 | 1.000 |
| barton__zelnik4 (2-D) | 1.000 | 1.000 | 1.000 |
| barton__zelnik5 (2-D) | 1.000 | 1.000 | 1.000 |
| barton__zelnik6 (2-D) | 1.000 | 0.727 | 0.927 |
| cran__coffee (12-D) | 0.908 | 0.000 | 0.461 |
| cran__flea (6-D) | 0.919 | 0.244 | 0.502 |
| cran__mclust_cross (2-D) | 0.304 | 0.015 | 0.048 |
| cran__swiss_banknote (6-D) | 0.835 | 0.470 | 0.712 |
| elki__mouse (2-D) | 0.744 | 0.448 | 0.754 |
| elki__pov (2-D) | 1.000 | 0.721 | 1.000 |
| elki__snn_10-dependent_40d (16-D) | 0.000 | 0.000 | 0.001 |
| elki__snn_10-relevant_40d (16-D) | 0.000 | 0.000 | 0.000 |
| elki__snn_all-dependent_40d (16-D) | 0.000 | 0.000 | 0.001 |
| elki__snn_all-relevant_10d (10-D) | 0.000 | 0.000 | 0.001 |
| elki__snn_all-relevant_40d (16-D) | -0.000 | 0.000 | 0.000 |
| elki__snn_cyc-relevant_10d (10-D) | 0.000 | 0.000 | 0.000 |
| elki__snn_cyc-relevant_40d (16-D) | 0.002 | 0.000 | 0.000 |
| elki__snn_half-relevant_10d (10-D) | 0.002 | 0.000 | 0.002 |
| elki__snn_half-relevant_40d (16-D) | 0.001 | 0.000 | 0.002 |
| rdatasets__crabs (5-D) | 0.000 | 0.023 | 0.000 |
| rdatasets__diabetes_reaven_miller (5-D) | 0.597 | 0.000 | 0.597 |
| rdatasets__hawks (5-D) | 0.836 | 0.834 | 0.887 |
| rdatasets__olive (8-D) | 0.508 | 0.625 | 0.463 |
| sipu__asymmetric (2-D) | 0.969 | 0.457 | 0.960 |
| sipu__dim032 (16-D) | 1.000 | 1.000 | 1.000 |
| sipu__dim064 (16-D) | 1.000 | 1.000 | 0.648 |
| sipu__overlap (2-D) | 0.637 | 0.278 | 0.635 |
| sipu__skewed (2-D) | 0.956 | 0.819 | 0.944 |
| uci__anuran_calls (16-D) | 0.837 | 0.710 | 0.784 |
| uci__dry_bean (16-D) | 0.571 | 0.104 | 0.574 |
| uci__wifi_localization (7-D) | 0.828 | 0.096 | 0.733 |
