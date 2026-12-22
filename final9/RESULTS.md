# Test 9 results (plan in PREREGISTRATION.md, committed and pushed before any test-9 download)

32 fresh real datasets, 40 fresh synthetic shape datasets; ARI on all points, mean of 3 samples of 800.

| | Question | Picker v4 | Other | Difference [95% CI] | Verdict |
|---|---|---:|---:|---:|---|
| H1 | better than GMM on real data | 0.300 | 0.244 | +0.056 [+0.019, +0.094] | **better** |
| H2 | better than GMM on fresh shapes | 0.890 | 0.566 | +0.325 [+0.224, +0.430] | **better** |
| H3 | better than ClustRecNet on real data | 0.300 | 0.141 | +0.158 [+0.111, +0.213] | **better** |
| H5 | better than picker v2 on real data (secondary) | 0.300 | 0.250 | +0.050 [+0.017, +0.085] | **better** |
| H4 | not worse than GMM on real data (margin 0.05) | | | +0.056 [+0.019, +0.094] | **not worse** |

**Claim met: picker v4 beats the Gaussian mixture on fresh real data with 2-20 groups and on shapes. Beats ClustRecNet.**

## Every method (secondary)

| Method | Real | Shapes |
|---|---:|---:|
| PICKER v4 | 0.300 | 0.890 |
| GMM + BIC | 0.244 | 0.566 |
| ClustRecNet | 0.141 | 0.598 |
| PICKER v2 | 0.250 | 0.890 |
| TabClustPFN | 0.219 | 0.547 |
| alone: SPHERE | 0.246 | 0.403 |
| alone: HDBSCAN | 0.106 | 0.667 |
| alone: SHAPES | 0.085 | 0.893 |
| alone: GRAPH | 0.177 | 0.407 |
| alone: KMEANS | 0.249 | 0.606 |
| alone: WARD | 0.210 | 0.599 |
| alone: SPECTRAL | 0.253 | 0.388 |
| alone: LEIDEN | 0.299 | 0.406 |
| alone: UMAP-HDBSCAN | 0.261 | 0.491 |
| alone: UMAP-GMM | 0.277 | 0.394 |
| perfect pick | 0.369 | 0.897 |

## Real datasets (ARI)

| Dataset | n | groups | v4 | v4 picks | v2 | GMM + BIC | ClustRecNet | perfect |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| pamap2_activity | 20,000 | 12 | 0.177 | UMAP-GMM SPHERE KMEANS | 0.157 | 0.190 | 0.018 | 0.216 |
| person_localization | 20,000 | 11 | 0.040 | SHAPES SHAPES GMM | 0.026 | 0.074 | 0.070 | 0.100 |
| uji_indoor_building | 20,000 | 3 | 0.329 | WARD HDBSCAN GMM | 0.333 | 0.502 | 0.325 | 0.558 |
| gas_home_activity | 20,000 | 3 | 0.072 | SPHERE SPHERE HDBSCAN | 0.048 | 0.056 | 0.034 | 0.102 |
| arem_activity | 20,000 | 7 | 0.299 | SHAPES GMM HDBSCAN | 0.340 | 0.295 | 0.230 | 0.381 |
| mocap_hand_postures | 20,000 | 5 | 0.096 | LEIDEN SPHERE SPHERE | 0.120 | 0.120 | -0.000 | 0.122 |
| humaid_category | 20,000 | 9 | 0.046 | LEIDEN SPHERE GMM | 0.014 | 0.048 | 0.018 | 0.122 |
| competition_math_type | 12,499 | 7 | 0.172 | LEIDEN GMM SPECTRAL | 0.138 | 0.135 | 0.001 | 0.183 |
| atis_intent | 5,060 | 5 | 0.037 | LEIDEN LEIDEN LEIDEN | 0.037 | 0.024 | 0.032 | 0.383 |
| medquad_question_type | 20,000 | 15 | 0.538 | SPECTRAL SPECTRAL SPHERE | 0.510 | 0.460 | 0.188 | 0.657 |
| biorxiv_subject | 20,000 | 17 | 0.228 | GMM GMM LEIDEN | 0.198 | 0.198 | 0.197 | 0.306 |
| wine_variety | 20,000 | 10 | 0.074 | UMAP-GMM GRAPH LEIDEN | 0.044 | 0.039 | 0.037 | 0.120 |
| guardian_section | 14,813 | 10 | 0.619 | LEIDEN SPECTRAL LEIDEN | 0.423 | 0.337 | 0.488 | 0.620 |
| nsf_directorate | 20,000 | 8 | 0.249 | SPHERE SPHERE LEIDEN | 0.257 | 0.258 | 0.214 | 0.303 |
| clothing_review_department | 20,000 | 5 | 0.250 | KMEANS KMEANS GMM | 0.291 | 0.161 | 0.085 | 0.291 |
| play_store_genre | 20,000 | 13 | 0.200 | GMM LEIDEN UMAP-HDBSCAN | 0.114 | 0.092 | 0.001 | 0.267 |
| djinni_job_category | 20,000 | 14 | 0.290 | LEIDEN LEIDEN LEIDEN | 0.117 | 0.091 | 0.178 | 0.300 |
| news_aggregator_uci | 20,000 | 4 | 0.401 | LEIDEN SPHERE UMAP-HDBSCAN | 0.455 | 0.428 | 0.000 | 0.455 |
| ccmt_crop_pest | 20,000 | 18 | 0.268 | GMM UMAP-GMM UMAP-GMM | 0.227 | 0.225 | 0.111 | 0.332 |
| fruitnet | 19,526 | 7 | 0.490 | UMAP-GMM LEIDEN LEIDEN | 0.527 | 0.387 | 0.324 | 0.557 |
| rice_leaf_disease | 3,798 | 6 | 0.144 | GMM GMM GMM | 0.144 | 0.144 | 0.076 | 0.155 |
| nasc_tg2 | 19,995 | 10 | 0.579 | KMEANS LEIDEN SPECTRAL | 0.333 | 0.320 | 0.381 | 0.598 |
| sat6 | 20,000 | 6 | 0.614 | SPHERE LEIDEN SPHERE | 0.622 | 0.734 | 0.283 | 0.751 |
| cretan_pollen | 4,025 | 20 | 0.435 | UMAP-HDBSCAN LEIDEN SPHERE | 0.167 | 0.220 | 0.002 | 0.562 |
| large_scale_fish | 9,000 | 9 | 0.829 | SPHERE LEIDEN LEIDEN | 0.745 | 0.671 | 0.642 | 0.829 |
| rvl_cdip | 20,000 | 16 | 0.305 | LEIDEN LEIDEN LEIDEN | 0.136 | 0.143 | 0.110 | 0.351 |
| alzheimer_mri | 6,400 | 4 | 0.006 | SPHERE GMM SPHERE | 0.006 | 0.006 | 0.001 | 0.015 |
| smallnorb | 20,000 | 5 | 0.687 | UMAP-HDBSCAN SPHERE GMM | 0.644 | 0.664 | 0.002 | 0.748 |
| airbus_wind_turbines | 20,000 | 2 | 0.310 | KMEANS UMAP-HDBSCAN SPHERE | 0.470 | 0.406 | 0.047 | 0.549 |
| human_action_images | 12,489 | 15 | 0.530 | KMEANS KMEANS UMAP-HDBSCAN | 0.245 | 0.261 | 0.351 | 0.549 |
| mh_weed16 | 18,844 | 16 | 0.242 | UMAP-HDBSCAN LEIDEN UMAP-GMM | 0.115 | 0.107 | 0.079 | 0.249 |
| cnmc_leukemia | 10,207 | 2 | 0.033 | LEIDEN LEIDEN LEIDEN | -0.001 | 0.001 | -0.005 | 0.064 |
