# Test 10 results (plan in PREREGISTRATION.md, committed and pushed before any test-10 download)

40 fresh real datasets, 40 fresh synthetic shape datasets; ARI on all points, mean of 3 samples of 800.

| | Question | Picker v5 | Other | Difference [95% CI] | wins / losses | Wilcoxon p | Verdict |
|---|---|---:|---:|---:|---|---:|---|
| H1 | better than GMM on real data | 0.308 | 0.285 | +0.022 [-0.004, +0.051] | 18 / 12 | 0.196 | not significant |
| H2 | better than GMM on fresh shapes | 0.898 | 0.641 | +0.257 [+0.166, +0.358] | 22 / 7 | 0.000148 | **better** |
| H3 | better than Leiden alone on real data | 0.308 | 0.286 | +0.021 [-0.013, +0.060] | 12 / 7 | 0.244 | not significant |
| H5 | better than picker v4 on real data (secondary) | 0.308 | 0.305 | +0.003 [-0.007, +0.013] | 15 / 15 | 0.971 | not significant |
| H4 | not worse than GMM on real data (margin 0.05) | | | +0.022 [-0.004, +0.051] | | | **not worse** |

**H1 not shown; as good as the Gaussian mixture on real data (H4). It does NOT beat Leiden alone (H3 not shown).**

## Every method (secondary)

| Method | Real | Shapes |
|---|---:|---:|
| PICKER v5 | 0.308 | 0.898 |
| GMM + BIC | 0.285 | 0.641 |
| alone: LEIDEN | 0.286 | 0.370 |
| PICKER v4 | 0.305 | 0.895 |
| ClustRecNet | 0.126 | 0.637 |
| TabClustPFN | 0.219 | 0.510 |
| alone: SPHERE | 0.290 | 0.360 |
| alone: HDBSCAN | 0.112 | 0.707 |
| alone: SHAPES | 0.092 | 0.884 |
| alone: GRAPH | 0.176 | 0.360 |
| alone: KMEANS | 0.228 | 0.640 |
| alone: WARD | 0.191 | 0.666 |
| alone: SPECTRAL | 0.238 | 0.351 |
| alone: UMAP-HDBSCAN | 0.251 | 0.530 |
| alone: UMAP-GMM | 0.264 | 0.342 |
| pick by silhouette | 0.152 | 0.672 |
| pick by Calinski-Harabasz | 0.236 | 0.605 |
| pick by Davies-Bouldin | 0.122 | 0.616 |
| pick by stability | 0.251 | 0.802 |
| pick by agreement | 0.286 | 0.654 |
| perfect pick | 0.379 | 0.914 |

## Picker v5 vs choosing by an internal index (secondary; Amendment 1)

| Label-free way to choose among the 11 options | Real | v5 - it, real [95% CI] | Shapes | v5 - it, shapes [95% CI] |
|---|---:|---:|---:|---:|
| pick by silhouette | 0.152 | +0.156 [+0.111, +0.202] | 0.672 | +0.226 [+0.152, +0.306] |
| pick by Calinski-Harabasz | 0.236 | +0.071 [+0.032, +0.110] | 0.605 | +0.292 [+0.192, +0.402] |
| pick by Davies-Bouldin | 0.122 | +0.186 [+0.136, +0.238] | 0.616 | +0.282 [+0.199, +0.369] |
| pick by stability | 0.251 | +0.057 [+0.020, +0.091] | 0.802 | +0.095 [+0.052, +0.143] |
| pick by agreement | 0.286 | +0.022 [-0.010, +0.054] | 0.654 | +0.244 [+0.149, +0.346] |

## Same comparison scored by AMI instead of ARI (secondary; Amendment 1)

| Method | Real (AMI) | Shapes (AMI) |
|---|---:|---:|
| PICKER v5 | 0.409 | 0.885 |
| PICKER v4 | 0.406 | 0.882 |
| GMM + BIC | 0.371 | 0.749 |
| alone: LEIDEN | 0.409 | 0.592 |
| perfect pick (AMI) | 0.451 | 0.896 |
| pick by silhouette | 0.253 | 0.728 |
| pick by Calinski-Harabasz | 0.343 | 0.703 |
| pick by Davies-Bouldin | 0.220 | 0.679 |
| pick by stability | 0.349 | 0.815 |
| pick by agreement | 0.400 | 0.743 |

H1 by AMI: v5 - GMM + BIC = +0.038 [+0.019, +0.056] (real data)

H3 by AMI: v5 - alone: LEIDEN = -0.000 [-0.021, +0.022] (real data)

Cost: running all 11 options takes 4 CPU-seconds per 800-point sample (median; max 6), plus the shape model on the GPU; the picker itself adds well under a second.

## Real datasets (ARI)

| Dataset | n | groups | v5 | v5 pick | v4 | v4 picks | Leiden | GMM + BIC | perfect |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|
| hipparcos_spectral_class | 20,000 | 6 | 0.213 | UMAP-HDBSCAN | 0.224 | HDBSCAN UMAP-HDBSCAN GMM | 0.208 | 0.179 | 0.274 |
| mhealth_activity | 20,000 | 12 | 0.279 | GMM | 0.259 | SPHERE GMM GMM | 0.284 | 0.279 | 0.301 |
| harth_activity | 20,000 | 12 | 0.612 | SHAPES | 0.612 | SHAPES SHAPES SHAPES | 0.225 | 0.440 | 0.612 |
| tiselac_landcover | 20,000 | 9 | 0.321 | LEIDEN | 0.321 | LEIDEN LEIDEN LEIDEN | 0.321 | 0.224 | 0.393 |
| selfback_activity | 20,000 | 9 | 0.110 | SHAPES | 0.112 | UMAP-HDBSCAN SHAPES SHAPES | 0.145 | 0.167 | 0.167 |
| botswana_hyperspectral | 3,248 | 14 | 0.290 | SPHERE | 0.264 | GMM SPHERE SHAPES | 0.469 | 0.273 | 0.473 |
| fermi_4fgl_class | 4,253 | 5 | 0.093 | KMEANS | 0.036 | WARD KMEANS KMEANS | 0.081 | 0.152 | 0.155 |
| hyrank_dioni | 19,257 | 12 | 0.342 | GMM | 0.279 | GMM LEIDEN KMEANS | 0.229 | 0.342 | 0.363 |
| osha_event_type | 4,077 | 7 | 0.225 | GMM | 0.246 | SPECTRAL GMM UMAP-HDBSCAN | 0.196 | 0.225 | 0.274 |
| nhtsa_component | 6,685 | 4 | 0.442 | LEIDEN | 0.505 | LEIDEN GMM LEIDEN | 0.442 | 0.577 | 0.638 |
| youtube_category | 10,428 | 12 | 0.190 | GMM | 0.179 | SPHERE GMM UMAP-HDBSCAN | 0.184 | 0.190 | 0.209 |
| xglue_news_category | 20,000 | 8 | 0.230 | LEIDEN | 0.239 | LEIDEN UMAP-HDBSCAN LEIDEN | 0.230 | 0.295 | 0.481 |
| no_robots_category | 9,808 | 9 | 0.236 | LEIDEN | 0.238 | LEIDEN LEIDEN GMM | 0.236 | 0.291 | 0.336 |
| cve_cwe_type | 20,000 | 10 | 0.466 | GMM | 0.430 | GMM SPHERE UMAP-GMM | 0.336 | 0.466 | 0.499 |
| opentrivia_category | 20,000 | 12 | 0.206 | GMM | 0.206 | SPECTRAL GMM GMM | 0.362 | 0.206 | 0.373 |
| yc_industry | 4,992 | 7 | 0.140 | LEIDEN | 0.169 | LEIDEN LEIDEN GMM | 0.140 | 0.195 | 0.206 |
| recipe_dish_type | 20,000 | 11 | 0.141 | LEIDEN | 0.162 | SPECTRAL LEIDEN SPECTRAL | 0.141 | 0.198 | 0.215 |
| student_question_subject | 20,000 | 4 | 0.485 | GMM | 0.374 | LEIDEN GMM UMAP-HDBSCAN | 0.263 | 0.485 | 0.489 |
| icd10_chapter | 20,000 | 12 | 0.368 | LEIDEN | 0.386 | SPECTRAL GMM UMAP-HDBSCAN | 0.368 | 0.462 | 0.470 |
| sib200_topic | 1,004 | 7 | 0.366 | LEIDEN | 0.332 | LEIDEN GMM LEIDEN | 0.366 | 0.277 | 0.366 |
| osdg_sdg | 20,000 | 16 | 0.102 | GMM | 0.162 | GMM UMAP-GMM GMM | 0.333 | 0.102 | 0.348 |
| shopify_category | 20,000 | 16 | 0.048 | UMAP-HDBSCAN | 0.044 | UMAP-HDBSCAN LEIDEN LEIDEN | 0.045 | 0.015 | 0.059 |
| acm_ccs | 20,000 | 10 | 0.204 | LEIDEN | 0.198 | LEIDEN LEIDEN SPHERE | 0.204 | 0.139 | 0.214 |
| resume_category | 2,167 | 19 | 0.358 | LEIDEN | 0.362 | KMEANS LEIDEN LEIDEN | 0.358 | 0.158 | 0.410 |
| ccsn_clouds | 2,526 | 11 | 0.150 | LEIDEN | 0.141 | UMAP-GMM SPHERE UMAP-GMM | 0.150 | 0.105 | 0.162 |
| pavement_surfaces | 1,000 | 10 | 0.374 | LEIDEN | 0.305 | WARD LEIDEN LEIDEN | 0.374 | 0.238 | 0.374 |
| domars16k_landforms | 16,150 | 15 | 0.259 | LEIDEN | 0.263 | UMAP-GMM LEIDEN LEIDEN | 0.259 | 0.109 | 0.287 |
| damage_social | 5,847 | 6 | 0.312 | SPHERE | 0.327 | LEIDEN SPHERE GMM | 0.278 | 0.367 | 0.424 |
| recycling_ddg | 2,957 | 11 | 0.522 | LEIDEN | 0.538 | LEIDEN KMEANS KMEANS | 0.522 | 0.237 | 0.538 |
| nffa_sem | 20,000 | 8 | 0.223 | LEIDEN | 0.199 | GMM GMM LEIDEN | 0.223 | 0.177 | 0.223 |
| phytoplankton | 6,814 | 12 | 0.414 | GMM | 0.425 | GMM SPHERE GMM | 0.575 | 0.414 | 0.575 |
| bd_herbal_plants | 1,790 | 8 | 0.747 | LEIDEN | 0.790 | SPHERE UMAP-GMM LEIDEN | 0.747 | 0.639 | 0.803 |
| water_hyacinth | 1,787 | 4 | 0.368 | UMAP-GMM | 0.358 | SPHERE LEIDEN GRAPH | 0.335 | 0.385 | 0.455 |
| ign_france_aerial | 20,000 | 4 | 0.748 | SPHERE | 0.728 | SPHERE GMM SPECTRAL | 0.530 | 0.688 | 0.759 |
| mineral_species | 7,920 | 12 | 0.161 | LEIDEN | 0.165 | LEIDEN LEIDEN KMEANS | 0.161 | 0.105 | 0.175 |
| defungi | 9,055 | 5 | 0.081 | LEIDEN | 0.127 | SPECTRAL LEIDEN LEIDEN | 0.081 | 0.132 | 0.237 |
| malaysian_fish | 4,889 | 5 | 0.010 | SPHERE | 0.003 | SPHERE WARD SPECTRAL | 0.018 | 0.007 | 0.019 |
| hurricane_damage | 9,995 | 2 | 0.232 | UMAP-HDBSCAN | 0.242 | LEIDEN UMAP-HDBSCAN UMAP-HDBSCAN | 0.165 | 0.399 | 0.519 |
| sorghum_weeds | 4,312 | 3 | 0.824 | SPHERE | 0.826 | GMM SPHERE SPHERE | 0.454 | 0.778 | 0.826 |
| jute_pest | 7,136 | 17 | 0.412 | LEIDEN | 0.425 | UMAP-HDBSCAN LEIDEN UMAP-GMM | 0.412 | 0.289 | 0.465 |
