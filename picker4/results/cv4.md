# Picker v4: versions A / B / C, leave-family-out CV (plan, gate, adoption rule: picker4/PLAN.md)

6908 practice problems, 2706 families; whole real sets scored: 106 (one vote each).

| Version | whole real | vs GMM [95% CI] | vs A [95% CI] | worst loss to GMM | shapes | gate |
|---|---:|---:|---:|---:|---:|---|
| A (v2 recipe) | 0.379 | +0.032 [+0.012, +0.054] | +0.000 [+0.000, +0.000] | -0.392 | 0.909 | PASS |
| B (5 options, v4 data) | 0.388 | +0.041 [+0.019, +0.064] | +0.009 [-0.002, +0.021] | -0.392 | 0.910 | PASS |
| C (11 options, v4 data) | 0.419 | +0.072 [+0.044, +0.100] | +0.040 [+0.022, +0.056] | -0.470 | 0.910 | PASS |

GMM + BIC alone on whole real sets: 0.347; perfect pick among 5: 0.430, among 11: 0.491.

**Adoption rule (fixed before the run): the better of B and C if it passes the gate and beats A: C (11 options, v4 data).**

## Every option alone and the picks (held out)

| Problems | n | GMM | SPHERE | HDBSCAN | SHAPES | GRAPH | KMEANS | WARD | SPECTRAL | LEIDEN | UMAP-HDBSCAN | UMAP-GMM | C | perfect |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| alt-subset | 1152 | 0.334 | 0.330 | 0.201 | 0.179 | 0.228 | 0.275 | 0.263 | 0.270 | 0.270 | 0.262 | 0.247 | 0.349 | 0.426 |
| alt-whole | 54 | 0.284 | 0.284 | 0.139 | 0.082 | 0.180 | 0.240 | 0.224 | 0.267 | 0.291 | 0.240 | 0.254 | 0.306 | 0.380 |
| dev-subset | 283 | 0.529 | 0.308 | 0.692 | 0.700 | 0.393 | 0.538 | 0.544 | 0.337 | 0.347 | 0.470 | 0.328 | 0.770 | 0.836 |
| dev-whole | 71 | 0.534 | 0.324 | 0.682 | 0.641 | 0.415 | 0.503 | 0.506 | 0.388 | 0.407 | 0.492 | 0.387 | 0.725 | 0.815 |
| pool | 617 | 0.057 | 0.056 | 0.034 | 0.029 | 0.041 | 0.051 | 0.044 | 0.054 | 0.058 | 0.048 | 0.054 | 0.076 | 0.107 |
| real-subset | 2486 | 0.442 | 0.432 | 0.311 | 0.277 | 0.378 | 0.416 | 0.395 | 0.412 | 0.399 | 0.405 | 0.348 | 0.497 | 0.571 |
| real-whole | 318 | 0.347 | 0.338 | 0.208 | 0.149 | 0.265 | 0.348 | 0.311 | 0.342 | 0.387 | 0.348 | 0.343 | 0.419 | 0.491 |
| synthetic | 1887 | 0.608 | 0.399 | 0.728 | 0.912 | 0.396 | 0.635 | 0.643 | 0.390 | 0.387 | 0.527 | 0.368 | 0.911 | 0.919 |
| synthetic8 | 40 | 0.597 | 0.392 | 0.703 | 0.871 | 0.369 | 0.621 | 0.679 | 0.384 | 0.374 | 0.542 | 0.367 | 0.874 | 0.886 |

How often C picks each option: GMM 16%, SPHERE 12%, HDBSCAN 7%, SHAPES 23%, GRAPH 4%, KMEANS 6%, WARD 5%, SPECTRAL 7%, LEIDEN 12%, UMAP-HDBSCAN 7%, UMAP-GMM 3%

## Learning curve (descriptive; PLAN.md 7.9)

| Families used | B | C |
|---:|---:|---:|
| 25% | 0.376 | 0.406 |
| 50% | 0.388 | 0.423 |
| 100% | 0.388 | 0.419 |

## Whole real sets (held out)

| Set | A | B | C | GMM | best option | C picks |
|---|---:|---:|---:|---:|---:|---|
| agnews | 0.456 | 0.463 | 0.463 | 0.463 | 0.463 (GMM) | GMM GMM GMM |
| arxiv11 | 0.295 | 0.313 | 0.463 | 0.313 | 0.463 (UMAP-HDBSCAN) | LEIDEN LEIDEN LEIDEN |
| asirra_cats_dogs | 0.886 | 0.887 | 0.886 | 0.781 | 0.886 (SPHERE) | SPHERE SPHERE SPHERE |
| avila | 0.042 | -0.014 | 0.012 | 0.072 | 0.072 (GMM) | SHAPES GMM SHAPES |
| bbcnews | 0.597 | 0.597 | 0.521 | 0.574 | 0.605 (SPHERE) | LEIDEN SPECTRAL LEIDEN |
| beans | 0.419 | 0.420 | 0.404 | 0.419 | 0.455 (SPHERE) | GMM GMM SPHERE |
| bitext_support | 0.574 | 0.623 | 0.617 | 0.573 | 0.639 (LEIDEN) | GRAPH LEIDEN SPECTRAL |
| brain_tumor_mri | 0.267 | 0.284 | 0.194 | 0.304 | 0.304 (GMM) | UMAP-HDBSCAN SPECTRAL UMAP-HDBSCAN |
| canadian_cropland | 0.070 | 0.070 | 0.073 | 0.073 | 0.096 (LEIDEN) | GMM GMM SPHERE |
| cellbench3 | 0.483 | 0.479 | 0.419 | 0.408 | 0.511 (GRAPH) | UMAP-HDBSCAN SPECTRAL SPHERE |
| cellbench5 | 0.937 | 0.951 | 0.967 | 0.928 | 0.968 (GRAPH) | SPECTRAL SPECTRAL SPECTRAL |
| cerrado_scenes | 0.139 | 0.164 | 0.063 | 0.139 | 0.343 (SHAPES) | LEIDEN LEIDEN LEIDEN |
| cfpb_complaint_product | 0.192 | 0.210 | 0.293 | 0.188 | 0.314 (SPECTRAL) | SPECTRAL KMEANS LEIDEN |
| cifar10 | 0.817 | 0.817 | 0.807 | 0.527 | 0.838 (SPECTRAL) | LEIDEN LEIDEN LEIDEN |
| cifar100_20 | 0.137 | 0.137 | 0.296 | 0.144 | 0.317 (SPECTRAL) | UMAP-GMM UMAP-GMM SPECTRAL |
| cnn_news_category | 0.340 | 0.359 | 0.146 | 0.391 | 0.396 (SPHERE) | LEIDEN LEIDEN SPECTRAL |
| code_language | 0.454 | 0.454 | 0.454 | 0.457 | 0.588 (KMEANS) | SPHERE GMM GMM |
| coil20 | 0.715 | 0.712 | 0.732 | 0.430 | 0.873 (LEIDEN) | WARD SPECTRAL SPECTRAL |
| corn_leaf_disease | 0.709 | 0.714 | 0.697 | 0.714 | 0.714 (GMM) | UMAP-HDBSCAN GMM UMAP-HDBSCAN |
| dbpedia | 0.434 | 0.434 | 0.643 | 0.262 | 0.655 (KMEANS) | LEIDEN SPECTRAL SPECTRAL |
| deepweeds | 0.138 | 0.158 | 0.213 | 0.150 | 0.272 (LEIDEN) | LEIDEN SPECTRAL UMAP-GMM |
| drug_review_condition | 0.331 | 0.351 | 0.378 | 0.399 | 0.406 (UMAP-HDBSCAN) | SPECTRAL KMEANS UMAP-HDBSCAN |
| emotion | -0.001 | 0.001 | 0.016 | 0.001 | 0.025 (LEIDEN) | LEIDEN SPECTRAL WARD |
| esc50 | 0.215 | 0.218 | 0.206 | 0.206 | 0.226 (SPECTRAL) | GMM GMM GMM |
| eurosat | 0.228 | 0.247 | 0.459 | 0.242 | 0.476 (LEIDEN) | LEIDEN UMAP-GMM LEIDEN |
| fashion_master | 0.364 | 0.425 | 0.461 | 0.466 | 0.555 (SPHERE) | UMAP-GMM SPHERE UMAP-GMM |
| fmd_materials | 0.294 | 0.343 | 0.626 | 0.330 | 0.633 (KMEANS) | LEIDEN LEIDEN LEIDEN |
| forest_fires_dz | 0.175 | 0.380 | 0.201 | 0.383 | 0.529 (SPECTRAL) | WARD SPHERE WARD |
| forest_type | 0.418 | 0.340 | 0.235 | 0.391 | 0.418 (SPHERE) | UMAP-HDBSCAN WARD UMAP-GMM |
| fresh_rotten_fruit | 0.665 | 0.738 | 0.702 | 0.709 | 0.752 (HDBSCAN) | LEIDEN LEIDEN SPHERE |
| galaxy10_decals | 0.052 | 0.084 | 0.171 | 0.103 | 0.176 (LEIDEN) | LEIDEN KMEANS KMEANS |
| har | 0.495 | 0.508 | 0.382 | 0.449 | 0.541 (LEIDEN) | UMAP-HDBSCAN UMAP-HDBSCAN UMAP-HDBSCAN |
| hcv | 0.313 | 0.577 | 0.574 | 0.313 | 0.624 (WARD) | WARD KMEANS WARD |
| headqa_category | 0.225 | 0.225 | 0.225 | 0.223 | 0.225 (SPHERE) | SPHERE SPHERE SPHERE |
| hm_product_group | 0.235 | 0.287 | 0.316 | 0.273 | 0.334 (LEIDEN) | LEIDEN SPHERE LEIDEN |
| horses_humans | 0.170 | 0.187 | 0.234 | 0.250 | 0.555 (SHAPES) | GMM GMM HDBSCAN |
| imagenette | 0.949 | 0.963 | 0.955 | 0.880 | 0.957 (HDBSCAN) | LEIDEN LEIDEN LEIDEN |
| imagewoof | 0.518 | 0.410 | 0.584 | 0.337 | 0.583 (KMEANS) | KMEANS KMEANS SPECTRAL |
| imdb | 0.001 | 0.006 | 0.011 | 0.012 | 0.027 (KMEANS) | WARD SPECTRAL UMAP-HDBSCAN |
| intel_scenes | 0.685 | 0.673 | 0.685 | 0.625 | 0.698 (LEIDEN) | GMM LEIDEN GRAPH |
| isiis_plankton | 0.358 | 0.357 | 0.405 | 0.357 | 0.453 (UMAP-HDBSCAN) | LEIDEN SPECTRAL LEIDEN |
| kather2016 | 0.283 | 0.332 | 0.397 | 0.333 | 0.491 (UMAP-GMM) | LEIDEN GMM SPHERE |
| kidney_ct | 0.006 | 0.006 | 0.008 | 0.008 | 0.066 (LEIDEN) | GMM GMM GMM |
| kmnist | 0.048 | 0.048 | 0.061 | 0.051 | 0.074 (LEIDEN) | UMAP-GMM UMAP-HDBSCAN SPHERE |
| koh2016 | 0.893 | 0.862 | 0.984 | 0.770 | 0.987 (LEIDEN) | LEIDEN LEIDEN SPECTRAL |
| kolodziejczyk | 0.677 | 0.677 | 0.518 | 0.625 | 0.853 (SPHERE) | LEIDEN LEIDEN LEIDEN |
| kth_tips | 0.786 | 0.774 | 0.822 | 0.815 | 0.815 (GMM) | SPHERE SPHERE UMAP-GMM |
| kumar2014 | 0.926 | 0.989 | 0.989 | 0.797 | 0.989 (SPHERE) | SPHERE SPHERE SPHERE |
| kvasir_v2 | 0.249 | 0.249 | 0.337 | 0.290 | 0.375 (LEIDEN) | LEIDEN UMAP-HDBSCAN UMAP-HDBSCAN |
| land_mines | 0.041 | 0.021 | 0.071 | 0.066 | 0.088 (UMAP-GMM) | SHAPES SHAPES SHAPES |
| language_id | 0.836 | 0.878 | 0.871 | 0.464 | 0.902 (SPECTRAL) | WARD GRAPH GRAPH |
| levine32_H1 | 0.791 | 0.798 | 0.870 | 0.620 | 0.925 (LEIDEN) | SPHERE SPECTRAL SPECTRAL |
| libras | 0.198 | 0.165 | 0.213 | 0.213 | 0.345 (UMAP-GMM) | GMM GMM GMM |
| manitoba_weeds | 0.222 | 0.193 | 0.299 | 0.249 | 0.249 (GMM) | GMM LEIDEN SPHERE |
| massive_scenario | 0.265 | 0.290 | 0.426 | 0.267 | 0.442 (LEIDEN) | LEIDEN UMAP-HDBSCAN LEIDEN |
| medical_abstracts | 0.141 | 0.125 | 0.141 | 0.125 | 0.160 (HDBSCAN) | GMM SPHERE SPECTRAL |
| medmcqa_subject | 0.021 | 0.021 | 0.094 | 0.022 | 0.096 (KMEANS) | UMAP-HDBSCAN KMEANS LEIDEN |
| mice_protein | 0.325 | 0.345 | 0.352 | 0.389 | 0.389 (GMM) | GMM SPHERE UMAP-GMM |
| mmlu_pro_category | 0.144 | 0.170 | 0.257 | 0.167 | 0.309 (KMEANS) | GMM LEIDEN LEIDEN |
| mtop_domain | 0.648 | 0.673 | 0.687 | 0.427 | 0.708 (LEIDEN) | UMAP-GMM UMAP-GMM UMAP-GMM |
| newsgroups20 | 0.117 | 0.150 | 0.237 | 0.133 | 0.315 (KMEANS) | SPHERE LEIDEN LEIDEN |
| nigeria_news | 0.465 | 0.456 | 0.456 | 0.520 | 0.520 (GMM) | SPHERE SPHERE SPHERE |
| optdigits | 0.558 | 0.546 | 0.756 | 0.435 | 0.756 (LEIDEN) | LEIDEN LEIDEN LEIDEN |
| paddy_disease | 0.104 | 0.094 | 0.098 | 0.097 | 0.118 (LEIDEN) | GMM LEIDEN LEIDEN |
| patch_camelyon | 0.068 | 0.068 | 0.082 | 0.062 | 0.090 (LEIDEN) | LEIDEN SPHERE LEIDEN |
| patent_cpc | 0.098 | 0.090 | 0.118 | 0.084 | 0.129 (UMAP-HDBSCAN) | LEIDEN LEIDEN UMAP-HDBSCAN |
| pavia_university | 0.423 | 0.423 | 0.441 | 0.426 | 0.426 (GMM) | SPHERE GMM UMAP-HDBSCAN |
| pendigits | 0.681 | 0.590 | 0.604 | 0.553 | 0.722 (LEIDEN) | GMM HDBSCAN SPHERE |
| plant_seedlings_aarhus | 0.243 | 0.243 | 0.273 | 0.229 | 0.311 (UMAP-GMM) | UMAP-GMM LEIDEN SPHERE |
| pubmed_rct | 0.007 | 0.007 | 0.019 | 0.007 | 0.019 (LEIDEN) | LEIDEN LEIDEN LEIDEN |
| qanta_category | 0.392 | 0.427 | 0.410 | 0.400 | 0.416 (LEIDEN) | LEIDEN KMEANS SPECTRAL |
| raisin | 0.237 | 0.088 | 0.192 | 0.141 | 0.293 (KMEANS) | WARD WARD HDBSCAN |
| reddit | 0.234 | 0.233 | 0.494 | 0.221 | 0.512 (UMAP-HDBSCAN) | KMEANS KMEANS UMAP-HDBSCAN |
| reuters_r8 | 0.474 | 0.500 | 0.519 | 0.500 | 0.610 (UMAP-HDBSCAN) | SPHERE GMM UMAP-HDBSCAN |
| rice | 0.673 | 0.673 | 0.654 | 0.309 | 0.679 (KMEANS) | WARD SHAPES WARD |
| rock_paper_scissors | 0.177 | 0.181 | 0.193 | 0.198 | 0.226 (UMAP-GMM) | SPHERE SPHERE SPHERE |
| room_occupancy | 0.759 | 0.771 | 0.771 | 0.303 | 0.784 (KMEANS) | HDBSCAN HDBSCAN HDBSCAN |
| rs_c11 | 0.601 | 0.601 | 0.725 | 0.458 | 0.725 (LEIDEN) | LEIDEN LEIDEN LEIDEN |
| rsi_cb256 | 0.346 | 0.283 | 0.310 | 0.324 | 0.389 (UMAP-GMM) | SPHERE LEIDEN SPHERE |
| rsscn7 | 0.596 | 0.524 | 0.624 | 0.522 | 0.640 (LEIDEN) | LEIDEN GMM LEIDEN |
| rt_iot | 0.210 | 0.210 | 0.132 | 0.603 | 0.603 (GMM) | SHAPES SHAPES WARD |
| scene15 | 0.562 | 0.562 | 0.599 | 0.360 | 0.653 (KMEANS) | UMAP-GMM KMEANS UMAP-GMM |
| scienceqa_topic | 0.468 | 0.528 | 0.428 | 0.443 | 0.501 (SPHERE) | LEIDEN KMEANS GRAPH |
| scotus_issue | 0.167 | 0.180 | 0.213 | 0.167 | 0.229 (LEIDEN) | LEIDEN LEIDEN SPHERE |
| sdss | 0.223 | 0.584 | 0.207 | 0.147 | 0.584 (HDBSCAN) | KMEANS KMEANS GMM |
| searchsnippets | 0.308 | 0.287 | 0.403 | 0.313 | 0.443 (KMEANS) | LEIDEN UMAP-HDBSCAN UMAP-HDBSCAN |
| ships_in_satellite | 0.143 | 0.113 | 0.044 | 0.149 | 0.335 (SHAPES) | LEIDEN SPECTRAL SPECTRAL |
| siri_whu | 0.344 | 0.295 | 0.525 | 0.303 | 0.515 (LEIDEN) | UMAP-GMM LEIDEN LEIDEN |
| soybean_insects | 0.139 | 0.151 | 0.147 | 0.152 | 0.199 (SPHERE) | LEIDEN LEIDEN UMAP-GMM |
| stackexchange | 0.088 | 0.103 | 0.161 | 0.110 | 0.336 (UMAP-HDBSCAN) | SPHERE LEIDEN SPHERE |
| stackoverflow | 0.214 | 0.194 | 0.494 | 0.177 | 0.505 (UMAP-HDBSCAN) | KMEANS UMAP-HDBSCAN UMAP-HDBSCAN |
| stl10 | 0.912 | 0.912 | 0.935 | 0.781 | 0.963 (UMAP-GMM) | LEIDEN UMAP-GMM KMEANS |
| svhn | 0.027 | 0.019 | 0.102 | 0.019 | 0.107 (LEIDEN) | LEIDEN LEIDEN UMAP-GMM |
| tf_flowers | 0.678 | 0.678 | 0.684 | 0.627 | 0.699 (LEIDEN) | LEIDEN LEIDEN KMEANS |
| trashnet | 0.422 | 0.422 | 0.442 | 0.389 | 0.448 (LEIDEN) | LEIDEN LEIDEN UMAP-HDBSCAN |
| trec | 0.121 | 0.123 | 0.153 | 0.123 | 0.148 (LEIDEN) | LEIDEN GMM LEIDEN |
| tweet_topic | 0.349 | 0.349 | 0.349 | 0.348 | 0.348 (GMM) | GMM SPHERE GMM |
| twitter_financial_topic | 0.106 | 0.086 | 0.186 | 0.110 | 0.186 (LEIDEN) | LEIDEN LEIDEN LEIDEN |
| urban_land_cover | 0.061 | 0.061 | 0.082 | 0.054 | 0.120 (UMAP-GMM) | SPHERE SPECTRAL UMAP-HDBSCAN |
| usps | 0.467 | 0.496 | 0.610 | 0.472 | 0.695 (LEIDEN) | LEIDEN LEIDEN SPHERE |
| ustc_smoke_rs | 0.192 | 0.163 | 0.264 | 0.163 | 0.299 (LEIDEN) | LEIDEN GMM UMAP-HDBSCAN |
| vegetables_bd | 0.859 | 0.796 | 0.785 | 0.785 | 0.859 (HDBSCAN) | GMM GMM GMM |
| whu_rs19 | 0.789 | 0.890 | 0.913 | 0.431 | 0.913 (SPECTRAL) | SPECTRAL SPECTRAL SPECTRAL |
| wireless_indoor | 0.835 | 0.854 | 0.863 | 0.893 | 0.896 (GRAPH) | GRAPH SHAPES SHAPES |
| yahoo | 0.056 | 0.056 | 0.199 | 0.054 | 0.212 (LEIDEN) | UMAP-GMM LEIDEN UMAP-GMM |
| zhengmix4eq | 0.924 | 0.924 | 0.924 | 0.760 | 0.924 (SPHERE) | GMM SPHERE SPHERE |
