# ML2DAC on test 10's data: exploratory, not pre-registered, run after test 10's results were known

> This comparison was NOT in PREREGISTRATION.md. It was planned and run after test 10's results (RESULTS.md) were known, decides nothing, and must not be reported as a confirmatory test. Test 10's data, samples and scoring are reused unchanged; only ML2DAC is new.

## What was run

- **ML2DAC**: github.com/tschechlovdev/ml2dac, branch `main`, commit `1e12f84eb04184c9bbbc9458bab2de4f56b5c71b`: the authors' modernised Python 3.11+ re-implementation. It is NOT the paper's exact code (that is the `paper` branch: Python 3.9, scikit-learn 0.24, SMAC 1.4). Differences the authors list: Optuna TPE instead of SMAC, the meta-knowledge rebuilt by the library from the paper's 78 synthetic meta-datasets (not a bit-exact copy of the paper's), search-space pruning user-set instead of meta-learned.
- **Meta-knowledge**: `src/ml2dac/data/paper_mkr.json.gz` as shipped (sha256 `a9c269013f030d3a762de614fc35a0ad03de2763172d53595c3f5403c7648877`), nothing built or trained here.
- **Settings**: the README's `--preset paper` (SIGMOD '23 application settings): CVI predicted by the meta-knowledge's random forest (`cvi=auto`), 50 warm starts from the 1 most similar meta-dataset, search space limited to the warm starts' algorithms, k up to min(200, n // 2) (= 200 here), clustering on a standardised copy, Optuna TPE, seed 0. No labels are used (the preset's `max(k, true k + 2)` floor was dropped: it needs labels, and 200 > 20 anyway).
- **Budget per sample**: 100 trials or 300 s, whichever came first (ML2DAC's own time limit, checked between trials; the paper allowed 2 h, the preset 15 min); a worker still running after 900 s is killed (one group). 30 samples in parallel, one BLAS thread each.
- **Samples and scoring**: exactly run10.py's: 240 samples (3 of 800 per dataset, seeds 0-2), answer spread to all points by 1-nearest neighbour, ARI on all points, mean of the 3 samples. Comparison columns are read from raw10.json (test 10's run); nothing else was re-run.
- **Versions** (ML2DAC venv): python 3.11.10, ml2dac 1.0.0, scikit-learn 1.6.1, numpy 2.4.6, scipy 1.17.1, pandas 3.1.2, optuna 5.1.0, hdbscan 0.8.44, pymfe 0.4.4.

## Results (ARI; paired bootstrap 95% CI, 4,000 resamples, seed 0)

| Data | Compared with | ML2DAC | Other | ML2DAC - other [95% CI] | wins / losses | Reading |
|---|---|---:|---:|---:|---|---|
| real data (40) | PICKER v5 | 0.144 | 0.308 | -0.164 [-0.221, -0.110] | 6 / 33 | ML2DAC worse |
| real data (40) | GMM + BIC | 0.144 | 0.285 | -0.141 [-0.201, -0.082] | 5 / 35 | ML2DAC worse |
| real data (40) | alone: LEIDEN | 0.144 | 0.286 | -0.142 [-0.182, -0.104] | 7 / 32 | ML2DAC worse |
| real data (40) | alone: SPHERE | 0.144 | 0.290 | -0.146 [-0.209, -0.083] | 7 / 32 | ML2DAC worse |
| shapes (40) | PICKER v5 | 0.382 | 0.898 | -0.515 [-0.604, -0.423] | 0 / 38 | ML2DAC worse |
| shapes (40) | GMM + BIC | 0.382 | 0.641 | -0.258 [-0.365, -0.148] | 7 / 31 | ML2DAC worse |
| shapes (40) | alone: LEIDEN | 0.382 | 0.370 | +0.013 [-0.077, +0.109] | 16 / 22 | no clear difference |
| shapes (40) | alone: SPHERE | 0.382 | 0.360 | +0.023 [-0.056, +0.104] | 22 / 18 | no clear difference |

Context (means only, from raw10.json): 
- real data: ML2DAC 0.144, ClustRecNet 0.126, TabClustPFN 0.219, perfect pick 0.379
- shapes: ML2DAC 0.382, ClustRecNet 0.637, TabClustPFN 0.510, perfect pick 0.914

## What ML2DAC chose (over all samples)

- real data: CVI silhouette 91, cop 20, calinski_harabasz 9; algorithm kmeans 43, birch 39, agglomerative 15, meanshift 8, spectral 8, gmm 5, dbscan 1, minibatch_kmeans 1; groups found, median 18
- shapes: CVI dunn 65, dbcv 28, cop 23, calinski_harabasz 4; algorithm dbscan 47, agglomerative 23, birch 19, spectral 12, kmeans 10, meanshift 3, affinity_propagation 3, gmm 3; groups found, median 12

## Budget use and failures

- Wall time of the whole ML2DAC run: 18.1 min (30 in parallel).
- Per sample: median 112 s (max 325 s), median 40 CPU-seconds; trials done median 100 of 100; 16 of 240 successful samples stopped at the 300 s limit.
- Failures (scored as one group, ARI 0): 0 of 240 samples.

## Per dataset (ARI)

| Dataset | kind | n | groups | ML2DAC | ML2DAC chose (algorithm / CVI, 3 samples) | v5 | GMM + BIC | Leiden | Sphere |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| hipparcos_spectral_class | real | 20,000 | 6 | 0.072 | meanshift/silhouette; spectral/cop; kmeans/silhouette | 0.213 | 0.179 | 0.208 | 0.211 |
| mhealth_activity | real | 20,000 | 12 | 0.008 | meanshift/silhouette; birch/silhouette; kmeans/silhouette | 0.279 | 0.279 | 0.284 | 0.268 |
| harth_activity | real | 20,000 | 12 | 0.253 | dbscan/cop; kmeans/cop; spectral/cop | 0.612 | 0.440 | 0.225 | 0.228 |
| tiselac_landcover | real | 20,000 | 9 | 0.126 | meanshift/silhouette; birch/calinski_harabasz; kmeans/cop | 0.321 | 0.224 | 0.321 | 0.393 |
| selfback_activity | real | 20,000 | 9 | 0.044 | kmeans/cop; spectral/cop; birch/silhouette | 0.110 | 0.167 | 0.145 | 0.148 |
| botswana_hyperspectral | real | 3,248 | 14 | 0.108 | spectral/cop; birch/silhouette; birch/silhouette | 0.290 | 0.273 | 0.469 | 0.290 |
| fermi_4fgl_class | real | 4,253 | 5 | 0.129 | kmeans/cop; spectral/cop; spectral/cop | 0.093 | 0.152 | 0.081 | 0.121 |
| hyrank_dioni | real | 19,257 | 12 | 0.047 | meanshift/silhouette; agglomerative/silhouette; agglomerative/silhouette | 0.342 | 0.342 | 0.229 | 0.288 |
| osha_event_type | real | 4,077 | 7 | 0.029 | birch/silhouette; birch/silhouette; birch/silhouette | 0.225 | 0.225 | 0.196 | 0.192 |
| nhtsa_component | real | 6,685 | 4 | 0.041 | birch/silhouette; birch/silhouette; agglomerative/silhouette | 0.442 | 0.577 | 0.442 | 0.534 |
| youtube_category | real | 10,428 | 12 | 0.040 | birch/silhouette; birch/silhouette; birch/silhouette | 0.190 | 0.190 | 0.184 | 0.142 |
| xglue_news_category | real | 20,000 | 8 | 0.186 | kmeans/silhouette; kmeans/silhouette; kmeans/silhouette | 0.230 | 0.295 | 0.230 | 0.467 |
| no_robots_category | real | 9,808 | 9 | 0.106 | kmeans/silhouette; kmeans/cop; kmeans/silhouette | 0.236 | 0.291 | 0.236 | 0.241 |
| cve_cwe_type | real | 20,000 | 10 | 0.062 | birch/silhouette; birch/silhouette; birch/silhouette | 0.466 | 0.466 | 0.336 | 0.456 |
| opentrivia_category | real | 20,000 | 12 | 0.119 | birch/silhouette; kmeans/silhouette; birch/silhouette | 0.206 | 0.206 | 0.362 | 0.180 |
| yc_industry | real | 4,992 | 7 | 0.148 | kmeans/calinski_harabasz; kmeans/calinski_harabasz; minibatch_kmeans/calinski_harabasz | 0.140 | 0.195 | 0.140 | 0.195 |
| recipe_dish_type | real | 20,000 | 11 | 0.140 | kmeans/calinski_harabasz; kmeans/silhouette; spectral/calinski_harabasz | 0.141 | 0.198 | 0.141 | 0.215 |
| student_question_subject | real | 20,000 | 4 | 0.183 | kmeans/silhouette; kmeans/silhouette; kmeans/silhouette | 0.485 | 0.485 | 0.263 | 0.463 |
| icd10_chapter | real | 20,000 | 12 | 0.250 | kmeans/silhouette; birch/silhouette; kmeans/silhouette | 0.368 | 0.462 | 0.368 | 0.448 |
| sib200_topic | real | 1,004 | 7 | 0.201 | kmeans/silhouette; kmeans/silhouette; kmeans/silhouette | 0.366 | 0.277 | 0.366 | 0.244 |
| osdg_sdg | real | 20,000 | 16 | 0.360 | kmeans/silhouette; kmeans/silhouette; kmeans/silhouette | 0.102 | 0.102 | 0.333 | 0.086 |
| shopify_category | real | 20,000 | 16 | 0.034 | kmeans/calinski_harabasz; kmeans/silhouette; birch/silhouette | 0.048 | 0.015 | 0.045 | 0.011 |
| acm_ccs | real | 20,000 | 10 | 0.129 | kmeans/silhouette; kmeans/silhouette; kmeans/calinski_harabasz | 0.204 | 0.139 | 0.204 | 0.131 |
| resume_category | real | 2,167 | 19 | 0.383 | birch/silhouette; gmm/silhouette; spectral/silhouette | 0.358 | 0.158 | 0.358 | 0.148 |
| ccsn_clouds | real | 2,526 | 11 | 0.040 | birch/silhouette; birch/silhouette; birch/silhouette | 0.150 | 0.105 | 0.150 | 0.115 |
| pavement_surfaces | real | 1,000 | 10 | 0.044 | agglomerative/silhouette; birch/silhouette; birch/silhouette | 0.374 | 0.238 | 0.374 | 0.230 |
| domars16k_landforms | real | 16,150 | 15 | 0.276 | kmeans/silhouette; kmeans/silhouette; kmeans/silhouette | 0.259 | 0.109 | 0.259 | 0.112 |
| damage_social | real | 5,847 | 6 | 0.102 | gmm/silhouette; kmeans/silhouette; birch/silhouette | 0.312 | 0.367 | 0.278 | 0.312 |
| recycling_ddg | real | 2,957 | 11 | 0.386 | gmm/silhouette; agglomerative/cop; gmm/silhouette | 0.522 | 0.237 | 0.522 | 0.271 |
| nffa_sem | real | 20,000 | 8 | 0.030 | birch/silhouette; agglomerative/silhouette; kmeans/silhouette | 0.223 | 0.177 | 0.223 | 0.164 |
| phytoplankton | real | 6,814 | 12 | 0.297 | agglomerative/cop; agglomerative/cop; agglomerative/cop | 0.414 | 0.414 | 0.575 | 0.459 |
| bd_herbal_plants | real | 1,790 | 8 | 0.596 | kmeans/silhouette; birch/silhouette; kmeans/silhouette | 0.747 | 0.639 | 0.747 | 0.764 |
| water_hyacinth | real | 1,787 | 4 | 0.246 | birch/silhouette; birch/silhouette; agglomerative/silhouette | 0.368 | 0.385 | 0.335 | 0.455 |
| ign_france_aerial | real | 20,000 | 4 | 0.049 | birch/silhouette; birch/silhouette; birch/silhouette | 0.748 | 0.688 | 0.530 | 0.748 |
| mineral_species | real | 7,920 | 12 | 0.015 | agglomerative/cop; agglomerative/cop; agglomerative/cop | 0.161 | 0.105 | 0.161 | 0.065 |
| defungi | real | 9,055 | 5 | 0.123 | kmeans/silhouette; meanshift/silhouette; meanshift/silhouette | 0.081 | 0.132 | 0.081 | 0.180 |
| malaysian_fish | real | 4,889 | 5 | 0.001 | meanshift/silhouette; meanshift/silhouette; agglomerative/cop | 0.010 | 0.007 | 0.018 | 0.010 |
| hurricane_damage | real | 9,995 | 2 | 0.013 | birch/silhouette; birch/silhouette; birch/silhouette | 0.232 | 0.399 | 0.165 | 0.494 |
| sorghum_weeds | real | 4,312 | 3 | 0.187 | kmeans/calinski_harabasz; birch/silhouette; birch/silhouette | 0.824 | 0.778 | 0.454 | 0.824 |
| jute_pest | real | 7,136 | 17 | 0.148 | agglomerative/silhouette; kmeans/silhouette; gmm/silhouette | 0.412 | 0.289 | 0.412 | 0.288 |
| synth10000 | shape | 2,000 | 6 | 0.393 | dbscan/dunn; meanshift/dunn; meanshift/dbcv | 0.995 | 0.552 | 0.526 | 0.646 |
| synth10001 | shape | 2,000 | 24 | 0.678 | dbscan/dunn; dbscan/dunn; agglomerative/dunn | 0.991 | 0.560 | 0.951 | 0.568 |
| synth10002 | shape | 2,000 | 3 | 0.290 | affinity_propagation/calinski_harabasz; affinity_propagation/calinski_harabasz; affinity_propagation/calinski_harabasz | 0.724 | 0.573 | 0.228 | 0.275 |
| synth10004 | shape | 2,000 | 46 | 0.667 | dbscan/dunn; dbscan/dunn; dbscan/dunn | 0.988 | 0.271 | 0.731 | 0.304 |
| synth10006 | shape | 2,000 | 3 | 0.014 | agglomerative/dunn; agglomerative/dunn; agglomerative/dunn | 0.996 | 0.642 | 0.158 | 0.190 |
| synth10007 | shape | 2,000 | 4 | 0.022 | agglomerative/dunn; birch/dunn; agglomerative/dunn | 0.762 | 0.520 | 0.236 | 0.279 |
| synth10008 | shape | 2,000 | 4 | 0.999 | dbscan/dbcv; dbscan/dbcv; dbscan/dbcv | 1.000 | 1.000 | 0.462 | 0.960 |
| synth10009 | shape | 2,000 | 6 | 0.248 | meanshift/dbcv; spectral/dbcv; spectral/dbcv | 0.884 | 0.920 | 0.542 | 0.558 |
| synth10010 | shape | 2,000 | 2 | 0.011 | birch/dbcv; agglomerative/dbcv; birch/dbcv | 0.937 | 0.997 | 0.192 | 0.189 |
| synth10011 | shape | 2,000 | 4 | 1.000 | dbscan/cop; birch/dbcv; birch/dbcv | 1.000 | 1.000 | 0.451 | 0.459 |
| synth10012 | shape | 2,000 | 2 | 0.249 | dbscan/cop; birch/cop; agglomerative/dunn | 0.930 | 0.416 | 0.112 | 0.113 |
| synth10013 | shape | 2,000 | 3 | 0.755 | dbscan/dunn; dbscan/dunn; dbscan/dunn | 1.000 | 1.000 | 0.226 | 0.363 |
| synth10014 | shape | 2,000 | 10 | 0.574 | dbscan/dunn; dbscan/dunn; dbscan/dunn | 0.910 | 0.936 | 0.662 | 0.758 |
| synth10015 | shape | 2,000 | 3 | 0.024 | spectral/dbcv; spectral/dbcv; spectral/dbcv | 0.845 | 0.715 | 0.390 | 0.531 |
| synth10016 | shape | 2,000 | 2 | 0.014 | spectral/dbcv; spectral/dbcv; spectral/dbcv | 0.916 | 0.951 | 0.179 | 0.199 |
| synth10017 | shape | 2,000 | 3 | 0.332 | kmeans/cop; spectral/dbcv; spectral/dbcv | 0.980 | 0.979 | 0.156 | 0.238 |
| synth10018 | shape | 2,000 | 3 | 0.538 | birch/cop; birch/cop; kmeans/calinski_harabasz | 0.781 | 0.447 | 0.209 | 0.248 |
| synth10019 | shape | 2,000 | 6 | 0.570 | dbscan/cop; dbscan/cop; kmeans/cop | 1.000 | 1.000 | 0.410 | 0.500 |
| synth10020 | shape | 2,000 | 10 | 0.695 | dbscan/dunn; agglomerative/dunn; dbscan/dunn | 0.996 | 0.979 | 0.798 | 0.891 |
| synth10021 | shape | 2,000 | 25 | 0.845 | agglomerative/dunn; dbscan/dunn; dbscan/dunn | 0.995 | 0.470 | 0.984 | 0.487 |
| synth10022 | shape | 2,000 | 4 | 0.234 | birch/cop; spectral/cop; kmeans/cop | 0.887 | 0.269 | 0.140 | 0.130 |
| synth10023 | shape | 2,000 | 4 | 0.719 | dbscan/dunn; dbscan/dunn; dbscan/dunn | 1.000 | 1.000 | 0.137 | 0.160 |
| synth10024 | shape | 2,000 | 3 | 0.713 | dbscan/dunn; dbscan/dunn; dbscan/dunn | 0.821 | 0.847 | 0.199 | 0.577 |
| synth10025 | shape | 2,000 | 5 | 0.297 | dbscan/cop; dbscan/dunn; spectral/dbcv | 0.548 | 0.548 | 0.296 | 0.268 |
| synth10026 | shape | 2,000 | 4 | 0.128 | agglomerative/dunn; agglomerative/dunn; dbscan/dunn | 0.998 | 0.998 | 0.332 | 0.308 |
| synth10027 | shape | 2,000 | 2 | 0.006 | kmeans/dunn; gmm/dunn; kmeans/dunn | 0.971 | 0.249 | 0.081 | 0.064 |
| synth10028 | shape | 2,000 | 2 | 0.013 | birch/dunn; agglomerative/dunn; birch/dunn | 0.995 | 0.170 | 0.135 | -0.000 |
| synth10029 | shape | 2,000 | 3 | 0.031 | birch/dunn; birch/dunn; agglomerative/dunn | 0.753 | 0.158 | 0.123 | 0.001 |
| synth10030 | shape | 2,000 | 28 | 0.658 | dbscan/dunn; dbscan/dunn; dbscan/dunn | 1.000 | 0.331 | 0.988 | 0.448 |
| synth10031 | shape | 2,000 | 2 | 0.815 | dbscan/dbcv; dbscan/dunn; dbscan/dunn | 1.000 | 0.257 | 0.157 | 0.235 |
| synth10032 | shape | 2,000 | 3 | 0.130 | dbscan/dbcv; kmeans/cop; dbscan/cop | 0.865 | 0.119 | 0.068 | 0.055 |
| synth10033 | shape | 2,000 | 8 | 0.343 | dbscan/dbcv; dbscan/dbcv; dbscan/dbcv | 0.930 | 0.925 | 0.785 | 0.632 |
| synth10034 | shape | 2,000 | 4 | 0.675 | birch/cop; dbscan/cop; dbscan/cop | 0.977 | 0.984 | 0.507 | 0.511 |
| synth10035 | shape | 2,000 | 3 | 0.137 | dbscan/cop; kmeans/cop; agglomerative/dunn | 0.719 | 0.719 | 0.137 | 0.178 |
| synth10036 | shape | 2,000 | 22 | 0.279 | agglomerative/dunn; agglomerative/dunn; agglomerative/dunn | 0.934 | 0.548 | 0.910 | 0.476 |
| synth10037 | shape | 2,000 | 3 | 0.008 | birch/dunn; gmm/dunn; birch/dunn | 0.174 | 0.174 | 0.110 | 0.106 |
| synth10038 | shape | 2,000 | 5 | 0.912 | kmeans/cop; birch/cop; kmeans/cop | 0.950 | 0.950 | 0.550 | 0.591 |
| synth10039 | shape | 2,000 | 2 | 0.007 | gmm/dunn; birch/dbcv; agglomerative/dbcv | 0.946 | 0.231 | 0.082 | 0.069 |
| synth10040 | shape | 2,000 | 4 | 0.250 | agglomerative/dunn; dbscan/dunn; agglomerative/dunn | 0.864 | 0.951 | 0.245 | 0.643 |
| synth10041 | shape | 2,000 | 3 | 0.025 | birch/dunn; agglomerative/dunn; agglomerative/dunn | 0.941 | 0.268 | 0.206 | 0.193 |
