# Test 4 results (real data, 4 kinds; plan in PREREGISTRATION.md, committed before the run)

19 datasets, 17 families. ARI on all points, mean of 3 samples of 800 points; family-weighted.

## Pre-registered hypotheses (paired bootstrap over families, 4,000 resamples)

| | Comparison | OURS | other | Difference [95% CI] | Verdict |
|---|---|---:|---:|---:|---|
| H1 | OURS vs GMM + BIC | 0.418 | 0.504 | -0.086 [-0.180, -0.005] | **worse** |
| H2 | OURS vs TabClustPFN | 0.418 | 0.385 | +0.034 [-0.119, +0.198] | not significant |
| H3 | OURS vs HDBSCAN | 0.418 | 0.288 | +0.130 [+0.049, +0.219] | **better** |
| H4 | OURS vs Ensemble (test 2) | 0.418 | 0.228 | +0.190 [+0.061, +0.317] | **better** |

Claim rule (H1 and H2 both better): **NOT MET**

## Every method (family-weighted mean ARI) and by kind (secondary)

| Method | All | cytometry | image (CLIP) | image (CLIP, HF mirror) | scRNA-seq | text (mpnet) |
|---|---:|---:|---:|---:|---:|---:|
| OURS | 0.418 | 0.418 | 0.629 | 0.028 | 0.630 | 0.197 |
| GMM + BIC | 0.504 | 0.594 | 0.553 | 0.242 | 0.698 | 0.358 |
| TabClustPFN | 0.385 | 0.677 | 0.225 | 0.093 | 0.505 | 0.283 |
| HDBSCAN | 0.288 | 0.251 | 0.642 | 0.025 | 0.337 | 0.035 |
| Ensemble (test 2) | 0.228 | 0.501 | 0.220 | 0.160 | 0.262 | 0.019 |
| Main model alone | 0.256 | 0.441 | 0.207 | 0.129 | 0.446 | 0.020 |
| s1 + TTA | 0.201 | 0.398 | 0.174 | 0.164 | 0.277 | 0.045 |

Cytometry with all cells kept (secondary): levine32_H1_allcells: OURS 0.030, GMM 0.068, TabClustPFN 0.074, levine13_allcells: OURS 0.119, GMM 0.083, TabClustPFN 0.115, samusik01_allcells: OURS 0.193, GMM 0.151, TabClustPFN 0.251

OURS chose: blur 0.35 + HDBSCAN (14), blur 0.35 + s1 (10), blur 0.2 + s1 (9), blur 0.05 + GMM + BIC (4), blur 0.1 + GMM + BIC (4), blur 0.2 + mean shift (3), blur 0.0 + s1 (3), blur 0.05 + s1 (2), blur 0.2 + GMM + BIC (2), blur 0.35 + GMM + BIC (2), blur 0.05 + k-means (1), blur 0.35 + k-means (1), blur 0.05 + spectral (1), blur 0.2 + k-means (1)

## Every dataset

| Dataset | kind | n | OURS | GMM + BIC | TabClustPFN | HDBSCAN | Ensemble (test 2) | Main model alone | s1 + TTA |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| levine32_H1 | cytometry | 20,000 | 0.177 | 0.620 | 0.867 | 0.073 | 0.353 | 0.215 | 0.347 |
| levine32_H1_allcells | secondary: cytometry (secondary: unassigned kept) | 20,000 | 0.030 | 0.068 | 0.074 | 0.010 | 0.053 | 0.026 | -0.018 |
| levine13 | cytometry | 20,000 | 0.645 | 0.607 | 0.635 | 0.552 | 0.648 | 0.565 | 0.648 |
| levine13_allcells | secondary: cytometry (secondary: unassigned kept) | 20,000 | 0.119 | 0.083 | 0.115 | 0.038 | 0.133 | 0.128 | 0.007 |
| samusik01 | cytometry | 20,000 | 0.431 | 0.556 | 0.528 | 0.129 | 0.501 | 0.542 | 0.198 |
| samusik01_allcells | secondary: cytometry (secondary: unassigned kept) | 20,000 | 0.193 | 0.151 | 0.251 | 0.031 | 0.171 | 0.152 | 0.107 |
| zhengmix4eq | scRNA-seq | 3,994 | 0.644 | 0.760 | 0.782 | 0.235 | 0.573 | 0.472 | 0.569 |
| koh2016 | scRNA-seq | 531 | 0.873 | 0.770 | 0.155 | 0.794 | 0.515 | 0.837 | 0.364 |
| kolodziejczyk | scRNA-seq | 704 | 0.536 | 0.625 | 0.425 | 0.593 | -0.006 | 0.424 | -0.007 |
| cellbench3 | scRNA-seq | 1,401 | 0.482 | 0.408 | 0.472 | 0.022 | 0.000 | 0.014 | 0.000 |
| cellbench5 | scRNA-seq | 3,918 | 0.616 | 0.928 | 0.691 | 0.042 | 0.226 | 0.482 | 0.460 |
| cifar10 | image (CLIP) | 10,000 | 0.655 | 0.527 | 0.271 | 0.664 | 0.031 | 0.052 | 0.072 |
| stl10 | image (CLIP) | 13,000 | 0.893 | 0.781 | 0.088 | 0.876 | 0.174 | 0.277 | 0.226 |
| imagenette | image (CLIP) | 13,394 | 0.917 | 0.880 | 0.048 | 0.957 | 0.191 | 0.163 | 0.151 |
| pets | image (CLIP) | 7,390 | 0.128 | 0.146 | 0.244 | 0.003 | 0.040 | 0.000 | 0.045 |
| coil20 | image (CLIP) | 1,440 | 0.553 | 0.430 | 0.472 | 0.712 | 0.665 | 0.543 | 0.376 |
| agnews | text (mpnet) | 7,600 | 0.273 | 0.463 | 0.253 | 0.021 | 0.010 | 0.038 | 0.000 |
| bbcnews | text (mpnet) | 2,225 | 0.017 | 0.574 | 0.363 | 0.004 | 0.065 | 0.006 | 0.200 |
| dbpedia | text (mpnet) | 20,000 | 0.342 | 0.262 | 0.340 | 0.004 | 0.001 | 0.028 | 0.000 |
| eurosat | image (CLIP, HF mirror) | 20,000 | 0.028 | 0.242 | 0.093 | 0.025 | 0.160 | 0.129 | 0.164 |
| stackoverflow | text (mpnet) | 20,000 | 0.105 | 0.177 | 0.099 | 0.064 | 0.020 | 0.004 | 0.026 |
| searchsnippets | text (mpnet) | 12,340 | 0.248 | 0.313 | 0.362 | 0.079 | 0.000 | 0.022 | 0.000 |
