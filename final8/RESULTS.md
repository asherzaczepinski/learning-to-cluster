# Test 8 results (plan in PREREGISTRATION.md, committed and pushed before any download)

29 fresh real datasets, 40 fresh synthetic shape datasets; ARI on all points, mean of 3 samples of 800.

| | Question | Picker | Other | Difference [95% CI] | Verdict |
|---|---|---:|---:|---:|---|
| H1 | better than GMM on real data | 0.418 | 0.376 | +0.042 [+0.000, +0.088] | **better** |
| H2 | better than GMM on fresh shapes | 0.865 | 0.595 | +0.270 [+0.178, +0.371] | **better** |
| H3 | better than ClustRecNet on real data | 0.418 | 0.214 | +0.203 [+0.144, +0.263] | **better** |
| H4 | not worse than GMM on real data (margin 0.05) | | | +0.042 [+0.000, +0.088] | **not worse** |

**Claim met: beats the Gaussian mixture on fresh real data with 2-20 groups and on shapes. Beats an existing published picker (ClustRecNet).**

## Every method (secondary)

| Method | Real | Shapes |
|---|---:|---:|
| PICKER | 0.418 | 0.865 |
| GMM + BIC | 0.376 | 0.595 |
| ClustRecNet | 0.214 | 0.621 |
| TabClustPFN | 0.263 | 0.556 |
| alone: SPHERE | 0.365 | 0.390 |
| alone: HDBSCAN | 0.238 | 0.703 |
| alone: SHAPES | 0.145 | 0.867 |
| alone: GRAPH | 0.313 | 0.368 |
| perfect pick | 0.457 | 0.884 |

## Real datasets (ARI)

| Dataset | n | groups | PICKER | picks | GMM + BIC | ClustRecNet | TabClustPFN | best option | perfect |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| trashnet | 5,048 | 6 | 0.422 | GRAPH GRAPH GRAPH | 0.389 | -0.000 | 0.379 | 0.425 | 0.471 |
| fmd_materials | 1,000 | 10 | 0.294 | GMM HDBSCAN SPHERE | 0.330 | 0.305 | 0.034 | 0.330 | 0.343 |
| kth_tips | 810 | 10 | 0.786 | GRAPH GMM GRAPH | 0.815 | 0.747 | 0.122 | 0.815 | 0.832 |
| scene15 | 4,461 | 15 | 0.562 | GRAPH GRAPH GRAPH | 0.360 | 0.497 | 0.368 | 0.562 | 0.562 |
| intel_scenes | 17,016 | 6 | 0.675 | SPHERE GRAPH GMM | 0.625 | 0.362 | 0.573 | 0.673 | 0.685 |
| whu_rs19 | 1,005 | 19 | 0.789 | HDBSCAN HDBSCAN HDBSCAN | 0.431 | 0.526 | 0.035 | 0.890 | 0.892 |
| galaxy10_decals | 17,675 | 10 | 0.052 | GRAPH GMM GRAPH | 0.103 | 0.000 | 0.109 | 0.113 | 0.135 |
| kvasir_v2 | 7,988 | 8 | 0.249 | GMM GMM GRAPH | 0.290 | 0.189 | 0.336 | 0.290 | 0.290 |
| rsscn7 | 2,800 | 7 | 0.596 | GRAPH GRAPH GRAPH | 0.522 | 0.199 | 0.479 | 0.596 | 0.596 |
| siri_whu | 2,394 | 12 | 0.344 | HDBSCAN GMM GRAPH | 0.303 | 0.177 | 0.271 | 0.303 | 0.344 |
| kather2016 | 5,000 | 8 | 0.283 | GMM HDBSCAN GMM | 0.333 | 0.001 | 0.183 | 0.333 | 0.335 |
| brain_tumor_mri | 7,013 | 4 | 0.244 | GRAPH SPHERE GRAPH | 0.304 | 0.042 | 0.177 | 0.304 | 0.324 |
| deepweeds | 8,403 | 8 | 0.158 | GMM SPHERE GMM | 0.150 | 0.069 | 0.157 | 0.150 | 0.158 |
| fashion_master | 20,000 | 4 | 0.364 | GRAPH GRAPH GRAPH | 0.466 | 0.109 | 0.321 | 0.555 | 0.628 |
| massive_scenario | 16,432 | 18 | 0.265 | GRAPH GRAPH GRAPH | 0.267 | 0.129 | 0.117 | 0.274 | 0.299 |
| mtop_domain | 20,000 | 11 | 0.663 | GRAPH GRAPH HDBSCAN | 0.427 | 0.648 | 0.054 | 0.673 | 0.673 |
| medical_abstracts | 11,227 | 5 | 0.144 | HDBSCAN GMM SPHERE | 0.125 | 0.076 | 0.088 | 0.160 | 0.162 |
| reuters_r8 | 7,595 | 8 | 0.474 | GMM SPHERE GMM | 0.500 | 0.178 | 0.390 | 0.508 | 0.534 |
| patent_cpc | 20,000 | 9 | 0.108 | SPHERE SPHERE GMM | 0.084 | 0.000 | 0.070 | 0.098 | 0.108 |
| scotus_issue | 7,800 | 13 | 0.178 | SPHERE GMM GMM | 0.167 | 0.160 | 0.193 | 0.186 | 0.193 |
| bitext_support | 20,000 | 11 | 0.581 | HDBSCAN GMM HDBSCAN | 0.573 | 0.608 | 0.283 | 0.623 | 0.623 |
| code_language | 20,000 | 6 | 0.454 | SPHERE GMM GMM | 0.457 | 0.010 | 0.600 | 0.457 | 0.457 |
| language_id | 9,333 | 20 | 0.836 | HDBSCAN HDBSCAN HDBSCAN | 0.464 | 0.706 | 0.331 | 0.878 | 0.878 |
| nigeria_news | 5,317 | 6 | 0.511 | GMM GMM SPHERE | 0.520 | 0.047 | 0.270 | 0.520 | 0.520 |
| pavia_university | 20,000 | 9 | 0.423 | GMM SPHERE GMM | 0.426 | 0.033 | 0.078 | 0.426 | 0.426 |
| urban_land_cover | 674 | 9 | 0.061 | SPHERE SPHERE SPHERE | 0.054 | 0.007 | 0.003 | 0.061 | 0.070 |
| wireless_indoor | 2,000 | 4 | 0.854 | GMM SHAPES SHAPES | 0.893 | 0.391 | 0.660 | 0.896 | 0.904 |
| hcv | 615 | 5 | 0.577 | SHAPES SHAPES SHAPES | 0.313 | 0.000 | 0.623 | 0.577 | 0.577 |
| libras | 330 | 15 | 0.165 | SPHERE SPHERE SPHERE | 0.213 | 0.000 | 0.317 | 0.213 | 0.219 |

## Notes added after the run (no change to any verdict)
- **H1 is borderline:** the lower end of its interval is +0.00026. It clears the pre-registered rule (whole interval
  above 0), but only just; a slightly different set of datasets could have missed it. Picker beats GMM on 15 of 29
  real sets, loses on 11, ties 3. By kind (picker vs GMM): images 0.416 vs 0.387 (14), text 0.421 vs 0.358 (10),
  tables 0.416 vs 0.380 (5).
- **ClustRecNet's handicap is small:** it picked a density method (DBSCAN with library defaults, as pre-registered)
  on only 7 of 87 real samples. On the 26 sets where it never did: ClustRecNet 0.239, picker 0.435, GMM 0.397.
- Perfect pick 0.457: the picker (0.418) closes about half of the gap from GMM (0.376) to it.
