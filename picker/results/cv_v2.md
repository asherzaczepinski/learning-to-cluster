# Hard picker v1 vs v2: leave-family-out cross-validation (plan, gate, adoption rule: picker/PLAN.md)

2900 practice problems; v1 = 57 clues, v2 = 162 clues. Mean ARI on held-out problems.

| Problems | n | v1 | v2 | GMM | SPHERE | HDBSCAN | SHAPES | GRAPH | perfect pick |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real-whole | 150 | 0.398 | **0.410** | 0.357 | 0.347 | 0.226 | 0.170 | 0.289 | 0.455 |
| real-subset | 1218 | 0.513 | **0.515** | 0.469 | 0.460 | 0.344 | 0.316 | 0.441 | 0.570 |
| dev-whole | 71 | 0.702 | **0.722** | 0.534 | 0.324 | 0.684 | 0.641 | 0.415 | 0.797 |
| dev-subset | 283 | 0.760 | **0.776** | 0.529 | 0.308 | 0.693 | 0.700 | 0.393 | 0.822 |
| pool | 617 | 0.069 | **0.070** | 0.057 | 0.056 | 0.034 | 0.029 | 0.041 | 0.088 |
| synthetic | 561 | 0.916 | **0.917** | 0.610 | 0.403 | 0.755 | 0.918 | 0.387 | 0.921 |

**v1: whole real sets (50) 0.398 vs GMM 0.357, +0.042 [+0.009, +0.074]; shapes 0.916 vs GMM 0.610. Gate: PASS.** Picks: GMM 22%, SPHERE 16%, HDBSCAN 14%, SHAPES 28%, GRAPH 20%

**v2: whole real sets (50) 0.410 vs GMM 0.357, +0.053 [+0.020, +0.086]; shapes 0.917 vs GMM 0.610. Gate: PASS.** Picks: GMM 22%, SPHERE 16%, HDBSCAN 14%, SHAPES 30%, GRAPH 19%

v2 minus v1 on whole real sets: +0.012 [+0.002, +0.023].

**Adoption rule (v2 only if it passes the gate and beats v1 on whole real sets): use v2 for test 8.**

## Whole real sets (held out)

| Set | v1 | v2 | GMM | best single | v2 picks |
|---|---:|---:|---:|---:|---|
| agnews | 0.456 | 0.463 | 0.463 | 0.463 (GMM) | GMM GMM GMM |
| arxiv11 | 0.313 | 0.313 | 0.313 | 0.313 (GMM) | GMM GMM GMM |
| avila | 0.032 | 0.033 | 0.072 | 0.072 (GMM) | HDBSCAN GMM SHAPES |
| bbcnews | 0.597 | 0.597 | 0.574 | 0.605 (SPHERE) | GRAPH GRAPH GRAPH |
| beans | 0.406 | 0.419 | 0.419 | 0.455 (SPHERE) | GMM GMM GMM |
| cellbench3 | 0.479 | 0.407 | 0.408 | 0.511 (GRAPH) | SPHERE SPHERE SPHERE |
| cellbench5 | 0.974 | 0.937 | 0.928 | 0.968 (GRAPH) | SPHERE GMM SPHERE |
| cifar10 | 0.817 | 0.817 | 0.527 | 0.817 (GRAPH) | GRAPH GRAPH GRAPH |
| cifar100_20 | 0.144 | 0.144 | 0.144 | 0.144 (GMM) | GMM SPHERE SPHERE |
| coil20 | 0.543 | 0.594 | 0.430 | 0.872 (GRAPH) | HDBSCAN SHAPES SHAPES |
| dbpedia | 0.434 | 0.434 | 0.262 | 0.434 (GRAPH) | GRAPH GRAPH GRAPH |
| emotion | 0.001 | 0.002 | 0.001 | 0.002 (HDBSCAN) | GRAPH HDBSCAN GMM |
| esc50 | 0.215 | 0.215 | 0.206 | 0.215 (GRAPH) | GRAPH GRAPH GRAPH |
| eurosat | 0.237 | 0.228 | 0.242 | 0.242 (GMM) | SPHERE SPHERE SPHERE |
| forest_fires_dz | 0.175 | 0.380 | 0.383 | 0.383 (GMM) | SPHERE SPHERE SPHERE |
| forest_type | 0.466 | 0.481 | 0.391 | 0.418 (SPHERE) | SPHERE GMM SPHERE |
| har | 0.495 | 0.499 | 0.449 | 0.482 (GRAPH) | SPHERE GMM SPHERE |
| horses_humans | 0.236 | 0.187 | 0.250 | 0.555 (SHAPES) | GRAPH GRAPH GRAPH |
| imagenette | 0.909 | 0.949 | 0.880 | 0.960 (HDBSCAN) | GRAPH GMM GRAPH |
| imagewoof | 0.410 | 0.410 | 0.337 | 0.475 (HDBSCAN) | GRAPH SPHERE GMM |
| imdb | 0.013 | 0.013 | 0.012 | 0.012 (GMM) | SHAPES GMM GMM |
| kmnist | 0.048 | 0.048 | 0.051 | 0.051 (GMM) | SPHERE GMM GMM |
| koh2016 | 0.893 | 0.862 | 0.770 | 0.862 (GRAPH) | GRAPH GRAPH GRAPH |
| kolodziejczyk | 0.639 | 0.677 | 0.625 | 0.853 (SPHERE) | GRAPH GRAPH GRAPH |
| kumar2014 | 0.962 | 0.989 | 0.797 | 0.989 (SPHERE) | SPHERE SPHERE SPHERE |
| land_mines | 0.071 | 0.071 | 0.066 | 0.086 (SPHERE) | SHAPES SHAPES SHAPES |
| levine32_H1 | 0.801 | 0.791 | 0.620 | 0.755 (SPHERE) | SPHERE SPHERE GRAPH |
| mice_protein | 0.357 | 0.360 | 0.389 | 0.389 (GMM) | GMM SPHERE SPHERE |
| newsgroups20 | 0.155 | 0.155 | 0.133 | 0.134 (SPHERE) | GMM GMM SPHERE |
| optdigits | 0.533 | 0.559 | 0.435 | 0.555 (HDBSCAN) | HDBSCAN HDBSCAN GRAPH |
| pendigits | 0.606 | 0.681 | 0.553 | 0.681 (GRAPH) | GRAPH GRAPH GRAPH |
| pubmed_rct | 0.007 | 0.007 | 0.007 | 0.007 (GMM) | GMM GMM SPHERE |
| raisin | 0.134 | 0.235 | 0.141 | 0.194 (HDBSCAN) | GMM HDBSCAN GMM |
| reddit | 0.261 | 0.249 | 0.221 | 0.233 (SPHERE) | GRAPH GMM GRAPH |
| rice | 0.673 | 0.673 | 0.309 | 0.673 (SHAPES) | SHAPES SHAPES SHAPES |
| rock_paper_scissors | 0.167 | 0.177 | 0.198 | 0.198 (GMM) | GRAPH GRAPH GRAPH |
| room_occupancy | 0.747 | 0.759 | 0.303 | 0.759 (SHAPES) | SHAPES SHAPES SHAPES |
| rt_iot | 0.210 | 0.210 | 0.603 | 0.603 (GMM) | SHAPES SHAPES SHAPES |
| sdss | 0.246 | 0.286 | 0.147 | 0.484 (HDBSCAN) | GRAPH GMM HDBSCAN |
| searchsnippets | 0.292 | 0.292 | 0.313 | 0.313 (GMM) | GMM SPHERE GMM |
| stackexchange | 0.093 | 0.103 | 0.110 | 0.110 (GMM) | SPHERE SPHERE GMM |
| stackoverflow | 0.214 | 0.225 | 0.177 | 0.225 (GRAPH) | GRAPH GRAPH GRAPH |
| stl10 | 0.847 | 0.912 | 0.781 | 0.912 (GRAPH) | GRAPH GRAPH GRAPH |
| svhn | 0.030 | 0.020 | 0.019 | 0.029 (SPHERE) | GMM GMM SPHERE |
| tf_flowers | 0.675 | 0.675 | 0.627 | 0.699 (HDBSCAN) | GRAPH GRAPH GRAPH |
| trec | 0.121 | 0.122 | 0.123 | 0.124 (SPHERE) | SPHERE SPHERE GMM |
| tweet_topic | 0.327 | 0.348 | 0.348 | 0.348 (GMM) | GMM GMM GMM |
| usps | 0.483 | 0.530 | 0.472 | 0.472 (GMM) | GRAPH GMM SPHERE |
| yahoo | 0.054 | 0.044 | 0.054 | 0.054 (SPHERE) | GMM HDBSCAN GMM |
| zhengmix4eq | 0.924 | 0.924 | 0.760 | 0.924 (SPHERE) | SPHERE SPHERE GMM |
