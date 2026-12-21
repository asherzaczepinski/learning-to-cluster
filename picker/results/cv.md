# Hard picker: leave-family-out cross-validation (plan and gate: picker/PLAN.md)

2908 practice problems. Each row: mean ARI on held-out problems (the picker never saw that family).

| Problems | n | PICKER | GMM | SPHERE | HDBSCAN | SHAPES | GRAPH | perfect pick |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| real-whole | 150 | **0.401** | 0.357 | 0.347 | 0.226 | 0.170 | 0.289 | 0.455 |
| real-subset | 1218 | **0.508** | 0.469 | 0.460 | 0.344 | 0.316 | 0.441 | 0.570 |
| dev-whole | 71 | **0.704** | 0.534 | 0.324 | 0.684 | 0.641 | 0.415 | 0.797 |
| dev-subset | 283 | **0.758** | 0.529 | 0.308 | 0.693 | 0.700 | 0.393 | 0.822 |
| pool | 617 | **0.069** | 0.057 | 0.056 | 0.034 | 0.029 | 0.041 | 0.088 |
| synthetic | 569 | **0.914** | 0.610 | 0.399 | 0.750 | 0.917 | 0.382 | 0.922 |

**Whole real sets (50, one vote each): picker 0.401 vs GMM 0.357; difference +0.045 [+0.011, +0.078].**
Synthetic shapes: picker 0.914 vs GMM 0.610.

**Gate (whole interval above 0 on real, not below GMM on shapes): PASS**

Picks on held-out problems: GMM 21%, SPHERE 16%, HDBSCAN 14%, SHAPES 30%, GRAPH 19%

## Whole real sets (held out)

| Set | PICKER | GMM | best single | picks |
|---|---:|---:|---:|---|
| agnews | 0.456 | 0.463 | 0.463 (GMM) | GMM GMM SPHERE |
| arxiv11 | 0.313 | 0.313 | 0.313 (GMM) | GMM GMM GMM |
| avila | 0.032 | 0.072 | 0.072 (GMM) | HDBSCAN GMM HDBSCAN |
| bbcnews | 0.597 | 0.574 | 0.605 (SPHERE) | GRAPH GRAPH GRAPH |
| beans | 0.406 | 0.419 | 0.455 (SPHERE) | SPHERE GMM SPHERE |
| cellbench3 | 0.483 | 0.408 | 0.511 (GRAPH) | SPHERE SPHERE GRAPH |
| cellbench5 | 0.951 | 0.928 | 0.968 (GRAPH) | GRAPH GMM SPHERE |
| cifar10 | 0.817 | 0.527 | 0.817 (GRAPH) | GRAPH GRAPH GRAPH |
| cifar100_20 | 0.144 | 0.144 | 0.144 (GMM) | GMM SPHERE SPHERE |
| coil20 | 0.626 | 0.430 | 0.872 (GRAPH) | HDBSCAN HDBSCAN SHAPES |
| dbpedia | 0.434 | 0.262 | 0.434 (GRAPH) | GRAPH GRAPH GRAPH |
| emotion | -0.000 | 0.001 | 0.002 (HDBSCAN) | SHAPES SHAPES SHAPES |
| esc50 | 0.227 | 0.206 | 0.215 (GRAPH) | GRAPH GRAPH GMM |
| eurosat | 0.271 | 0.242 | 0.242 (GMM) | SPHERE GMM GMM |
| forest_fires_dz | 0.175 | 0.383 | 0.383 (GMM) | GRAPH GRAPH GRAPH |
| forest_type | 0.466 | 0.391 | 0.418 (SPHERE) | GMM GMM SPHERE |
| har | 0.495 | 0.449 | 0.482 (GRAPH) | SPHERE GRAPH SPHERE |
| horses_humans | 0.236 | 0.250 | 0.555 (SHAPES) | SPHERE GRAPH GMM |
| imagenette | 0.918 | 0.880 | 0.960 (HDBSCAN) | GMM GMM GRAPH |
| imagewoof | 0.410 | 0.337 | 0.475 (HDBSCAN) | GRAPH SPHERE GMM |
| imdb | 0.006 | 0.012 | 0.012 (GMM) | SHAPES GMM SHAPES |
| kmnist | 0.048 | 0.051 | 0.051 (GMM) | SPHERE SPHERE GMM |
| koh2016 | 0.862 | 0.770 | 0.862 (GRAPH) | GRAPH GRAPH GRAPH |
| kolodziejczyk | 0.677 | 0.625 | 0.853 (SPHERE) | GRAPH GRAPH GRAPH |
| kumar2014 | 0.962 | 0.797 | 0.989 (SPHERE) | SPHERE SPHERE GMM |
| land_mines | 0.071 | 0.066 | 0.086 (SPHERE) | SHAPES SHAPES SHAPES |
| levine32_H1 | 0.801 | 0.620 | 0.755 (SPHERE) | SPHERE GRAPH GRAPH |
| mice_protein | 0.357 | 0.389 | 0.389 (GMM) | GRAPH GRAPH GRAPH |
| newsgroups20 | 0.150 | 0.133 | 0.134 (SPHERE) | SPHERE GMM SPHERE |
| optdigits | 0.562 | 0.435 | 0.555 (HDBSCAN) | HDBSCAN GRAPH GRAPH |
| pendigits | 0.681 | 0.553 | 0.681 (GRAPH) | GRAPH GRAPH GRAPH |
| pubmed_rct | 0.004 | 0.007 | 0.007 (GMM) | SPHERE GMM SPHERE |
| raisin | 0.141 | 0.141 | 0.194 (HDBSCAN) | GMM GMM GMM |
| reddit | 0.201 | 0.221 | 0.233 (SPHERE) | HDBSCAN GMM SPHERE |
| rice | 0.673 | 0.309 | 0.673 (SHAPES) | SHAPES SHAPES SHAPES |
| rock_paper_scissors | 0.174 | 0.198 | 0.198 (GMM) | HDBSCAN GMM GRAPH |
| room_occupancy | 0.747 | 0.303 | 0.759 (SHAPES) | HDBSCAN HDBSCAN HDBSCAN |
| rt_iot | 0.210 | 0.603 | 0.603 (GMM) | SHAPES SHAPES SHAPES |
| sdss | 0.147 | 0.147 | 0.484 (HDBSCAN) | GMM GMM GMM |
| searchsnippets | 0.263 | 0.313 | 0.313 (GMM) | SPHERE SPHERE GMM |
| stackexchange | 0.105 | 0.110 | 0.110 (GMM) | SPHERE SPHERE SPHERE |
| stackoverflow | 0.217 | 0.177 | 0.225 (GRAPH) | SPHERE GRAPH SPHERE |
| stl10 | 0.912 | 0.781 | 0.912 (GRAPH) | GRAPH GRAPH GRAPH |
| svhn | 0.029 | 0.019 | 0.029 (SPHERE) | SPHERE SPHERE SPHERE |
| tf_flowers | 0.675 | 0.627 | 0.699 (HDBSCAN) | GRAPH GRAPH GRAPH |
| trec | 0.123 | 0.123 | 0.124 (SPHERE) | GMM SPHERE SPHERE |
| tweet_topic | 0.327 | 0.348 | 0.348 (GMM) | GMM SPHERE GMM |
| usps | 0.517 | 0.472 | 0.472 (GMM) | GRAPH GMM GRAPH |
| yahoo | 0.052 | 0.054 | 0.054 (SPHERE) | GMM SPHERE SPHERE |
| zhengmix4eq | 0.924 | 0.760 | 0.924 (SPHERE) | SPHERE SPHERE SPHERE |
