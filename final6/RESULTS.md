# Test 6 results (plan in PREREGISTRATION.md, committed and pushed before the run)

12 real datasets, 40 fresh synthetic shape datasets; ARI on all points, mean of 3 samples of 800.

| | Question | Hybrid | GMM | Difference [95% CI] | Verdict |
|---|---|---:|---:|---:|---|
| H1 | not worse than GMM on real data (margin 0.05) | 0.163 | 0.206 | -0.043 [-0.099, -0.004] | not shown |
| H2 | better than GMM on fresh shapes | 0.827 | 0.536 | +0.291 [+0.198, +0.380] | **better** |
| H3 | better than GMM on real data | | | -0.043 [-0.099, -0.004] | **worse** |

## Every method (secondary)

| Method | Real | Shapes |
|---|---:|---:|
| HYBRID | 0.163 | 0.827 |
| HYBRID v2 | 0.168 | 0.830 |
| GMM + BIC | 0.206 | 0.536 |
| OURS (test 4 method) | 0.046 | 0.829 |
| TabClustPFN | 0.166 | 0.558 |
| HDBSCAN | 0.149 | 0.690 |

Switch chose ours on 25% of real samples and 82% of shape samples.

## Real datasets

| Dataset | n | HYBRID | HYBRID v2 | GMM + BIC | OURS (test 4 method) | TabClustPFN | HDBSCAN |
|---|---:|---:|---:|---:|---:|---:|---:|
| svhn | 20,000 | 0.019 | 0.019 | 0.019 | 0.017 | 0.038 | 0.000 |
| cifar100_20 | 10,000 | 0.144 | 0.144 | 0.144 | 0.013 | 0.172 | 0.012 |
| imagewoof | 12,954 | 0.337 | 0.253 | 0.337 | 0.010 | 0.152 | 0.480 |
| yahoo | 20,000 | 0.047 | 0.054 | 0.054 | 0.007 | 0.154 | 0.009 |
| raisin | 900 | 0.102 | 0.054 | 0.141 | 0.000 | 0.274 | 0.200 |
| avila | 20,000 | 0.041 | 0.041 | 0.072 | -0.016 | -0.008 | 0.021 |
| mice_protein | 1,080 | 0.389 | 0.389 | 0.389 | 0.000 | 0.262 | 0.002 |
| forest_type | 523 | 0.095 | 0.391 | 0.391 | 0.095 | 0.123 | 0.000 |
| har | 10,299 | 0.449 | 0.449 | 0.449 | 0.339 | 0.366 | 0.204 |
| sdss | 19,953 | 0.000 | 0.045 | 0.147 | 0.000 | 0.231 | 0.584 |
| esc50 | 2,000 | 0.206 | 0.086 | 0.206 | 0.086 | 0.069 | 0.210 |
| trec | 5,952 | 0.123 | 0.085 | 0.123 | 0.003 | 0.156 | 0.064 |
