# Test 5 results (plan in PREREGISTRATION.md, committed and pushed before the run)

11 real datasets, 40 fresh synthetic shape datasets; ARI on all points, mean of 3 samples of 800.

| | Question | Hybrid | GMM | Difference [95% CI] | Verdict |
|---|---|---:|---:|---:|---|
| H1 | not worse than GMM on real data (margin 0.05) | 0.163 | 0.212 | -0.049 [-0.178, +0.031] | not shown |
| H2 | better than GMM on fresh shapes | 0.855 | 0.619 | +0.235 [+0.147, +0.323] | **better** |
| H3 | better than GMM on real data | | | -0.049 [-0.178, +0.031] | not significant |

## Every method (secondary)

| Method | Real | Shapes |
|---|---:|---:|
| HYBRID | 0.163 | 0.855 |
| GMM + BIC | 0.212 | 0.619 |
| OURS (test 4 method) | 0.077 | 0.865 |
| TabClustPFN | 0.149 | 0.539 |
| HDBSCAN | 0.117 | 0.741 |

Switch chose ours on 18% of real samples and 85% of shape samples.

## Real datasets

| Dataset | n | HYBRID | GMM + BIC | OURS (test 4 method) | TabClustPFN | HDBSCAN |
|---|---:|---:|---:|---:|---:|---:|
| newsgroups20 | 18,846 | 0.133 | 0.133 | 0.009 | 0.109 | 0.000 |
| reddit | 7,194 | 0.221 | 0.221 | 0.016 | 0.183 | 0.003 |
| stackexchange | 11,057 | 0.110 | 0.110 | 0.031 | 0.087 | 0.009 |
| isolet | 7,797 | 0.122 | 0.122 | 0.074 | 0.257 | 0.004 |
| rice | 3,810 | 0.423 | 0.309 | 0.423 | 0.201 | 0.331 |
| coil100 | 7,200 | 0.119 | 0.119 | 0.086 | 0.007 | 0.236 |
| gtsrb | 20,000 | 0.174 | 0.174 | 0.048 | 0.027 | 0.023 |
| caltech101 | 8,677 | 0.221 | 0.221 | 0.014 | 0.125 | 0.146 |
| food101 | 20,000 | 0.040 | 0.040 | 0.003 | 0.085 | 0.003 |
| flowers102 | 8,189 | 0.089 | 0.089 | 0.003 | 0.050 | 0.070 |
| kumar2014 | 246 | 0.143 | 0.797 | 0.143 | 0.508 | 0.459 |
