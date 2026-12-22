# Paper extras on development data (practice4.npz, cv4's folds; never test data)

Picker v5 (pairwise + vote) held out: whole real 0.428, shapes 0.911.

## Choosing by an internal index instead (one choice per sample, as test 10 Amendment 1)

| Way to choose | whole real | v5 - it [95% CI] | shapes |
|---|---:|---:|---:|
| pick by silhouette | 0.266 | +0.162 [+0.129, +0.196] | 0.671 |
| pick by Calinski-Harabasz | 0.377 | +0.051 [+0.031, +0.072] | 0.633 |
| pick by Davies-Bouldin | 0.237 | +0.191 [+0.152, +0.230] | 0.647 |
| pick by stability | 0.363 | +0.066 [+0.044, +0.090] | 0.799 |
| pick by agreement | 0.399 | +0.029 [+0.011, +0.052] | 0.660 |

## Which clues matter: v5 retrained without one group (set to a constant)

| Clues removed | whole real | change [95% CI] | shapes | change |
|---|---:|---:|---:|---:|
| data clues (size, dimension, spread, GMM fit signals, shape-model statistics) | 0.423 | -0.005 [-0.012, +0.001] | 0.910 | -0.001 |
| internal indices (silhouette, Calinski-Harabasz, Davies-Bouldin) | 0.430 | +0.002 [-0.004, +0.007] | 0.911 | -0.000 |
| stability over resamples | 0.426 | -0.002 [-0.008, +0.003] | 0.911 | -0.000 |
| shape of the answer (groups, largest share, noise, evenness, neighbour agreement) | 0.426 | -0.002 [-0.009, +0.003] | 0.911 | -0.000 |
| agreement between the options' answers | 0.430 | +0.001 [-0.006, +0.010] | 0.910 | -0.001 |
