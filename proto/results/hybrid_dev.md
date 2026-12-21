# GMM-first hybrid on the DEV datasets (3 x 800 points + nearest neighbour)

| Method | Dev score | 2-D | higher-D |
|---|---:|---:|---:|
| GMM + BIC | 0.499 | 0.516 | 0.483 |
| ours | 0.645 | 0.690 | 0.600 |
| HYBRID | 0.656 | 0.691 | 0.621 |
| perfect switch | 0.695 | 0.757 | 0.633 |

Hybrid minus GMM + BIC: +0.157 [+0.087, +0.229]

Hybrid minus ours: +0.011 [+0.001, +0.025]

Uses ours on 85% of samples
