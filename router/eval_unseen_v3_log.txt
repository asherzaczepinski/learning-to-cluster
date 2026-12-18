# Router on never-practiced mixed scenes (100 datasets, 200 points)

Stretched touching blobs + interlocking spirals + a uniform square. Router v2 minus each method, bootstrap 95% CI.

| Method | Mean ARI | Router v2 minus this [95% CI] |
|---|---:|---:|
| Best single algorithm (oracle) | 0.801 | -0.037 [-0.053, -0.023] |
| Best fixed algorithm overall (k-means K=5) | 0.757 | +0.007 [-0.013, +0.025] |
| Router v3 (varied training) | 0.734 | +0.030 [+0.011, +0.049] |
| Router v2 | 0.764 | (reference) |
| Global router v2 | 0.747 | +0.017 [-0.002, +0.034] |
| Router v1 | 0.753 | +0.011 [-0.001, +0.023] |
| End-to-end transformer | 0.733 | +0.031 [+0.017, +0.045] |
| LWCA 2018 (given true K) | 0.742 | +0.022 [+0.002, +0.040] |
