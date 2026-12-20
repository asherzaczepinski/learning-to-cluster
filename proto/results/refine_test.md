# Asher: transformer start + classical polish (Gaussian mixtures of different shapes, EM), DEV data, no training

3 samples of 400 points per dataset, nearest neighbour for the rest. s1 one view.

| Version | Dev score | 2-D | higher-D |
|---|---:|---:|---:|
| s1 alone | 0.571 | 0.611 | 0.531 |
| GMM from scratch (BIC 1-10) | 0.519 | 0.535 | 0.503 |
| polish s1, full | 0.483 | 0.517 | 0.448 |
| polish s1, diag | 0.483 | 0.481 | 0.484 |
| polish s1, spherical | 0.437 | 0.462 | 0.412 |
| polish s1, tied | 0.432 | 0.462 | 0.401 |
| polish + BIC over shapes | 0.509 | 0.524 | 0.494 |
| polish + BIC over shapes and groups | 0.516 | 0.556 | 0.476 |
| oracle (best of s1 and polished) | 0.619 | 0.671 | 0.567 |

polish + BIC over shapes minus s1: -0.062 [-0.104, -0.025] (higher-D -0.037, 2-D -0.087)

polish + BIC over shapes and groups minus s1: -0.055 [-0.098, -0.013] (higher-D -0.055, 2-D -0.055)
