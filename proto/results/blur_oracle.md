# Asher's blur -> heat map -> hills idea: how good with the PERFECT blur? (mean shift, DEV data, no training)

Width = blur in units of the data's spread x sqrt(features). 'rule' = sklearn estimate_bandwidth (quantile 0.2).
Oracle = the best of the 6 widths chosen per dataset (what a perfect blur-chooser could reach).

| Method | Dev score | 2-D | higher-D |
|---|---:|---:|---:|
| s1 + TTA, 400 + NN | 0.573 | 0.602 | 0.543 |
| HDBSCAN | 0.580 | 0.703 | 0.457 |
| mean shift, rule-of-thumb blur | 0.339 | 0.405 | 0.274 |
| mean shift, blur 0.15 | 0.193 | 0.300 | 0.087 |
| mean shift, blur 0.25 | 0.274 | 0.385 | 0.163 |
| mean shift, blur 0.4 | 0.392 | 0.449 | 0.334 |
| mean shift, blur 0.6 | 0.409 | 0.396 | 0.423 |
| mean shift, blur 0.9 | 0.212 | 0.161 | 0.262 |
| mean shift, blur 1.3 | 0.017 | 0.017 | 0.017 |
| **mean shift, PERFECT blur (oracle)** | 0.518 | 0.588 | 0.449 |

Best width per dataset: 0.15: 10, 0.25: 7, 0.4: 24, 0.6: 24, 0.9: 6, 1.3: 0
