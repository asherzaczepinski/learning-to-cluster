# Asher: transformer gives the vote split per dataset (first guess, no search). Trained on dev half A, judged on half B

Pool: s1, big, gauss, ab_control, ens1, ens2, ens3, views_8h. Fixed split = big 50% + six s1-family 50% (second test). 400 points, 8 views, cached answers.

| Split | half B score | 2-D | higher-D |
|---|---:|---:|---:|
| fixed split | 0.575 | 0.683 | 0.468 |
| TRANSFORMER FIRST GUESS | 0.615 | 0.724 | 0.505 |
| best single model (oracle) | 0.658 | 0.779 | 0.538 |

Average vote shares chosen on half B: views_8h 49%, ens3 27%, ab_control 10%, big 7%, gauss 5%, ens2 2%, ens1 1%, s1 0%
