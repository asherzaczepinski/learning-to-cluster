# Applying final2/DECISION_RULES.md (committed b85627e before any of these numbers existed)

Run on Vast box 66743545 (`cloud/select.sh`; log `select_log.txt`, scores `dev_scores.json`). Dev score = mean of
(2-D mean ARI, higher-D mean ARI) on the 71 dev datasets, auto K, test-time averaging over 8 views.

| Candidate | Dev score | 2-D (56) | higher-D (15) | One-cluster check | Synthetic suites, switch = 1 (s1: 0.974 / 0.961 / 0.946 / 0.920) | Rule |
|---|---:|---:|---:|---:|---|---|
| s1 | 0.591 | 0.615 | 0.568 | 85% | reference | reference |
| big | **0.612** | 0.621 | 0.603 | 98% | 0.977 / 0.963 / 0.965 / **0.893** | **excluded: higher-D synthetic -0.027 > 0.01** |
| ens3-new | 0.575 | 0.596 | 0.555 | 90% | 0.976 / 0.966 / 0.959 / 0.927 | passes; below s1 |
| ens-all | 0.596 | 0.592 | 0.599 | 90% | 0.974 / 0.965 / 0.961 / 0.925 | passes; +0.004 < 0.005 over s1 |
| **big + ens-all** | **0.608** | 0.611 | 0.605 | 98% | 0.980 / 0.970 / 0.968 / 0.924 | **passes; highest remaining; +0.017 over s1** |

(Synthetic columns: 2-D classics / multi-scale / new puzzle types / higher dimensions 3-16; "says one cluster" was
100% for every candidate.)

**Selected: big + ens-all** (equal weight for `ckpt_big.pt` and the mean of s1, gauss, ab_control, ens1, ens2, ens3).
It beats s1 by more than 0.005, so the second test goes ahead with it.
Note: `big` alone had the highest dev score but is excluded by the synthetic-regression rule; we follow the rule.
