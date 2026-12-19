# Dev-set decisions (applying DECISION_RULES.md; dev = the 71 earlier benchmark datasets, final/raw_dev_ours.json)

Dev score = mean of (2-D mean ARI, higher-D mean ARI), automatic number of clusters (the model's own mode; the rules
did not say auto vs given K, auto K is the mode every earlier comparison and the primary hypothesis uses).

| Candidate | Dev score | 2-D (56) | higher-D (15) | Synthetic: worst drop vs s1 (switch=1) |
|---|---:|---:|---:|---:|
| A/B control + TTA | 0.593 | 0.622 | 0.563 | multi-scale -0.011 (fails the 0.01 limit) |
| s1 + TTA | 0.590 | 0.615 | 0.564 | 0 (reference) |
| A/B density + TTA | 0.588 | 0.624 | 0.552 | multi-scale -0.004 |
| adapt + TTA | 0.587 | 0.624 | 0.549 | multi-scale -0.006 |
| A/B control | 0.569 | 0.594 | 0.545 | |
| s1 | 0.567 | 0.599 | 0.536 | |
| adapt | 0.566 | 0.599 | 0.533 | |
| A/B density | 0.560 | 0.597 | 0.523 | |
| HDBSCAN (default) | 0.501 | 0.603 | 0.400 | |

1. Density inputs: A/B density 0.560 < A/B control 0.569 -> not adopted.
2. TTA (8 views) on the leading checkpoint: +0.024 >= 0.005 -> adopted (it helps every candidate by 0.02-0.03).
3. Final checkpoint: A/B control + TTA excluded (multi-scale -0.011 > 0.01); density excluded by rule 1; of the rest
   s1 + TTA (0.590) > adapt + TTA (0.587) -> **s1 + TTA**.

Given K (secondary): A/B control + TTA 0.675, adapt + TTA 0.672, A/B density + TTA 0.665, Spectral 0.657,
Genie 0.640, s1 + TTA 0.626. HDBSCAN with oracle-best settings per dataset: 0.665.
