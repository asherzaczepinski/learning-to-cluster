# Size test: pre-registration (written and committed before any run)

**Question.** Both earlier tests scored every method on subsamples of at most 400 points. Does the approach still
work on FULL datasets of 4,000 to 1,000,000 points, and how fast is it there compared with HDBSCAN?

## Methods (fixed)

| Label | What it is |
|---|---|
| grid model (all points) | Asher's cubes (proto/grid.py): every point in, at most 1,024 occupied hypercubes as tokens, each point gets its cube's group. Checkpoint chosen by the rule below. |
| winner, 400 pts + nearest neighbour | The second test's model (final2/run2.py WINNER, 8-view TTA) on 400 random points; every other point gets the group of its nearest sampled point. |
| HDBSCAN default | min_cluster_size = 10, as in both earlier tests; all points. |
| HDBSCAN scaled | min_cluster_size = max(10, n // 1000), so the setting grows with the data; all points. |

HDBSCAN implementation: the `hdbscan` library (McInnes et al., Boruvka KD-tree, all CPU cores); scikit-learn's
HDBSCAN only if it fails to install (recorded in the results). Each HDBSCAN run has a 900-second limit; a run past it
is **DNF** (did not finish).

**Grid checkpoint rule.** The grid model is trained 60 more minutes from ckpt_grid.pt (batch 3, up to 1,024 cubes,
lr 5e-5) -> ckpt_grid2.pt. It is evaluated on the DEV datasets with proto/eval_grid.py (full-dataset part, score =
mean of the 2-D and higher-D averages). ckpt_grid2.pt is used if its dev score is above ckpt_grid.pt's 0.5748;
otherwise ckpt_grid.pt. No test data is involved in the choice.

## Data (fixed; 31 items, 12 families; listed by final3/scale.py `items()`)

- Large benchmark sets (Gagolewski's clustering-data-v1): worms_2 (105,600 pts), worms_64 (105,000), birch1,
  birch2 (100,000 each, 100 clusters), MNIST digits and Fashion-MNIST (70,000 each).
- Every testsets2 dataset with at least 4,000 points, at full size (16 sets; they were in the second test at 400
  points).
- Synthetic, generated with fixed seeds: a 6-component Gaussian mixture in 2-D and in 8-D, and 2-D shapes (two
  moons, a ring around a blob, 3% background noise), each at n = 10,000, 100,000 and 1,000,000.

Preprocessing as in every table: more than 2 features -> each z-scored, more than 16 -> PCA to 16; one global scale.
Score: ARI on points whose true label is not noise. Time: wall-clock seconds per dataset, including all steps.

## Hypotheses and analysis

Unit = family (near-copies averaged first, as in the second test). Paired bootstrap over families (4,000 resamples,
seed 0). Each comparison uses the items where both methods finished; dropped DNF items are reported.

| | Comparison |
|---|---|
| S1 | grid model vs HDBSCAN default |
| S2 | grid model vs HDBSCAN scaled |
| S3 | winner + NN vs HDBSCAN default |
| S4 | winner + NN vs HDBSCAN scaled |
| S5 | grid model vs winner + NN |

Verdicts: **better** if the whole 95% CI is above 0; **not worse** if its lower end is above -0.05 (a margin fixed
here); **worse** if the whole CI is below 0; otherwise inconclusive.

Claims we will make: "beats HDBSCAN at scale" only if a method is better than BOTH HDBSCAN settings (S1 and S2, or
S3 and S4). "As accurate and faster" only if not worse than both and faster at n = 1,000,000. Speed is reported as
median seconds by size band (descriptive, no test). Everything else is secondary.

## Run

`cloud/scale_test.sh` on one rented GPU: testsets2 checksum, grid training, dev check, smoke test on two synthetic
sets that are not in the test, then `python final3/scale.py run` and `analyze`. Any change after this commit goes in
final3/DEVIATIONS.md before results exist.
