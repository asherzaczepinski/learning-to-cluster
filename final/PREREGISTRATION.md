# Pre-registration of the final test (committed before any model or baseline is run on the test data)

## 1. Model (chosen on the dev set by `DECISION_RULES.md`, see `dev_decisions.md`)
**Primary: `s1 + TTA`** = `proto/ckpt_conv_s1.pt`, definition switch = 1 (component), pair and noise probabilities
averaged over 8 views (identity + 7 random rotations/reflections, seed 1234; `final/run.py` class `Ours`), decoded by
average linkage at 1/2 (number of clusters found automatically). Its **given-K** variant (same probabilities, tree
cut at the true K) is used only for the given-K comparisons.

Secondary (reported, no claims rest on them): `s1` (1 view), `adapt + TTA`, `A/B density + TTA` (Asher's
local-density inputs; not adopted on dev, reported because it is his idea).

## 2. Test data (frozen in `final/groups/`, commit 105d24b; never run through any model before this file)
- **POOLED REAL** (primary): `real_untouched_gagolewski` (20: cdc 12, sipu 4, other 2, mnist digits 2;
  fashion-MNIST excluded as it is in the OpenML training pool) + `tabclustpfn_clean` (24 of TabClustPFN's 44 real
  datasets that overlap neither our dev set nor our training pool; `iris` dropped from the pool count because it is
  the same data as other/iris -> 23) + `clusterpfn` (4 labelled: rna, gls1-3) = **47 datasets**.
- `g2mg` (72) and `h2mg` (72): Gagolewski's Gaussian-mixture batteries, reported separately (secondary).

Protocol (same as every earlier table): z-score columns when D > 2 (one-hot categorical columns, mean-impute
missing values), PCA to 16 when D > 16, 3 subsamples of <= 400 points (seed = sum of file-name characters),
ARI on non-noise points; mean over subsamples, then datasets.

## 3. Hypotheses and tests
Paired bootstrap over datasets (4000 resamples, seed 0), 95% CI of the difference in mean ARI.
"Beats" is claimed only if the whole CI is above 0.
- **H1** `s1 + TTA` (auto K) vs **HDBSCAN** (sklearn, min_cluster_size=10, the setting used in every earlier table) on POOLED REAL.
- **H2** `s1 + TTA` (auto K) vs **TabClustPFN auto K** on `tabclustpfn_clean` (24; their own benchmark).
- **H3** `s1 + TTA` (auto K) vs **Cluster-PFN auto K (hard)** on POOLED REAL.
- **H4** (given K) `s1 + TTA` given K vs **Spectral (given K)** and vs **Genie (given K)** on POOLED REAL, two-sided.
Also reported for every group: GMM + BIC, k-means (given K), TabClustPFN given K, Cluster-PFN given K,
HDBSCAN with the best settings per dataset chosen with the true labels (an upper bound, not a method), the 2-D /
higher-D split, and the one-cluster capability test (`final/one_cluster.py`, fresh seeds: share of single clusters
called one, share of multi-cluster sets called >= 2, balanced accuracy; ours vs HDBSCAN vs GMM + BIC).

## 4. Commitments
Every number is reported whatever it shows. Nothing (model, settings, datasets, metric, baselines) changes after
this commit. Any deviation forced by a crash or bug is listed in `final/DEVIATIONS.md` with the reason.
