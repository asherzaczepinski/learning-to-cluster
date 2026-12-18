# Paper draft (working outline)

**Working title:** *Zoom In, Then Decide: Multi-Scale Clustering with an Amortized Clusterer and a Calibrated Learned
Clusterability Test*

Author: Asher Zaczepinski. Status: outline + results so far (Dec 17, 2026). Numbers marked TODO are pending.

---

## Abstract (draft)

Transformers trained on millions of synthetic datasets can cluster new data in a single forward pass, but they see
each dataset at one fixed scale: after normalization, small tight groups next to large structures collapse into a
single point. We propose *zoom-in clustering*: a coarse pass with an amortized pairwise clusterer, then recursive
refinement in which every group is re-normalized ("zoomed in") and split only if a learned clusterability test is
confident it contains separate groups; neighboring groups are merged when the test calls their union a single
cluster. We show that (i) learned clusterability tests trained on a narrow family of single-cluster shapes fail badly
on unseen shapes (85% false alarms), and that a shape-neutral training prior, in which multi-cluster examples are built
from the same pieces as single-cluster ones, reduces this to 25%, below classical tests (32-37%); (ii) applying the
test to fragments produced by the clusterer inflates false alarms (5.6x at a 1% threshold), which we correct by
calibrating on fragments; (iii) zoom-in raises ARI on multi-scale data from 0.58 to 0.93 without retraining, and the
calibrated learned test beats the dip test, dip-on-distances and G-means inside the same loop (+0.026 to +0.032 ARI,
95% CIs above zero). On 56 real two-dimensional benchmark datasets, a clusterer trained on a prior that also covers many
clusters (8-30) and overlapping Gaussians reaches a mean ARI of 0.646, above HDBSCAN (0.589) and k-means given the true
number of clusters (0.540); we analyze the remaining failures (over-splitting of touching shapes) and the
disagreement between "one lump" and "one Gaussian component" definitions of a cluster.

## 1. Introduction

- Clustering algorithms each encode one definition of "cluster" (k-means: round blobs; DBSCAN/HDBSCAN: dense
  regions). Amortized clustering (DAC 2019, Cluster-PFN 2025, TabClustPFN 2026) learns the definition from data.
- Problem: one forward pass = one resolution. Figure 1: four tiny groups next to a large structure; one pass lumps
  them (ARI 0.54); zoom-in separates them (0.87-0.95). (`zoom/results/zoom_examples.png`)
- Contributions:
  1. Zoom-in clustering: coarse pass + recursive, test-gated refinement + test-gated merging.
  2. A calibrated learned clusterability test with a shape-neutral prior, and the finding that narrow priors fail.
  3. Fragment calibration: measuring and correcting selection bias when the test judges pieces cut out by the model.
  4. Honest evaluation: synthetic suites, paired significance tests, ablations against classic split tests, and a real
     benchmark with failure analysis.

## 2. Related work (must cite)

- **Amortized clustering:** Set Transformer (Lee et al., ICML 2019, arXiv 1810.00825); DAC (arXiv 1909.13433); Neural
  Clustering Processes (ICML 2020, arXiv 1901.00409); Attention-Based Clustering (arXiv 2010.01040; closest to our
  pairwise head); Cluster-PFN (arXiv 2510.24318); TabClustPFN (arXiv 2601.21656); TabK (arXiv 2611.28335).
- **Recursive splitting with tests:** X-means (Pelleg & Moore, ICML 2000); G-means (Hamerly & Elkan, NIPS 2003);
  Dip-means (Kalogeratos & Likas, NIPS 2012); UniForCE (arXiv 2312.11323; merge-by-union, the classical version of our
  merge step); HDBSCAN (Campello et al. 2013).
- **Clusterability:** Adolfsson, Ackerman & Brownstein, Pattern Recognition 2019 (arXiv 1808.08317); Reunanen et al.,
  IEEE TAI 2022 (CNN on density images); ACTGNN (arXiv 2501.18112).
- **Learned tests / selective inference:** ACID amortized CI testing (arXiv 2502.20925); Gao, Bien & Witten, selective
  inference for hierarchical clustering (arXiv 2012.02936) -> motivates fragment calibration.
- **Benchmark:** Gagolewski, framework for benchmarking clustering algorithms (SoftwareX 2022).

## 3. Method

1. **Pairwise clusterer.** 6-layer transformer, no positional encoding (permutation-equivariant), random Fourier input
   features (66-d lift of each 2-d point), cosine pair head -> S_ij = P(i, j same cluster); noise head; BCE over pairs
   (no label switching). Decode: average linkage on 1 - S, threshold 1/2 (K falls out). 1.2M parameters.
2. **Clusterability test.** Same encoder + pooled head -> P(more than one cluster). Prior v2: 11 single-cluster
   families (Gaussian, uniform, heavy-tailed, skewed, core-halo, unimodal mixtures, filled/hollow random outlines,
   random curves), 60% passed through random smooth warps; multi-cluster examples = 2-5 pieces from the same generator
   separated by a gap, plus well-separated Gaussians (>= 3.5 sd) and classic shapes. Threshold = max over families of
   the 95th percentile (5% per family).
3. **Zoom-in.** Coarse pass -> for each group (>= 24 points, depth <= 3): re-normalize, split only if test score >
   tau_sure; recurse. Merge neighbors (gap < 3x internal spacing) if the union scores below the 5% threshold.
4. **Fragment calibration.** tau_sure = 99th percentile of test scores on true single-cluster fragments produced by the
   coarse pass on multi-cluster data (2,328 fragments).

## 4. Results so far

| Claim | Evidence | File |
|---|---|---|
| Narrow prior fails | v1 test: 85% false alarms on held-out single shapes | `clusterability/results/bench.md` |
| Shape-neutral prior fixes most of it | v2: 25% on never-seen shapes vs 32-37% classic; 100% detection on moons/rings/spirals | `clusterability/results/bench2.md` |
| Selection bias is real | 1% threshold -> 5.6% on fragments; 5% -> 13.2% | `zoom/results/fragments.json` |
| Zoom-in works | multi-scale 0.580 -> 0.929 (+0.349, CI [+0.336, +0.361]) | `zoom/results/paired.md` |
| The learned test matters | beats dip / dip-dist / G-means inside the loop by +0.026 to +0.032 (CIs > 0) | `zoom/results/paired.md` |
| Real data (first clusterer) | 56 Gagolewski sets: HDBSCAN 0.589 > zoom 0.517 > one pass 0.508 > DipMeans 0.330 | `realdata/results.md` |
| Real data (clusterer v2: + many clusters + overlap) | one pass 0.646, zoom 0.641 > HDBSCAN 0.589 > k-means given K 0.540 (spectral given K 0.690) | `realdata/results_v2.md` |

| Higher dimensions (2-16 features, one model) | synthetic 0.93 (HDBSCAN 0.66); real 12 sets 0.52 vs 0.41 when squashed to 2-D first (HDBSCAN 0.38, spectral given K 0.56) | `proto/results/hd.md` |

Related side results (could be a second paper or an appendix): Asher's **router** (local choice of classic algorithm
per region beats a global choice, 0.84 vs 0.80; beats LWCA 2018, 0.74) in `router/results/router.md`.

## 5. Limitations (state them plainly)

- Higher-D works up to 16 features (wider data via PCA); weak on plain high-D blobs (0.87-0.90 vs 1.00); zoom-in and
  the clusterability test are still 2-D only.
- Real-data gap: many clusters (15-50) and overlapping Gaussians labeled separate. The "one cluster = one lump without
  a gap" definition is a modeling choice; benchmarks often use a different one.
- No exact 5% calibration on truly novel shapes (long thin curves with uneven density still fool the test).
- Single training seed per model so far (TODO: 5 seeds + leave-one-family-out; `cloud/` scripts ready, ~$0.44).
- Zoom-in costs ~6x one pass (57 ms vs 10 ms per 300-point dataset).

## 6. TODO before submission

1. ~~Clusterer v2 -> real benchmark~~ done (0.646). Next: fix over-splitting (windows, twodiamonds, lsun); align the
   test's "one cluster" convention with the clusterer's.
2. Seeds + leave-one-family-out on a rented GPU (needs Asher's OK).
3. Context-aware zoom (keep neighbors as context tokens).
4. Higher-dimensional prior + a few real tabular datasets.
5. Figures: zoom examples, false-alarm bars, power curves, calibration-on-fragments plot.

## Venue plan

Workshop at NeurIPS / ICML / ICLR (4-8 pages) + arXiv preprint; same project for ISEF / Regeneron STS / JSHS;
Journal of Emerging Investigators once error bars are in.
