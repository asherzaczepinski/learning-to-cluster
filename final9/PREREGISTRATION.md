# Test 9: pre-registration (written, committed and pushed before any test-9 download and before any model runs on test-9 data)

**Question.** Does picker v4 (run 11 methods, read label-free clues from the data and from each method's answer, keep
ONE answer; no mixing) beat the Gaussian mixture on fresh real data with 2-20 groups and on fresh shapes, beat an
existing published algorithm recommender (ClustRecNet), and improve on picker v2 (test 8's picker)?

Why now: in leave-family-out cross-validation on spent data (picker4/results/cv4.md, Dec 21) v4 scored 0.419 against
GMM + BIC 0.347 on 106 held-out whole real sets (+0.072 [+0.044, +0.100]) and +0.040 [+0.022, +0.056] over the v2
recipe. Those sets were seen before (tests 4-8, the v4 practice half), which is why that is not a claim. Test 8 (fresh
data) found v2 better than GMM by a borderline margin (+0.042 [+0.0003, +0.088]).

## Data (frozen before any download: picker4/SPLIT.md, picker4/split.json, picker4/candidates.json; commit 4a2ffac)
The test-9 half of a random family-level split (seed 9) made before anything was downloaded: 14 image, 12 text and 6
table datasets, with reserves 4 / 3 / 4 used in the frozen order when a set fails. Rules (as test 8, plus the fixes
announced in picker4/PLAN.md): label filters fixed in candidates.json; exact duplicates removed; more than 20,000
points -> fixed random 20,000; images CLIP ViT-L/14 (openai), text all-mpnet-base-v2; more than 16 features -> PCA to
16; z-score. Tables: the FIXED leak check (realpool/leak_check.check_table) against the training pool; time-step tables
cut to 200,000 random rows (seed 6) first. Images and text: NEW near-copy check against the v4 practice sets (2,000-point
raw samples, same embedding): a set is dropped if more than 1% of its points have a practice point at cosine > 0.99.
A set that is unobtainable, fails a check, or ends with fewer than 2 or more than 20 groups is replaced by the next
reserve of its kind. Test 9 needs at least 20 real datasets, or it is postponed. Plus 40 fresh synthetic shape
datasets (convention.sample, seeds 9000+, sets with one group skipped, as test 8).
Data checksums (FROZEN_SHA256.txt) and DEVIATIONS.md are written and pushed after preparation and BEFORE any model runs.

## Protocol (as tests 4-8)
Per dataset, 3 samples of 800 points (numpy default_rng([seed, n]).permutation, seeds 0, 1, 2; all points if fewer);
every method clusters the same sample; labels spread to all points by nearest neighbour; ARI against the true labels on
all points; the dataset's score is the mean over its 3 samples.

## Methods (all fixed now)
- **PICKER v4 (primary)** = picker4/pick4.py: the 11 options (GMM + BIC, SPHERE, HDBSCAN, SHAPES =
  proto/ckpt_vbig_control_q2.pt, GRAPH, KMEANS, WARD, SPECTRAL, LEIDEN, UMAP-HDBSCAN, UMAP-GMM; settings in
  picker4/PLAN.md section 3; library versions in picker4/requirements.txt), their label-free clues (pick4.blocks /
  assemble), the frozen regressors picker4/results/picker_v4.joblib (sha256 in CHECKPOINTS_SHA256.txt); argmax; that
  option's labels.
- **GMM + BIC** = proto/hybrid.py gmm_fit, as tests 5-8 (also one of the options).
- **ClustRecNet** = github.com/mrbakhtyari/ClustRecNet at the commit in CHECKPOINTS_SHA256.txt, released
  models/resnet.pth, its own real-data recipe exactly as test 8 (final8/clustrecnet_run.py).
- **PICKER v2** = test 8's picker, unchanged (picker/results/picker_v2.joblib).
- Secondary (reported, no claims): each of the 11 options alone (this includes k-means + silhouette and UMAP + HDBSCAN,
  the common practice defaults), TabClustPFN (auto K, as tests 4-8), the perfect pick among the 11 options (uses
  labels: a ceiling, not a method).

## Hypotheses (paired bootstrap over datasets, 4,000 resamples, seed 0; 95% intervals)
- **H1:** PICKER v4 better than GMM + BIC on real data (whole interval above 0).
- **H2:** PICKER v4 better than GMM + BIC on the fresh shapes (whole interval above 0).
- **H3:** PICKER v4 better than ClustRecNet on real data (whole interval above 0).
- H4 (secondary): PICKER v4 not worse than GMM + BIC on real data (lower end above -0.05).
- H5 (secondary, low power): PICKER v4 better than PICKER v2 on real data.

**Claim rule.** "Beats the Gaussian mixture on fresh real data with 2-20 groups and on shapes" only if H1 and H2 both
hold. "Beats an existing published recommender" only if H3 holds. "Improves on v2" only if H5 holds. If H1 fails but
H4 holds: "as good as the Gaussian mixture on real data". Anything else is reported as not shown. Results go into the
paper and on the site whichever way they come out.

## Run
One rented GPU: cloud/test9.sh prepares the data (final9/prep9.py), writes checksums, then WAITS; DEVIATIONS.md and
FROZEN_SHA256.txt are committed and pushed from the Mac; only then the run is released on the same box: checksums
(data, pickers, checkpoints), smoke run on 2 DEV datasets, final9/run9.py run, analyze. Nothing is tuned after the
data are downloaded.
