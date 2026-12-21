# Test 8: pre-registration (written, committed and pushed before any download and before any model runs on test-8 data)

**Question.** Does Asher's hard picker (look at the data, run five methods, pick ONE answer; no mixing) beat the
Gaussian mixture on fresh real data with 2-20 groups, and does it beat an existing published picker (ClustRecNet)?

Why now: in leave-family-out cross-validation on the spent sets of tests 4-7 (picker/results/cv_v2.md, Dec 21) the
picker scored 0.410 vs GMM + BIC 0.357 on held-out whole real sets (+0.053 [+0.020, +0.086]). Those sets were seen
before and the option list was chosen after test 7, which is why that is not a claim.

## Data (frozen: DATASETS.md, then FROZEN_SHA256.txt and DEVIATIONS.md before any model runs)
The real datasets of DATASETS.md that survive download, duplicate removal and the leak check (failures replaced by
the listed reserves), and 40 fresh synthetic shape datasets (seeds 8000+). Checked against FROZEN_SHA256.txt.

## Protocol (as tests 4-7)
Per dataset, 3 samples of 800 points (numpy default_rng([seed, n]).permutation, seeds 0, 1, 2; all points if fewer);
every method clusters the same sample; labels spread to all points by nearest neighbour; ARI against the true labels on
all points; the dataset's score is the mean over its 3 samples.

## Methods (all fixed now)
- **PICKER (primary)** = picker/pick.py v2: the five options (GMM + BIC, SPHERE, HDBSCAN, SHAPES =
  proto/ckpt_vbig_control_q2.pt, GRAPH) and their 162 label-free clues, then the frozen regressors
  picker/results/picker_v2.joblib (sha256 in CHECKPOINTS_SHA256.txt); argmax; that option's labels.
- **GMM + BIC** = proto/hybrid.py gmm_fit, as tests 5-7 (it is also one of the picker's options).
- **ClustRecNet (secondary comparison, an existing picker)** = github.com/mrbakhtyari/ClustRecNet at the commit
  recorded in CHECKPOINTS_SHA256.txt, released model models/resnet.pth, run by its own real-data recipe
  (src/analysis/real_world_dataset_ablation.py): predict one of its 10 algorithms; number of groups 2-15 chosen by
  silhouette (its "SIL" criterion, label-free). Density algorithms (DBSCAN / HDBSCAN / OPTICS) use their library
  defaults (its per-dataset configs do not exist for our data). Its input is our 800-point sample, prepared by its own
  prepare_tensor. If the released model cannot be run as documented, it is dropped and that is recorded in
  DEVIATIONS.md before any result is seen.
- Secondary (reported, no claims): each of the five options alone; the perfect pick (best option per dataset, uses
  labels: a ceiling, not a method).

## Hypotheses (paired bootstrap over datasets, 4,000 resamples, seed 0; 95% intervals)
- **H1:** PICKER better than GMM + BIC on real data (whole interval above 0).
- **H2:** PICKER better than GMM + BIC on the fresh shapes (whole interval above 0).
- **H3:** PICKER better than ClustRecNet on real data (whole interval above 0).
- H4 (secondary): PICKER not worse than GMM + BIC on real data (lower end above -0.05).

**Claim rule.** "Beats the Gaussian mixture on fresh real data with 2-20 groups and on shapes" only if H1 and H2 both
hold. "Beats an existing published picker" only if H3 holds. If H1 fails but H4 holds: "as good as the Gaussian mixture
on real data". Anything else is reported as not shown. Results go into the paper whichever way they come out.

## Run
cloud/prep8.sh (download, duplicates, leak check, embeddings, checksums) on one rented GPU; DEVIATIONS.md; then
cloud/test8.sh: checksums (data, picker, checkpoints), smoke run on 2 DEV datasets, final8/run8.py run, analyze.
Nothing is tuned after the data are downloaded.
