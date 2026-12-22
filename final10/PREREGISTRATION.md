# Test 10: pre-registration (written, committed and pushed before any test-10 download and before any model runs on test-10 data)

**Question.** Does picker v5 (run 11 methods, read label-free clues from the data and from each method's answer,
score every method with pairwise models, take ONE vote over the dataset's 3 samples, keep that method's answer; no
mixing) beat the Gaussian mixture on fresh real data with 2-20 groups and on fresh shapes, and does it beat the
best single method, **Leiden alone**?

Why now: in test 9 (fresh data, final9/RESULTS.md) picker v4 beat GMM + BIC (+0.056 [+0.019, +0.094]) but Leiden
alone scored 0.299 against v4's 0.300: v4 matched the best single method, it did not beat it. Picker v5
(picker5/PLAN.md, gate in picker5/results/cv5.md, Dec 22) scored 0.428 vs v4 0.419 in leave-family-out
cross-validation (+0.009 [+0.001, +0.018]) and +0.041 [+0.016, +0.071] over Leiden alone. v4 also beat Leiden in
that cross-validation (+0.032) and then tied it on fresh data, so that number is not evidence; this test is.

## Data (frozen before any download: final10/ORDER.md, order.json, candidates_all.json; commit b2086a5)
The candidate list final10/CANDIDATES.md (54 new labelled sets, every [DOUBT] row dropped by rule, none sharing a
family, source or lab with any earlier test, practice set or the 618-table pool) plus the 7 test-9 reserves no model
ever ran on, put in a random order per kind (seed 10) by order10.py before anything was downloaded. Test 10 takes the
first **16 image, 16 text and 8 table** families; the rest are reserves, used in that order when a set fails.
Rules (as test 9; picker4/PLAN.md and final9/DEVIATIONS.md):
- label filters fixed in candidates_all.json; rows with an empty text or a missing / undecodable image dropped;
  exact duplicates removed; more than 20,000 points -> fixed random 20,000; images CLIP ViT-L/14 (openai), text
  all-mpnet-base-v2; more than 16 features -> PCA to 16; z-score.
- tables: time-step / large tables cut to 200,000 random rows (seed 6) first; the fixed leak check
  (realpool/leak_check.check_table) against the training pool.
- images and text: the near-copy check against v4's practice samples (more than 1% of points at cosine > 0.99 ->
  dropped).
- a set that is unobtainable, fails a check, or ends with fewer than 2 or more than 20 groups is replaced by the next
  reserve of its kind. A set that fails because of OUR loader bug is fixed and keeps its place (as tests 8-9),
  recorded in DEVIATIONS.md before any model runs.
- Test 10 needs at least 30 real datasets, or it is postponed.
- Plus 40 fresh synthetic shape datasets (proto/convention.sample, seeds 10000-10041; 10003 and 10005 had one
  group and were skipped by the rule; built on Mac Dec 22, data/manifest_synth.json).
Data checksums (FROZEN_SHA256.txt) and DEVIATIONS.md are written and pushed after preparation and BEFORE any model runs.

## Protocol (as tests 4-9)
Per dataset, 3 samples of 800 points (numpy default_rng([seed, n]).permutation, seeds 0, 1, 2; all points if fewer);
every method clusters the same samples; labels spread to all points by nearest neighbour; ARI against the true labels
on all points; the dataset's score is the mean over its 3 samples. Picker v5 makes ONE pick per dataset from the
three samples (the mean of its scores over them); its score is that option's mean over the 3 samples, exactly how
every option alone is scored.

## Methods (all fixed now)
- **PICKER v5 (primary)** = picker5/pick5.py: picker v4's 11 options and clues unchanged (picker4/pick4.py; settings
  picker4/PLAN.md 3; versions picker4/requirements.txt), the frozen pairwise models picker5/results/picker_v5.joblib
  (sha256 in CHECKPOINTS_SHA256.txt; 103 MB, kept off GitHub, uploaded from the Mac), pick5.predict + pick5.pick_vote.
- **GMM + BIC** = proto/hybrid.py gmm_fit, as tests 5-9 (also one of the options).
- **LEIDEN alone** = the LEIDEN option of picker4/pick4.py exactly (15-nearest-neighbour graph, modularity, seed 0).
- **PICKER v4** = test 9's picker, unchanged (picker4/results/picker_v4.joblib), one pick per sample as in test 9.
- Secondary (reported, no claims): each other option alone, ClustRecNet (as test 9), TabClustPFN (as test 9, its code
  uploaded this time), the perfect pick among the 11 options (uses labels: a ceiling, not a method).

## Hypotheses (paired bootstrap over datasets, 4,000 resamples, seed 0; 95% intervals)
- **H1:** PICKER v5 better than GMM + BIC on real data (whole interval above 0).
- **H2:** PICKER v5 better than GMM + BIC on the fresh shapes (whole interval above 0).
- **H3:** PICKER v5 better than LEIDEN alone on real data (whole interval above 0).
- H4 (secondary): PICKER v5 not worse than GMM + BIC on real data (lower end above -0.05).
- H5 (secondary, low power): PICKER v5 better than PICKER v4 on real data.

**Claim rule.** "Beats the Gaussian mixture on fresh real data with 2-20 groups and on shapes" only if H1 and H2 both
hold. **"Beats the best single method (Leiden)" only if H3 holds.** "Improves on v4" only if H5 holds. If H1 fails
but H4 holds: "as good as the Gaussian mixture on real data". Anything else is reported as not shown. Power note
(written now): the cross-validation gap to Leiden (+0.04) shrank to 0 for v4 on fresh data; if v5's true gap is
about +0.03, 40 sets may well give an interval that crosses 0, and that will be reported as "not shown", with no
extra sets added afterwards. Results go into the paper and on the site whichever way they come out.

## Run
One rented GPU: cloud/test10.sh prepares the data (final10/prep10.py), writes checksums, then WAITS; DEVIATIONS.md
and FROZEN_SHA256.txt are committed and pushed from the Mac; only then the run is released on the same box:
checksums (data, pickers, checkpoints), smoke run on 2 DEV datasets, final10/run10.py run, analyze. Nothing is tuned
after the data are downloaded. Loaders for the frozen sets may be written and checked against file listings before
the box starts (no model, no labels used to choose anything).

## Amendment 1 (Dec 22, after the pre-registration commit e86ed56 and BEFORE any test-10 download or model run)
Added so the test answers the questions a reviewer asks first. **All secondary: no claim depends on them, H1-H5 and
the claim rule are unchanged.**
- **Choosing by an internal index instead of the picker** (the standard label-free way to choose among clusterings),
  among the same 11 options on the same samples, one choice per sample, from the clues every picker already sees
  (picker4/pick4.blocks): pick by **silhouette** (highest), **Calinski-Harabasz** (highest), **Davies-Bouldin**
  (lowest), **stability** (highest mean ARI with the 3 resamples), **agreement** (highest mean ARI with the other
  10 answers). An answer with one group is never chosen by an index. Reported: each one's mean ARI and v5 minus it
  with a 95% interval, real and shapes (final10/run10.py INDEX_PICKERS, index_picks).
- **AMI** (adjusted mutual information) as a second score next to ARI, for v5, v4, GMM, Leiden, the index pickers
  and the perfect pick; H1 and H3 recomputed with AMI (reported, not tested).
- **Wilcoxon signed-rank p-value** next to every bootstrap interval for H1-H5 (the bootstrap still decides).
- **Cost:** CPU-seconds per sample to run all 11 options.
- After test 10 (exploratory, separate, not part of this test): ML2DAC (AutoML for clustering, Treder-Tschechlov et
  al. 2023) on the same samples if it installs, reported as exploratory.

## Amendment 2 (Dec 22, BEFORE any test-10 download or model run; decided from file listings only)
The loaders were written and checked against file listings and headers (no data, no labels, no model). Two rules
follow from what they found, both about obtaining files, neither about labels or results:
- **Download limit:** a set whose files for its frozen split exceed **20 GB** counts as unobtainable for this test and
  is replaced by the next reserve of its kind (test 9 lost ~5 h to one 45.7 GB set). From hf_files.json this affects
  **mic21_domain (70.4 GB, test-10 image #5)** and geode_objects (67.9 GB, image reserve). Every other set is under
  17 GB (largest: nffa_sem 16.7, cottonweed15 10.4, shopify_category 9.5).
- **pucrio_postures (table #4) is unobtainable by its frozen route:** the UCI zip holds only a 36-row example file
  and a link to a server that is offline. By the rule it is replaced by the first table reserve (fermi_4fgl_class).
  The Wayback Machine has a copy, but that is a different route than the frozen one, so it is not used.
- Image sets stored as file paths (domars16k_landforms, malaysian_fish) or above 6 GB are read one parquet file at a
  time (prep10.hf_images_stream): same rows, same order, same filters, same duplicate rule; images are kept after
  CLIP's own resize and centre crop (checked to give the identical CLIP input before use).
