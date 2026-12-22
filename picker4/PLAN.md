# Picker v4 (Dec 21, written before any v4 code runs): more practice data, more options, same hard pick

Same idea as v1-v2 (picker/PLAN.md): run every option on the dataset, look at the data and each option's answer
(no labels), and use the ONE answer predicted best (argmax, no mixing). picker/ and final8/ stay frozen as test 8's
record; v4 lives here. Background: test 8 (final8/RESULTS.md) picker v2 0.418 vs GMM 0.376 on fresh real data
(+0.042 [+0.0003, +0.088], borderline); perfect pick 0.457. v2's worst misses were confident wrong picks, and v3
showed caution and re-weighting do not fix them (picker/PLAN.md). The bet: more varied practice data fixes them,
and more options raise the ceiling.

## 1. Data first: one candidate list, split at random BEFORE any practice data is built
- `CANDIDATES.md`: ~80 new labelled sets (images, text, tables; same rules as test 8: label says what the thing is,
  2-20 groups, no login), each with a family (sets sharing a source or lab = one family).
- `split.py` (seed 9, fixed now) shuffles FAMILIES within each kind and deals them out: test 9 gets 14 image, 12
  text and 6 table families plus the next 4 / 3 / 4 as reserves, in that order; every other family is practice. Nobody chooses which set
  goes where. `SPLIT.md` is committed and pushed before anything is downloaded.
- Test 9's list is frozen at that commit. Practice may never use a test-9 set or reserve, and test 9 may not use any
  practice source (tests 4-8, dev, pool, synthetic, the new practice half).

## 2. Practice problems (all label-free clues; labels only score)
| Source | Problems |
|---|---|
| everything v2 learned from (tests 4-7 real, dev, 618 pool tables, 600 shapes) | ~2,900 |
| test 8 (now spent): 29 real sets x (3 whole + 24 group subsets), 40 shapes | ~820 |
| new practice half (~40 families), each embedded THREE ways (images: CLIP ViT-L/14 openai, CLIP ViT-B/32 openai, DINOv2-base; text: all-mpnet-base-v2, all-MiniLM-L6-v2, e5-base-v2; tables: as is, once) x (3 whole + 24 subsets) | ~3,000 |
| fresh synthetic shapes (convention.sample, seeds 30000+) | 1,400 |
**~8,000 problems.** Every set goes through test 8's rules (`finish`: 20,000 cap, PCA to 16, z-score). The SAME set
under different embeddings is ONE family (it never sits on both sides of a fold). The list is shuffled (seed 0) so a
run cut off by its time budget still has every kind; the run saves every batch.

## 3. Options: 11 (each on the same 800-point sample, 3 stability resamples of 500 as v2)
Kept: **GMM** (hybrid.gmm_fit, exactly the baseline), **SPHERE**, **HDBSCAN** (min_cluster_size 10), **SHAPES**
(ckpt_vbig_control_q2.pt), **GRAPH** (kNN-15 random walks). New (settings fixed now, no tuning):
6. **KMEANS**: k-means (n_init 4, seed 0), k 2-20 by silhouette (the textbook default).
7. **WARD**: Ward agglomerative, k 2-20 by silhouette.
8. **SPECTRAL**: spectral clustering on the 15-nearest-neighbour graph, k 2-20 by the largest eigengap.
9. **LEIDEN**: Leiden communities (leidenalg, modularity, seed 0) on the 15-nearest-neighbour graph.
10. **UMAP-HDBSCAN**: UMAP (15 neighbours, 5 dims, min_dist 0, seed 0), then HDBSCAN (min_cluster_size 10), the
    common recipe for embeddings (BERTopic).
11. **UMAP-GMM**: the same UMAP, then GMM + BIC.
Not added: TabClustPFN (one GPU call per problem, and only 0.263 on test 8). Any option that crashes or passes 60 s
on a problem returns one group (scored as such; a slow or broken option is a real cost, not hidden).

## 4. Clues and picker
Per option: v2's 13 clues (groups, largest share, noise share, silhouette, stability mean/min/spread, neighbour
agreement, Calinski-Harabasz, Davies-Bouldin, evenness, agreement with the others) and each minus the best option's;
agreement for every pair; data clues (size, features, spread, GMM fit signals, shape-model pair statistics). The
practice file stores these per option, so the 5-option and 11-option pickers are built from the same run.
Picker: as v2 (one HistGradientBoostingRegressor per option: 300 trees, rate 0.05, min leaf 20; target = the option's
ARI minus the row mean; argmax). The neural set picker of the Desktop note is NOT part of v4 (see 7).

## 5. Gate and adoption (fixed now)
Leave-family-out cross-validation, 5 folds (GroupKFold by family). Scored on the WHOLE real sets in their standard
embedding (tests 4-8 and the new practice half: ~115 sets, one vote each), paired bootstrap over sets (4,000, seed 0).
Three versions on the same folds:
- **A = v2 recipe**: 5 options, trained only on v2's practice sources (the control).
- **B**: 5 options, all v4 practice data (does more data help?).
- **C**: 11 options, all v4 practice data (do more options help on top?).
A version **passes** if its gain over GMM has the whole 95% interval above 0 and it is not below GMM on held-out
shapes. **Test 9 uses the better of B and C (higher mean on whole real sets) only if it passes and beats A's mean;
otherwise v2 stays.** Also reported, not used to choose: learning curve (25 / 50 / 100% of families), per-kind
scores, how often each option is picked, perfect pick.

## 6. Test 9 (pre-registered after the adoption, before any test-9 download)
Data: the frozen test-9 half of the split (section 1), test 8's rules, the FIXED table leak check
(realpool/leak_check.check_table) plus a new near-copy check for images and text: a test set is dropped if more than
1% of its points have a practice point at cosine > 0.99 in the same embedding. At least 20 real sets or test 9 waits.
Hypotheses (exact wording in PREREGISTRATION.md): v4 beats GMM + BIC on real data and on 40 fresh shapes; beats
ClustRecNet on real data; not worse than GMM (margin 0.05); secondary, low power: beats picker v2. Every option alone
(including k-means + silhouette and UMAP + HDBSCAN, the common practice baselines) and TabClustPFN reported; ML2DAC
exploratory if it installs.

## 7. Pre-mortem: what could go wrong, and what this plan does about it
1. *Test sets eaten by practice* (fresh data is scarce). -> Random family-level split, committed before any
   download (section 1).
2. *Same data under three embeddings leaks across folds.* -> One family per set, whatever the embedding.
3. *More options make picking harder* (ceiling up, accuracy down). -> B vs C on the same folds says which wins; the
   rule is fixed now.
4. *New options are slow* (UMAP, spectral x 4 runs per problem). -> Smoke run times every option; 60 s cap per
   option; time budget per run; problem list shuffled so a cut-off run is still balanced. Cost from the smoke timing,
   told to Asher before the full run.
5. *Library versions change answers between practice and test 9.* -> requirements pinned in `requirements.txt`
   (umap-learn, leidenalg, igraph, scikit-learn, torch 2.5.1+cu124), versions printed into every log; test 9 uses the
   same file.
6. *Tuning on the CV numbers.* -> Options, settings, versions A/B/C and the rule are fixed here; any change is logged
   in this file BEFORE it is rerun. Learning-curve and sensitivity numbers never choose.
7. *Big sources dominate.* -> The gate scores whole sets, one vote each.
8. *Near-duplicate images/texts between practice and test 9* (HF copies of the same photos). -> The near-copy check
   (section 6), in addition to the family split.
9. *A neural picker overfits ~150 families.* -> Left out of v4. Only if the learning curve is still rising clearly
   at 100% is a v5 with more data / a neural picker worth paying for.
10. *Embedding jobs repeat test 8's failures.* -> Its fixes carry over: DISK 60 GB, torch pinned with a version
    guard, batch-by-batch decoding, HF caches cleared between sets, certifi CA bundle, never killing a prep job
    whose script deletes the box, pull results before a box is deleted, avoid_ips.txt.
11. *Uploading GBs again.* -> Upload only code, the two checkpoints needed, test 8's data and the new practice npz.
12. *Cost creep.* -> Each box is quoted to Asher before renting: embedding (~$1), practice run (~$1.5), test 9
    (~$1). Total ~$3.5.

## Steps
1. CANDIDATES.md (research) -> split.py -> SPLIT.md, committed + pushed. 2. prep4.py (practice-half embeddings, 3 per
set) on a GPU box. 3. pick4.py: 11 options, smoke, full run, train (A/B/C, gate, adoption). 4. Test 9:
PREREGISTRATION.md, prep, run, analyze, site + email.

## Candidate decisions (Dec 21, before split.py runs; CANDIDATES.md has 94 rows, candidates.json is the machine copy)
Fixed by rule, not case by case:
1. **Every [DOUBT] row is dropped** (8): domainnet_domain, office_home_domain (domain is close to "style"),
   rice_grain_variety, nordic_langid, south_african_langid (non-English text, English embedders), hydraulic_cooler,
   ucr_strawberry, cardiotocography.
2. **Sequence tables needing a per-sequence recipe are dropped:** spoken_arabic_digit (frame-level), character_trajectories
   (variable length). Time-step tables (activity sensors, N-BaIoT) are used as rows, one row per sample, as the files are.
3. **CFPB:** the two renamed pairs are merged (every product name starting "Credit reporting" -> one group, "Credit card"
   -> one group), so 7 groups. Text rows with an empty text are dropped in every text set.
4. **Image memory rule:** a set with more than 30,000 rows is first cut to 30,000 at random (seed 6), then test 8's rules
   (exact duplicates, 20,000 cap). patch_camelyon uses its `validation` split (32,768), rvl_cdip its `test` split.
5. **Practice tables are not built** (the 618 pool tables already cover tables; each needs its own loader). Table
   families dealt to practice stay reserved (never test data later).
Result: 84 candidates (35 image in 35 families, 26 text in 25, 23 tables in 21). split.py deals families as written in
section 1 (test 9: 14 image, 12 text, 6 table; reserves 4 / 3 / 4); practice gets 17 image + 10 text families.

## Result (Dec 21 ~21:25, results/cv4.md): GATE PASS, C adopted for test 9
Box 1 (embeddings, $1.31): 27 practice sets x 3 embeddings, no failures. Box 2 (practice run + training, $0.43):
6,908 problems (one-group problems skipped by rule), 2,706 families; 106 whole real sets scored (held out by family).
| Version | whole real | vs GMM | vs A |
|---|---:|---:|---:|
| A (v2 recipe) | 0.379 | +0.032 [+0.012, +0.054] | |
| B (5 options, v4 data) | 0.388 | +0.041 [+0.019, +0.064] | +0.009 [-0.002, +0.021] |
| **C (11 options, v4 data)** | **0.419** | **+0.072 [+0.044, +0.100]** | **+0.040 [+0.022, +0.056]** |
GMM alone 0.347; perfect pick among 5 options 0.430, among 11 0.491; all three keep shapes at 0.91 (GMM 0.61).
**Adoption rule: C (better of B and C, passes, beats A). Test 9 uses picker_v4.joblib (11 options).**
Reading: more data alone helped a little (B - A +0.009, n.s.); the six new options helped clearly (C - A +0.040).
Learning curve for C: 25% of families 0.406, 50% 0.423, 100% 0.419: flat after half the data, so a bigger practice
set or a neural picker is not the next lever. Worst loss grew (-0.470 vs -0.392): more options, bigger possible misses.
Development evidence only (CV on spent data); the claim needs test 9.
