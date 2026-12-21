# Asher's hard picker (Dec 21): look at the data, pick ONE method, use its answer as is

No mixing, no blending (temperature 0): for each dataset the picker predicts how well each method will do and uses
the answer of the one it predicts best. Written before any code runs; the gate below is fixed now.

## Options (each run on the same 800-point sample)
1. **GMM** = GMM + BIC exactly as the baseline (proto/hybrid.py gmm_fit, sklearn).
2. **SPHERE** = the same GMM + BIC on the directions of the points from their centre (cosine geometry).
3. **HDBSCAN** (min_cluster_size 10, as tests 4-7).
4. **SHAPES** = the shape transformer alone (ckpt_vbig_control_q2.pt, as "OLD MODEL" in test 7).
5. **GRAPH** = communities of the 15-nearest-neighbour graph (8-step random walks), decoded like the model.
The real sklearn GMM is an option, not the model's broken copy (proto/results/bells_check.md).
Test 7, perfect pick among these: real 0.342 vs GMM 0.256; shapes 0.916 vs GMM 0.651.

## Practice problems (all spent or training data; none can be used by test 8)
- The 59 real sets of tests 4-7: 3 samples of the WHOLE set when it has at most 20 groups (exactly the test setup),
  plus 24 problems each made from a random 2-20 of its groups (up to 5,000 points, z-scored again).
- The 71 dev sets: the whole set + 4 group subsets each.
- The 618 training-pool OpenML tables: one problem each (a random 2-20 of the groups if more than 20).
- 600 fresh synthetic shape problems (convention.sample, seeds 20000+).

## Clues the picker sees (no labels, ever: the clue code never receives y)
Per method: groups found, largest group's share, noise share, silhouette, and STABILITY (the method rerun on 500 of
the 800 points: does it give the same answer on them?). Between methods: agreement (ARI) for all 10 pairs. Data:
features, size, spread over the top 3 directions, GMM's fit signals, the shape model's pair statistics.

## Picker
One gradient-boosted regressor per method predicts (that method's ARI) minus (the average of all five); the pick is
the largest prediction (argmax). Settings fixed now (300 trees, rate 0.05, min leaf 20), no tuning.

## Gate (fixed now): honest estimate by leave-FAMILY-out cross-validation (5 folds)
Families keep related data together (CIFAR-10 with CIFAR-100; ImageNet subsets; digit sets; single-cell; cytometry;
news text; Stack sites; COIL; each pool table and synthetic problem is its own family).
Scored on the held-out WHOLE real sets (the test-like problems), mean per set, paired bootstrap over sets (4,000,
seed 0): **pass if picker minus GMM has its whole 95% interval above 0, and the picker is not below GMM on held-out
synthetic shapes.** Only a pass justifies test 8 (fresh data, pre-registered as before).

## Pre-mortem: what could go wrong, and what this plan does about it
1. *Memorizing datasets.* Subsets of one dataset share points; held-out scores would be inflated. -> Folds split by
   family, never by problem.
2. *Big sources dominate.* 25 problems from CIFAR outweigh one table. -> The gate scores whole sets, one vote each.
3. *Practice unlike the test.* Earlier pickers learned on synthetic puzzles and tables, then met embeddings (tests 4-5
   lost to GMM). -> Most practice problems now come from real image / text / cell embeddings.
4. *Group subsets look different from real sets.* PCA was fitted on the whole set, so a subset's groups use less of
   the 16 directions. -> The whole-set problems are in the mix and are what the gate scores.
5. *Labels leaking into clues.* -> The clue function takes only the sample and the methods' answers; the true number
   of groups is never a clue.
6. *Ties and noise targets.* On emotion / imdb every method scores ~0; a "who won" label is noise there. ->
   Regression on each method's score relative to the others: ties cost nothing.
7. *Tuning on the CV numbers until something passes* (the dev-data trap of test 7). -> Settings and gate fixed here;
   any later change is logged in this file before rerunning.
8. *Test 8 contamination.* -> Every source above is listed in practice_sources.json; test 8 may use none of them,
   nor near relatives (same images, same corpus).
9. *Ops.* GPU + worker processes: the worker pool starts before CUDA. Upload only the two checkpoints needed (not
   6.5 GB). Data saved every batch and a time budget, so a cut-off run still leaves results. Smoke test of 6
   problems with timing before the full run. Box deleted after a verified pull.
10. *Cost.* Estimate before the run from the smoke timing; 2,941 problems (150 whole real, 1,218 real subsets, 71 + 284 dev, 618 pool, 600 synthetic; 1,326 families), ~30-40 min on 24 cores + one GPU.

## Deviations (logged after the run, Dec 21 12:15)
1. 31 of the 600 synthetic problems were skipped: convention.sample needs clusterability/prior2.py for its higher-D
   "gap" shapes, and I left clusterability/ out of the upload. 2,908 of 2,941 problems ran. Nothing else changed.

## Result (results/cv.md): GATE PASS
Whole real sets, held out by family (50): picker 0.401 vs GMM 0.357, +0.045 [+0.011, +0.078]; perfect pick 0.455.
Synthetic: picker 0.914 vs GMM 0.610. This is development evidence (these sets were seen before, and the option list
was chosen after looking at test 7). The claim needs test 8 on fresh data.

## v2 (Dec 21 ~12:45, written before running it): a closer look at each method's answer
Asher: decide from each method's input AND output, more accurately. v2 keeps v1's 57 clues and adds, per method:
neighbour agreement (do a point's 10 nearest neighbours share its group?), stability on 3 resamples (mean, min,
spread), Calinski-Harabasz, Davies-Bouldin, evenness of group sizes, agreement with the other four; then every
per-method clue minus the best method's value (162 clues). Same practice problems, same folds, same settings.
Problems with fewer than 2 groups are skipped by rule (scope 2-20; they were the 31 "skipped" synthetic ones).
**Adoption rule (fixed now): test 8 uses v2 only if v2 passes the same gate AND beats v1 on the held-out whole real
sets; otherwise v1.** Choosing v2 this way is still development; only test 8 counts.

## v2 result (results/cv_v2.md): GATE PASS, adopted for test 8
Whole real sets (50, held out by family): v2 0.410 vs GMM 0.357, +0.053 [+0.020, +0.086]; v1 on the same problems
0.398 (+0.042 [+0.009, +0.074]); v2 minus v1 +0.012 [+0.002, +0.023]. Shapes 0.917 vs GMM 0.610. 2,900 problems
(one-group problems skipped by rule). **Test 8 uses picker v2 (results/picker_v2.joblib).**

## v3 (Dec 21 ~13:35, written before running it; for the NEXT test, not test 8)
Asher: (a) do not weigh every practice problem evenly, weigh them by how much they look like the real data the picker
is for: real and dev problems 1, synthetic 0.5, pool tables 0.25 (all methods score ~0.06 there); (b) start from GMM
and switch only when another method is predicted better by more than 0.05. Same problems, folds and settings as v2;
margins 0.02 / 0.1 reported for sensitivity only. Adoption rule: v3 ("both") replaces v2 for the next test only if it
passes the gate and beats v2 on the held-out whole real sets. Test 8 stays on v2 (frozen in final8/).

## v3 result (results/cv_v3.md): NOT adopted, v2 stays
Whole real sets: v2 0.410 | weights only 0.405 | GMM default only 0.398 | both 0.405 (v3 - v2 -0.005 [-0.016, +0.005]).
Neither idea helped; the worst loss (rt_iot, -0.39 vs GMM) is unchanged because the picker is confidently wrong there,
so a 0.05 margin does not stop it. The fix has to make the picker less wrong, not more cautious.
