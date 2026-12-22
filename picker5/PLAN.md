# Picker v5 and test 10 (Dec 22, written before any v5 code runs)

Same hard pick as v1-v4 (run every option, read label-free clues, keep ONE answer, no mixing). picker4/ and final9/
stay frozen as test 9's record; v5 lives here. Background, test 9 (final9/RESULTS.md, fresh data): v4 0.300 vs
GMM 0.244 on 32 real sets (+0.056 [+0.019, +0.094]), 0.890 vs 0.566 on shapes, beat ClustRecNet and v2. **But
Leiden alone scored 0.299 on the real sets: v4 matched the best single option, it did not beat it.** Perfect pick
0.369, so about 0.07 is left on the table, almost all of it on real data (shapes: 0.890 vs perfect 0.897).

What test 9's results show (raw9.json, read on the Mac, no model run):
- **The pick flips between samples.** On airbus_wind_turbines v4 picked KMEANS / UMAP-HDBSCAN / SPHERE on seeds
  0 / 1 / 2; uji_indoor_building WARD / HDBSCAN / GMM; arem_activity SHAPES / GMM / HDBSCAN. A pick that changes
  with the sample is partly noise.
- **A few sets are most of the gap:** atis_intent (-0.35 to perfect: every option near 0 except one),
  airbus_wind_turbines (-0.24), uji_indoor_building (-0.23; GMM alone 0.50, v4 0.33).
- In cross-validation (picker4/results/cv4.md) Leiden alone was the best single option too (0.387 vs v4 0.419), so
  the tie on test 9 is the honest bar: **v5 has to beat Leiden alone, not only GMM.**

## 1. What changes (and what does not)
Options (the 11 of v4, same settings and pinned versions), clues, practice problems: **unchanged**. v5 is trained
from v4's practice file (picker4/results/practice4.npz, 6,908 problems), so no new embeddings or option runs are
needed for development. Not done, with reasons:
- *Test 9's sets as extra practice data:* their embedded files were deleted with box 3 (rebuilding them costs a GPU
  box), and v4's learning curve was flat after half the data (0.406 / 0.423 / 0.419 at 25 / 50 / 100%).
- *Caution / falling back to a default:* tried as v3 (picker/PLAN.md); it did not fix confident wrong picks.
- *New options:* they raise the ceiling but the gap to the ceiling is the problem now.

Four candidate pickers, all fixed now:
- **V1 vote:** v4's models unchanged; the predicted scores are averaged over the dataset's 3 samples (seeds 0, 1, 2)
  and ONE option is picked for the dataset; its score is that option's mean over the 3 samples. Targets the flipping.
- **V2 shared:** one HistGradientBoostingRegressor (same settings as v4: 300 trees, rate 0.05, min leaf 20) over
  (problem, option) rows instead of one model per option: data clues + this option's 13 clues + the same minus the
  best option's + its 10 agreements with the others + which option it is (one-hot). Target: ARI minus the row mean.
  Lets every option learn from all 11x rows. With the vote.
- **V3 pairwise:** one model per pair of options predicting ARI_i - ARI_j (55 models, v4's features); an option's
  score is its mean predicted margin over the other 10. Learns "which of these two" directly. With the vote.
- **V4 blend:** the average of V1's, V2's and V3's predicted scores (each first divided by its own spread on the
  training folds). With the vote.

## 2. Gate and adoption (fixed now)
Exactly v4's gate: leave-family-out GroupKFold(5) by family on practice4.npz (same folds as cv4), the 106 whole real
sets one vote each, paired bootstrap (4,000, seed 0). **V0 = v4 as it is** is rerun on the same folds as the control
(it must reproduce cv4's 0.419; if not, stop and find out why before anything else).
**Adoption:** take the candidate with the highest mean on whole real sets. It is adopted only if (a) its mean beats
V0's, (b) its gain over **LEIDEN alone** has the whole 95% interval above 0, and (c) on held-out shapes it is not
more than 0.01 below V0. Otherwise **v4 goes to test 10 unchanged** (test 10 then still asks the Leiden question).
Also reported, never used to choose: each candidate vs V0 and vs GMM with intervals, how often the pick flips
between a dataset's samples (V0 vs the vote), per-kind scores, worst loss to Leiden.

Picking the best of four on cross-validation flatters the winner a little; test 10 is the check, not the CV number.

## 3. Test 10 (pre-registered after the adoption, before any test-10 download)
**Data.** A NEW candidate list (`final10/CANDIDATES.md`, same rules as tests 8-9: the label says what the thing is,
2-20 groups, no login, no family used in any earlier test, practice set, reserve or the 618-table pool;
picker5/used_names.txt), plus the 7 test-9 reserves that no model ever ran on (sorghum_weeds, malaria_cells,
hurricane_damage, student_question_subject, rosetta_code_language, mathqa_category, mhealth_activity). Families are
put in a random order per kind (seed 10) BEFORE anything is downloaded and committed; test 10 takes the first
**16 image, 16 text, 8 table** families, the rest are reserves in that order. More sets than test 9 (40 vs 32)
because v5 vs Leiden is a smaller difference than v4 vs GMM. Test 9's preparation rules and fixes (loaders, 429
wait, split-only parquet, missing-image drop rule, leak check, near-copy check) carry over unchanged.
**Protocol:** as tests 4-9 (3 samples of 800, seeds 0-2, spread by nearest neighbour, ARI on all points). The
voting picker sees the same 3 samples every option alone sees, and gives one pick per dataset.
**Hypotheses (exact wording in final10/PREREGISTRATION.md):** v5 beats GMM + BIC on real data (H1) and on 40 fresh
shapes (H2); **v5 beats Leiden alone on real data (H3, the new claim)**; not worse than GMM (margin 0.05, H4);
secondary: v5 beats v4 (H5). Also reported: every option alone, ClustRecNet, TabClustPFN, perfect pick.
If v4 is kept by the gate, test 10 runs v4 with the same hypotheses (H5 dropped).

## 4. Pre-mortem
1. *The vote helps CV only because the 3 samples overlap heavily on small sets.* -> Same in test 10 by design (the
   samples are the protocol's); reported per size.
2. *V2/V3 overfit; the blend wins CV by luck.* -> Settings fixed here, no tuning; test 10 decides.
3. *Test 10 too small to separate v5 from Leiden.* -> 40 real sets; if the difference is real but small the interval
   may still cross 0, and the result is reported as is (no extra sets after seeing results).
4. *Candidate list leaks a family used before.* -> used_names.txt check, the table leak check, the near-copy check
   against v4's practice samples (picker4/practice, 2,000-point raw samples).
5. *Hugging Face rate limits again.* -> Exact files listed from the Mac before the box starts (as hf_files.json).
6. *Cost creep (test 9 cost $3.93 vs $0.90 quoted).* -> Each box quoted to Asher before renting; the quote includes
   prep retries this time.
7. *Leiden's own randomness.* -> Leiden uses seed 0 as in v4/test 9; no re-seeding.

## Steps and cost
1. picker5/pick5.py (train5 = V0-V4 + gate) and final10/CANDIDATES.md + order (Mac, free; commit + push).
2. One CPU box: upload practice4.npz (25 MB), run train5 (~15 min, ~$0.10-0.20). Adoption written here.
3. final10/PREREGISTRATION.md, commit + push; then prep + test 10 on a GPU box (~$3-4 with retries).

## Result (Dec 22 ~09:18, results/cv5.md): GATE PASS, V3 pairwise + vote adopted for test 10
One box (32-core RTX 4060 Ti, Utah, $0.11; a first box never started and was deleted at $0). V0 reproduced cv4
exactly (0.419), so the folds and code match v4's.
| Version | whole real | vs V0 | vs LEIDEN alone | shapes |
|---|---:|---:|---:|---:|
| V0 (v4 as is) | 0.419 | | +0.032 [+0.008, +0.062] | 0.910 |
| V1 vote | 0.423 | +0.004 [-0.001, +0.010] | +0.036 [+0.012, +0.065] | 0.910 |
| V2 shared + vote | 0.426 | +0.007 [-0.006, +0.018] | +0.039 [+0.013, +0.069] | 0.908 |
| **V3 pairwise + vote** | **0.428** | **+0.009 [+0.001, +0.018]** | **+0.041 [+0.016, +0.071]** | **0.911** |
| V4 blend + vote | 0.425 | +0.007 [+0.001, +0.012] | +0.039 [+0.014, +0.068] | 0.911 |
LEIDEN alone 0.387, GMM 0.347, perfect pick 0.491. **Adoption rule: V3 (best mean, beats V0, interval vs LEIDEN above
0, shapes not lower). Test 10 uses results/picker_v5.joblib** (103 MB, too big for GitHub: kept on the Mac, sha256
13ddc52fed580235f3a01c34f1f1d9fd1a6b814889f2d7df7e058636295f5a89).
Honest reading: the gain over v4 is small (+0.009). v4's pick changed between a dataset's 3 samples on 75% of the
whole real sets; the vote removes that, but it moved the mean only +0.004. **And V0 (v4) already beat Leiden in this
CV (+0.032) yet tied it on test 9's fresh data**, so the CV bar against Leiden is weak evidence: test 10 is the real
question.
