# Decision rules for the SECOND pre-registered test (written and committed BEFORE any result of these candidates exists)

Written Dec 18, 2026, ~23:00 PST, while the candidates were still training on Vast (instance 66743545). At this point
no candidate below except `s1` and the three exploration fine-tunes (`gauss`, `ab_control`, `adapt_best`) has been
evaluated on anything.

## Candidates (all with switch = 1 and test-time averaging over 8 views, as in the first test)
1. `s1`: the model of the first pre-registered test (reference).
2. `big`: 21.6M parameters (d 384, 12 layers), trained from scratch on the switch mix + 15% overlapping Gaussians
   (`cloud/scale.sh`). Checkpoint: `ckpt_big.pt` (end of training; `_best` is not used, to avoid selecting on noise).
3. `ens3-new`: pair probabilities averaged over `ens1`, `ens2`, `ens3` (fine-tuned from s1 with Gaussian share
   0.15 / 0.3 / 0, `cloud/scale.sh`), end-of-training checkpoints.
4. `ens-all`: average over `s1`, `gauss`, `ab_control`, `ens1`, `ens2`, `ens3` (every s1-family model).
5. `big + ens-all`: the average of candidate 2 and candidate 4 (equal weight for the two).

(The exploration combination s1 + gauss + ab_control, dev 0.615, is NOT a candidate: it was picked out of 15
combinations after seeing their dev scores.)

## Rules
- **Dev score** = mean of (mean ARI on the 56 2-D dev datasets, mean ARI on the 15 higher-D dev datasets), auto K,
  `final/subsamples_dev.npz` (same as the first test).
- **No synthetic regression**: a candidate is excluded if it loses more than 0.01 versus `s1` on any synthetic group of
  `proto/eval_convention.py` (switch = 1), or more than 5 points on the one-cluster check of `explore/quick_eval.py`.
- **Choice**: the highest dev score among the remaining candidates. If two are within 0.005, prefer the one with
  fewer total parameters (s1 < ens3-new < big < ens-all < big + ens-all).
- If no candidate beats `s1` by at least 0.005, `s1` stays and there is no second test of a new model.
- Nothing else is tuned. The winner, the frozen test groups (from `testsets2/`, assembled by a separate process that
  ran no model on them) and the hypotheses go into `final2/PREREGISTRATION.md`, committed before the test data is
  touched by any model or baseline.

## Planned hypotheses (to be confirmed in PREREGISTRATION.md, on the new untouched real data)
- H1 winner vs HDBSCAN (min_cluster_size 10), auto K.
- H2 winner vs GMM + BIC (the baseline that tied us in the first test), auto K.
- H3 winner vs TabClustPFN, auto K.
- H4 winner vs `s1` (is the new model better on data nobody has seen?).
Paired bootstrap over datasets (4000 resamples, seed 0); "better" only if the whole 95% CI is above 0.
