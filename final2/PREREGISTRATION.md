# Pre-registration of the SECOND test (committed before any model or baseline is run on testsets2)

## 1. Model (selected on the dev set by DECISION_RULES.md, see dev_decisions.md)
**Winner = big + ens-all, with test-time averaging**: pair and noise probabilities of `proto/ckpt_big.pt` (weight 1/2)
and of the mean of `ckpt_conv_s1.pt, ckpt_gauss.pt, ckpt_ab_control.pt, ckpt_ens1.pt, ckpt_ens2.pt, ckpt_ens3.pt`
(weight 1/2), each averaged over 8 views (identity + 7 random rotations/reflections, seed 1234), switch = 1,
decoded by average linkage at 1/2 (auto K). Given-K variant: same probabilities, tree cut at the true K.
Code: `final2/run2.py` (class `Ens`, constant `WINNER`). sha256 (first 16 hex) of the checkpoints:
big 84b97ab9e9509f25, s1 6e38672d8d912b66, gauss b2b26d40e3587b70, ab_control 6220fb827c7723ba,
ens1 d6a912506b19ff15, ens2 d262962b73a1aaf2, ens3 e07aa7a890f0685d; grid (secondary) 69d7f2c85e422259.

## 2. Data
`testsets2/` (commit 2ff4fe3, sha256 of every file in `testsets2/FROZEN_SHA256.txt`): 99 labelled datasets that no
model or baseline in this project has been run on; list in `final2/groups/t2_all.txt`. Protocol identical to the first
test (`final/run.py prepare`): columns z-scored when D > 2, PCA to 16 when D > 16, 3 subsamples of <= 400 points
(seed = sum of the file name's characters), each centred and scaled; ARI on points whose true label is not noise.

**Unit of analysis = family** (`family()` in `final2/analyze2.py`): variants of one generator/source are averaged
first, so near-copies do not count many times. 66 families; multi-dataset families: disk (7), elki snn (9),
zelnik (6), square (5), smile (3), spherical (3), 2d-4c-no, dartboard, dense-disk, dim, donut, triangle (2 each).

## 3. Hypotheses (primary group: all 99 datasets / 66 families; auto K)
Paired bootstrap over families (4000 resamples, seed 0), 95% CI of the difference in family-weighted mean ARI.
"Better" only if the whole CI is above 0. Four tests, no multiplicity correction; all four are reported whatever they show.
- **H1** winner vs **HDBSCAN** (sklearn, min_cluster_size = 10).
- **H2** winner vs **GMM + BIC** (k = 1..10, n_init 2, reg_covar 1e-4; the baseline that tied us in the first test).
- **H3** winner vs **TabClustPFN, auto K** (released weights, same settings and venv recipe as the first test; run on the GPU box).
- **H4** winner vs **s1 + TTA** (the first test's model): does the new model generalize better to unseen data?

## 4. Secondary (reported, no claims rest on them)
Real-world datasets only (10: uci wifi, anuran calls, dry bean; rdatasets crabs, diabetes, olive, hawks; cran swiss
banknote, flea, coffee), 2-D (71) vs 3+ features (28), each source (barton, sipu, elki), the same four comparisons
inside each; given-K comparisons (winner, s1, TabClustPFN, k-means, spectral, Genie, all given the true K); HDBSCAN
with oracle settings (upper bound); and **Asher's grid model** (`proto/ckpt_grid.pt`, occupied hypercubes as tokens,
one view, auto K) on the same subsamples.

## 5. Execution and commitments
Everything runs on a rented GPU (Vast), never on the Mac: `cloud/test2.sh` first runs a 3-dataset smoke test on the
DEV set, then `run2.py prepare`, `run2.py ours`, TabClustPFN, `analyze2.py`. Nothing (model, data, protocol, families,
metric, baselines, tests) changes after this commit. Deviations forced by crashes or bugs go to
`final2/DEVIATIONS.md` with the reason. Every number is reported.
