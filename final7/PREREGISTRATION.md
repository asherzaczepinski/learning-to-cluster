# Test 7: pre-registration (written, committed and pushed before any model or baseline runs on test-7 data)

**Question.** Does Asher's five-experts model (five fixed experts — shape transformer, Gaussian mixture, sphere
mixture, shared neighbours, graph communities — each rescaled by a learned stretch and shift, then mixed per pair by
an attention gate) beat the Gaussian mixture on real data with 2-20 groups, beat it on fresh shapes, and do better
than its own best single expert?

Why now: on the dev check (proto/results/full_check.md, Dec 21; spent real sets of tests 4-6) the checkpoint chosen by
the gate rule written before that run, ckpt_full_q1.pt, scored real 0.448 vs GMM + BIC 0.404, shapes 0.800 vs 0.425.
The graph expert alone scored 0.419 on real data, so the model's gain over its own best part is the open question.
The checkpoint was picked on those same sets, which is why that result is not a claim.

## Data (frozen: DATASETS.md, FROZEN_SHA256.txt, DEVIATIONS.md)
The real datasets of DATASETS.md that survive download and the leak check, and 40 synthetic shape datasets (seeds
7000-7039). Checked against FROZEN_SHA256.txt before the run.

## Protocol (as tests 4-6)
Per dataset, 3 samples of 800 points (numpy default_rng([seed, n]).permutation, seeds 0, 1, 2; all points if fewer);
every method clusters the same sample; labels spread to all points by nearest neighbour; ARI against the true labels on
all points; the dataset's score is the mean over its 3 samples.

## Methods (all fixed now)
- **FULL (primary)** = proto/ckpt_full_q1.pt (sha256 in final7/CHECKPOINTS_SHA256.txt), the whole model (gate over
  the five experts, noise head on), decoded as in proto/overlap_check.py. No blur, no picker, no switch.
- **GRAPH** = the graph-communities expert of the same checkpoint alone (the best single expert on the dev check).
- **GMM + BIC** = proto/hybrid.py gmm_fit, as tests 5-6.
- Secondary (reported, no claims): OLD MODEL (ckpt_vbig_control_q2.pt alone, as overlap_check.py), the other four
  experts alone, HDBSCAN (min_cluster_size 10), TabClustPFN (auto K, as tests 4-6).

## Hypotheses (paired bootstrap over datasets, 4,000 resamples, seed 0; 95% intervals)
- **H1:** FULL better than GMM + BIC on real data (whole interval above 0).
- **H2:** FULL better than GMM + BIC on the fresh shapes (whole interval above 0).
- **H3:** FULL better than GRAPH on real data (whole interval above 0).
- H4 (secondary): FULL not worse than GMM + BIC on real data (lower end above -0.05).

**Claim rule.** "Beats the Gaussian mixture on real data with 2-20 groups and on shapes" only if H1 and H2 both hold.
"The gate adds more than its best expert" only if H3 holds. If H1 fails but H4 holds: "as good as the Gaussian
mixture on real data and better on shapes". Anything else is reported as not shown. Results go into the paper
whichever way they come out.

## Run
cloud/test7.sh on one rented GPU: checksums (data and checkpoints), smoke run on 2 DEV datasets, final7/run7.py run,
analyze. Nothing is tuned after the run starts.
