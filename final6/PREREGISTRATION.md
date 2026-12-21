# Test 6: pre-registration (written, committed and pushed before any model or baseline runs on test-6 data)

**Question.** A replication of test 5 on new data within a scope fixed in advance (real data with 2-20 groups): is
the GMM-first hybrid at least as good as the Gaussian mixture on real data, and better than it on fresh shapes?

## Data (frozen: DATASETS.md, FROZEN_SHA256.txt, DEVIATIONS.md)
12 real datasets (svhn, cifar100_20, imagewoof, yahoo, trec, esc50, raisin, avila, mice_protein, forest_type, har,
sdss) and 40 synthetic shape datasets (seeds 6000-6039). Checked against FROZEN_SHA256.txt before the run.

## Protocol, methods, hypotheses: as test 5 (final5/PREREGISTRATION.md), with
- **HYBRID (primary)** = hybrid v1, switch proto/results/hybrid_switch.joblib (sha256 06e47e415290bacdab23..., the switch of
  test 5), chosen over v2 by dev score (0.656 vs 0.648; DEVIATIONS.md 3).
- HYBRID v2 (secondary) = proto/hybrid2.py, switch proto/results/hybrid2_switch.joblib (sha256 9a291df5caa88a01b97a...), margin 0.
- GMM + BIC, OURS (test 4 method), TabClustPFN, HDBSCAN as in test 5.
- **H1:** HYBRID not worse than GMM + BIC on real data (lower end of the 95% interval of the difference above -0.05).
- **H2:** HYBRID better than GMM + BIC on the fresh shapes (whole interval above 0).
- **H3:** HYBRID better than GMM + BIC on real data.
Claim rule: "as good as the Gaussian mixture on real data with 2-20 groups and better on shapes" only if H1 and H2
both hold; "better on real data" only if H3 holds. Paired bootstrap over datasets, 4,000 resamples, seed 0.

## Run
cloud/test6.sh on one rented GPU: checksums, smoke run on 2 DEV datasets, final6/run6.py run, analyze.
