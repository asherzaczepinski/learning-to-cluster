# Test 5: pre-registration (written, committed and pushed before any model or baseline runs on test-5 data)

**Question.** Is the GMM-first hybrid (GMM + BIC or our test-4 method, chosen per dataset by a learned switch) at
least as good as the Gaussian mixture on new real data, and better than it on fresh shapes?

## Data (frozen: DATASETS.md, FROZEN_SHA256.txt, DEVIATIONS.md)
Real: coil100, gtsrb, caltech101, food101, flowers102, newsgroups20, reddit, stackexchange, kumar2014, isolet, rice
(whichever were built; any dropped set is recorded in DEVIATIONS.md before the run). Synthetic: synth5000-synth5039.
Every file is checked against FROZEN_SHA256.txt before the run.

## Protocol (identical for every method; as test 4)
3 random samples of 800 points per dataset (default_rng([seed, n]), seeds 0-2); every other point takes its nearest
sampled point's group; ARI on all points, mean of the 3 samples.

## Methods (frozen now)
| Label | What it is |
|---|---|
| **HYBRID** | proto/hybrid.py as committed: GMM + BIC and OURS on the same sample; switch proto/results/hybrid_switch.joblib (sha256 06e47e415290bacdab23...) predicts ARI(OURS) - ARI(GMM) from label-free features; OURS is kept if the prediction is > 0, else GMM. Switch trained on the training pool + fresh synthetic problems (seeds 9000+), never dev or test data. Dev: 0.656 vs OURS 0.645 (+0.011 [+0.001, +0.025]) and GMM 0.499. |
| GMM + BIC | 1-10 components, n_init 2, reg_covar 1e-4, lowest BIC (as tests 1, 2, 4). |
| OURS | Test 4's method: main model ckpt_vbig_control_q2.pt (sha256 0f058a526b1a7bbde576...) + blur/method picker blur_picker_big4h800.joblib (sha256 1736fc9437d1d5a17c7d...). |
| TabClustPFN | As in test 4 (own process, commit 5f81dae, step-10000.ckpt). |
| HDBSCAN | min_cluster_size 10. |

## Hypotheses (paired bootstrap over datasets, 4,000 resamples, seed 0; each dataset its own family)
- **H1 (real data):** HYBRID not worse than GMM + BIC: the lower end of the 95% interval of HYBRID - GMM is above -0.05.
- **H2 (fresh shapes):** HYBRID better than GMM + BIC: the whole 95% interval above 0.
- **H3 (real data):** HYBRID better than GMM + BIC: the whole 95% interval above 0.
Claim rule: "as good as the Gaussian mixture on real data and better on shapes" only if H1 and H2 both hold;
"better than the Gaussian mixture on real data" only if H3 holds. Secondary (reported, not claimed): every method on
both groups, how often the switch chose OURS, per-dataset scores.

## Run
cloud/test5.sh on one rented GPU: data checksums, smoke run on 2 DEV datasets, final5/run5.py run, analyze.
Changes after this commit go in DEVIATIONS.md before results exist.
