# Test 4: pre-registration (written and committed before any model or baseline runs on test-4 data)

**Question.** On real data from four fields it has never seen (cytometry, single-cell RNA, image embeddings, text
embeddings), does our best method beat the strongest baselines, the Gaussian mixture with BIC and TabClustPFN?

## Data (frozen: DATASETS.md, FROZEN_SHA256.txt, DEVIATIONS.md)
19 datasets in 4 kinds (the digit family is excluded, DEVIATIONS.md 3). Every file is checked against
FROZEN_SHA256.txt before the run; any mismatch stops the test. The "_allcells" cytometry files are secondary only.

## Protocol (identical for every method)
For each dataset, 3 random samples of 800 points (numpy default_rng([seed, n]) for seed 0, 1, 2; all points if the
dataset is smaller). Every method clusters the same 800-point sample; every other point of the dataset takes the group
of its nearest sampled point (Euclidean, in the dataset's 16-or-fewer features). Score: adjusted Rand index on ALL
points of the dataset, averaged over the 3 samples.

## Methods (all frozen now)
| Label | What it is |
|---|---|
| **OURS** | Asher's blur + method picker on the extra-trained big model: main model proto/ckpt_vbig_control_q2.pt (sha256 0f058a526b1a7bbde576...), picker proto/results/blur_picker_big4h800.joblib (sha256 1736fc9437d1d5a17c7d...), proto/blur_picker.py as committed with CKPT=ckpt_vbig_control_q2.pt NPTS=800: 5 blur levels x 6 methods, the pair with the highest predicted score. Chosen on DEV data (dev 0.647 vs 0.611 for the main model alone). |
| GMM + BIC | Gaussian mixture, 1-10 components, n_init 2, reg_covar 1e-4, lowest BIC (final/run.py classical(), as in tests 1-2). |
| TabClustPFN | Choosing K itself; github.com/Tianqi-Zhao/TabClustPFN commit 5f81dae, checkpoint step-10000.ckpt (sha256 feb7ab7ad21cd470...), the same inference code as test 2 (baselines/run_baselines.py). If it cannot run on 800 points it runs on the first 400 of the same sample (recorded as a deviation). |
| HDBSCAN | min_cluster_size 10, as in every earlier table. |
| Ensemble (test 2) | big + ens-all with test-time averaging (final2/run2.py WINNER, 8 views). |
| Main model alone | ckpt_vbig_control_q2.pt, no blur, its own groups (secondary). |
| s1 + TTA | The first test's model (secondary). |

## Hypotheses (paired bootstrap over families, 4,000 resamples, seed 0; family-weighted means)
Families: each dataset is its own family except {cellbench3, cellbench5} and {stl10, imagenette} (DATASETS.md).
- **H1** OURS better than GMM + BIC.
- **H2** OURS better than TabClustPFN.
- **H3** OURS better than HDBSCAN.
- **H4** OURS better than the test-2 ensemble.
Verdict: **better** if the whole 95% interval is above 0, **worse** if the whole interval is below 0, otherwise not
significant. Claim rule: "beats the strongest baselines on real data" only if H1 AND H2 are both better.
Secondary (reported, not claimed): each kind separately; main model alone; s1 + TTA; cytometry with all cells kept;
which blur + method pairs OURS chose.

## Run
cloud/test4.sh on one rented GPU: data checksums, a smoke run on 2 DEV datasets (never test data), then
final4/run4.py run and final4/run4.py analyze. Any change after this commit goes in DEVIATIONS.md before results exist.
