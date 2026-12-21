# Test 7: FROZEN dataset list (Dec 21 2026, committed before any download and before any model runs on these data)

Purpose: test Asher's five-experts model (proto/experts_full.py, checkpoint ckpt_full_q1.pt) on data nobody has looked
at. Its dev check (proto/results/full_check.md, Dec 21) used the spent real sets of tests 4-6, so a fresh test is needed.
**Scope, fixed in advance (as test 6): real data with 2 to 20 groups.**

None of these was used by this project (dev, tests 1-6, the training pool's 645 OpenML tables: name scan Dec 21 found
none of them; maternal_health_risk was a candidate but is in the pool, so it is left out), nor by TabClustPFN's or
Cluster-PFN's benchmarks, nor by the Gagolewski / Barton / ELKI / SIPU sets (MNIST and Fashion-MNIST are in Gagolewski's
v1, so they are left out). No single-cell data: the non-circular candidates (cell lines, sorted cells) are used up by
tests 4-6 or reuse their cells, and Baron / Muraro / Zeisel have circular labels (final4/CANDIDATES.md).

Rules as tests 4-6: unobtainable data dropped before any model runs (DEVIATIONS.md); more than 20,000 points -> fixed
subset (default_rng(6)); more than 16 features -> PCA to 16; z-score per feature; non-numeric table columns dropped;
missing values -> that feature's median; data/<name>.npz + FROZEN_SHA256.txt before any run. **Leak check (new):**
every table, in its raw form, goes through realpool/leak_check.py's two tests against the training pool; a table
the check flags is dropped before any model runs.

## Real data (2-20 groups)
| name | kind | route | label (groups) |
|---|---|---|---|
| kmnist | image (CLIP ViT-L/14 openai) | codh.rois.ac.jp kmnist-test-imgs.npz + kmnist-test-labels.npz | character (10) |
| tf_flowers | image (CLIP) | storage.googleapis.com download.tensorflow.org/example_images/flower_photos.tgz | flower (5) |
| rock_paper_scissors | image (CLIP) | download.tensorflow.org/data/rps.zip + rps-test-set.zip | hand shape (3) |
| horses_humans | image (CLIP) | download.tensorflow.org/data/horse-or-human.zip + validation-horse-or-human.zip | horse / human (2) |
| beans | image (CLIP) | HF AI-Lab-Makerere/beans, all splits | leaf disease (3) |
| emotion | text (all-mpnet-base-v2) | HF dair-ai/emotion (split config), all splits | emotion (6) |
| imdb | text (mpnet) | HF stanfordnlp/imdb, train + test -> 20,000 | sentiment (2) |
| pubmed_rct | text (mpnet) | HF armanc/pubmed-rct20k, test split -> 20,000 | sentence role (5) |
| arxiv11 | text (mpnet) | HF ccdv/arxiv-classification, test split | subject (11) |
| tweet_topic | text (mpnet) | HF cardiffnlp/tweet_topic_single, all splits | topic (6) |
| land_mines | table (3) | UCI 763 via ucimlrepo | mine type (5) |
| room_occupancy | table (16 numeric) | UCI 864 via ucimlrepo | number of people (4) |
| turkish_music | table (50) | UCI 862 static zip (ucimlrepo refuses this id) | emotion (4) |
| forest_fires_dz | table (numeric weather + index columns) | UCI 547 (Algerian forest fires) via ucimlrepo | fire / not fire (2) |
| rt_iot | table (numeric columns -> PCA16) | UCI 942 (RT-IoT2022) via ucimlrepo -> 20,000 | traffic / attack type (12) |

For HF datasets whose loading script is no longer supported, the same repository's automatic Parquet conversion
(refs/convert/parquet) is used (as in test 6).

## Fresh synthetic shapes (for H2)
40 datasets from proto/convention.py sample() with switch c=1 at seeds 7000-7039 (n = 2,000, D from 2,2,2,3,4,8).

## Families
Each dataset is its own family.
