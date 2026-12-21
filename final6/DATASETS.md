# Test 6: FROZEN dataset list (Dec 20 2026, committed before any download and before hybrid v2 exists)

Purpose: test the improved GMM-first hybrid (v2: entropy features, a larger and more varied switch training set) on
data nobody has looked at. **Scope, fixed in advance: real data with 2 to 20 groups** (test 5 showed every method
breaks down at 43-102 groups, which no clusterer here is built for; that question is left out, not hidden).
None of these was used by this project (dev, tests 1-5, the training pool: name scan Dec 20 excluded cardiotocography,
page-blocks, steel-plates, Satellite, vowel, waveform), nor by TabClustPFN's or Cluster-PFN's benchmarks. Rules as
tests 4-5: unobtainable data dropped before any model runs (DEVIATIONS.md); more than 20,000 points -> fixed subset
(default_rng(6)); more than 16 features -> PCA to 16; z-score per feature; missing values -> that feature's median;
data/<name>.npz + FROZEN_SHA256.txt before any run.

## Real data (2-20 groups)
| name | kind | route | label (groups) |
|---|---|---|---|
| svhn | image (CLIP ViT-L/14 openai) | SVHN test_32x32.mat (ufldl.stanford.edu) | digit (10) |
| cifar100_20 | image (CLIP) | cifar-100-python test split, coarse labels | superclass (20) |
| imagewoof | image (CLIP) | imagewoof2.tgz (fast.ai), train + val | dog breed (10) |
| yahoo | text (all-mpnet-base-v2) | HF yahoo_answers_topics, test split -> 20,000 | topic (10) |
| trec | text (mpnet) | HF trec (CogComp/trec), train + test, coarse label | question type (6) |
| wos | text (mpnet) | HF web_of_science WOS46985, level-1 label | domain (7) |
| esc50 | audio (CLAP, laion/clap-htsat-unfused audio features) | github karolpiczak/ESC-50 master.zip | major category (5) |
| stoeckius | scRNA-seq (as test 4) | scRNAseq::StoeckiusHashingData(type="mixed"), cell-line label if the package provides one | cell line (4) |
| raisin | table (7) | UCI 850 | variety (2) |
| avila | table (10) | UCI 459, train + test | copyist (12) |
| mice_protein | table (77 -> PCA16) | UCI 342 | class (8) |
| forest_type | table (27 -> PCA16) | UCI 333, train + test | forest type (4) |
| har | table (561 -> PCA16) | UCI 240, train + test | activity (6) |
| sdss | table (4 colours u-g, g-r, r-i, i-z) | SkyServer DR18 SQL: TOP 20000 PhotoObj x SpecObj with zWarning = 0, ordered by specobjid | star / galaxy / QSO (3) |

## Fresh synthetic shapes (for H2)
40 datasets from proto/convention.py sample() with switch c=1 at seeds 6000-6039 (n = 2,000, D from 2,2,2,3,4,8).

## Families
Each dataset is its own family.
