# Test 5: FROZEN dataset list (Dec 20 2026, committed before any download, before the hybrid method exists)

Purpose: test the GMM-first hybrid (ours or GMM, chosen per dataset) on data nobody has looked at. Real data only
(plus fresh synthetic shapes, generated with new seeds), none used by this project before (dev, tests 1-4, training
pool: realpool name scan Dec 20 excluded gas-drift, HTRU2, "pollen"), nor by TabClustPFN's or Cluster-PFN's
benchmarks. Same rules as test 4: unobtainable data is dropped before any model runs (DEVIATIONS.md); more than
20,000 points -> one fixed random subset of 20,000 (default_rng(5)); more than 16 features -> PCA to 16; z-score per
feature; data/<name>.npz + FROZEN_SHA256.txt before any run.

## Real data
| name | kind | route | label |
|---|---|---|---|
| coil100 | image (CLIP ViT-L/14 openai) | coil-100.zip (Columbia CAVE) | object (100) |
| gtsrb | image (CLIP) | GTSRB final training images (sid.erda.dk) | traffic-sign class (43) |
| caltech101 | image (CLIP) | Caltech-101 (CaltechDATA / torchvision route), background class removed | category (101) |
| food101 | image (CLIP) | Food-101 (data.vision.ee.ethz.ch) -> 20,000 subset | dish (101) |
| flowers102 | image (CLIP) | Oxford Flowers-102 (robots.ox.ac.uk) | species (102) |
| newsgroups20 | text (all-mpnet-base-v2) | sklearn fetch_20newsgroups(subset="all", remove headers/footers/quotes) | newsgroup (20) |
| reddit | text (mpnet) | MTEB reddit-clustering, test split, the FIRST subset | subreddit |
| stackexchange | text (mpnet) | MTEB stackexchange-clustering, test split, the FIRST subset | site |
| kumar2014 | scRNA-seq (as test 4) | DuoClustering2018::sce_full_Kumar() | genotype x medium (3) |
| isolet | table (617 -> PCA16) | UCI 54, train + test | spoken letter (26) |
| rice | table (7) | UCI 545 | variety (2) |

## Fresh synthetic shapes (secondary group, for "better than GMM on shapes")
40 datasets from proto/convention.py sample() with switch c=1 at seeds 5000-5039 (n = 2,000, D drawn from
2,2,2,3,4,8), never generated before; same protocol.

## Families
Each real dataset is its own family; the synthetic group is analysed separately (40 families).
