# Second frozen test set (gathered 2026-12-18, NOT yet looked at)

Nothing in this folder has been run through any clustering model or baseline, and no score has been
computed on it. The only things computed are n, d, K, noise counts and the overlap / duplicate checks below
(names, raw values, nearest-point distances). Keep it that way until the test plan is frozen. Fresh because
`../testsets/` has now been used once.

| group | folder | datasets | 2-D | 3-64-D | what |
|---|---|---:|---:|---:|---|
| 1. Barton clustering-benchmark, artificial | `barton/` | 72 | 65 | 7 | shape / density / Gaussian benchmarks from the clustering literature |
| 2. SIPU (Fränti) sets not in Gagolewski | `sipu/` | 5 | 3 | 2 | DIM-sets high (32-D, 64-D) + asymmetric / overlap / skewed |
| 3. ELKI | `elki/` | 11 | 2 | 9 | SNN high-dimensional Gaussian sets (10-D, 40-D) + mouse, pov |
| 4. other synthetic | `synthetic/` | 1 | 1 | 0 | mclust `cross` |
| 5. real data with meaningful groups | `real/` | 10 | 0 | 10 | UCI (3), Rdatasets (4), CRAN package data (3) |

**Total: 99 datasets** (71 2-D, 28 with 3-64 features; max d = 64; n from 30 to 13 611; 3 sets contain noise
points). 146 candidates were fetched, 47 dropped (31 copies of used data, 2 probable partial copies, 14
internal near-duplicates). Nothing has n > 13 611, so nothing needs subsampling except as the protocol decides.

Format (one file per dataset): `<group>/<source>__<name>.npz` with `X` float32 (raw values: no scaling, no PCA),
`y` int64 (0..K-1, **-1 = noise / outlier**), `name`, `source` (URL), `group`, `feature_names`; some real sets
also carry `y_alt` + `alt_label` (a second reference labelling, listed below). `manifest.json` has name, file,
source URL, n, d, K, noise count (+ K_alt) for the 99 kept sets.

Re-create:

```
cd testsets2
nice -n 15 ../.venv/bin/python fetch.py --keep-all                  # download to raw/ (git-ignored), write all 146 candidates
OMP_NUM_THREADS=2 nice -n 15 ../.venv/bin/python overlap_check.py   # -> overlap.json (+ overlap_log.txt)
nice -n 15 ../.venv/bin/python fetch.py                             # delete the 47 dropped, write manifest.json
```

Needs numpy, pandas, scipy, pyreadr, rdata (`uv pip install --python ../.venv/bin/python pyreadr rdata`).
`arff.py` is the small ARFF reader used for Barton and Dry Bean. Barton files are pinned to commit
`fc7aba73c873b0e017dd3a6d7113b1cb2ede118a`; the other sources are fetched from their current URLs (raw/ keeps the
exact bytes used).

## What was excluded, and how

Already used in this project, so excluded by name **and** by content:
1. dev set `../realdata/data` (71 Gagolewski clustering-data-v1 sets: fcps, graves, uci, wut, most of sipu, other);
2. first test set `../testsets` (rest of Gagolewski incl. cdc, g2mg, h2mg, mnist; TabClustPFN's 44; Cluster-PFN's 5);
3. training pool `../realpool/cache` (618 OpenML sets), `../realpool/cache_banned` (26) and every name in
   `../realpool/openml_keep.json`.

Not even considered: anything in Gagolewski's collection (all of it is in 1 or 2), SIPU's G2 sets (same generator
as g2mg), SIPU A/S/Birch/Unbalance/Worms/shape sets and its UCI copies (in 1 or 2), OpenML / UCI classification
tables whose classes are not clusters.

`overlap_check.py` compares every candidate with all 931 reference sets that have data (dev, test, pool, banned)
and with every other candidate. Tests (constant columns removed first):
* **name**: normalised name / alias substring match against all of the above (hint only, reviewed by hand);
* **rows**: identical rows (values sorted within a row, rounded to 2 dp), > 20% of the first 300 rows of one
  side found in the other, in either direction;
* **zrows**: the same after z-scoring every column (rescaled / shifted copies), > 50%;
* **cols**: `realpool/leak_check.py`'s precise-column test (values with > 2 decimals compared at 4 dp; a column
  with >= 20 such values counts if >= 90% of its values sit inside one column of the other set; >= half of the
  columns matched), made symmetric;
* **near** (d <= 3): > 30% of one side's points have a point of the other within 0.005 (max-norm), i.e. equal
  after rounding to 2 dp. Needed because Gagolewski's cdc sets are stored at 2 dp;
* **sizes**: same n and same multiset of cluster sizes (hint only).

Every rows / zrows / cols / near test has a **chance control**: the same test after shifting the values by about
one rounding cell (0.013 for rows, 0.0007 or 0.007 for columns, ~0.015 for near). A hit only counts if the real
match rate is well above the shifted one (rows: 3x, near: 2x, cols: shifted < 50%). Without it, dense small-range
2-D sets (Handl-style donut / smile / curves sets, ELKI mouse) "matched" wut__isolation, graves__fuzzyx and cdc
DS13 at 20-65%, and dense continuous columns (Dry Bean, Anuran MFCCs, SNN) "contained" the 3-decimal columns of
pool sets like user-knowledge, FOREX, volkert. All of those were chance and are kept.

### Dropped (47)

Copies of used data (content match, 31):

| candidate | copy of |
|---|---|
| barton 3-spiral, D31, R15, aggregation, compound, flame, jain, pathbased, s-set1, s-set2 | dev sipu spiral, d31, r15, aggregation, compound, flame, jain, pathbased, s1, s2 (s-set1 also = test cdc DS4) |
| barton atom, chainlink, hepta, tetra, engytime, lsun, target, twodiamonds, wingnut | dev fcps / hd_fcps sets of the same name (100% identical rows) |
| barton cluto-t4-8k, cluto-t5-8k, cluto-t7-10k, cluto-t8-8k | dev other chameleon_t4_8k, t5_8k, t7_10k, t8_8k |
| barton complex8, complex9 | subsets of dev chameleon_t8_8k, chameleon_t7_10k (100% of their rows) |
| barton diamond9 | test cdc DS8 (same 3000 points, cdc rounded to 2 dp) |
| barton dpc | test cdc DS13 / DS17 (100% of DS13 points within 0.005; chance 36%) |
| barton cure-t2-4k, cure-t1-2000n-2D | test cdc DS11 (near: 60% / 56% vs chance 17% / 19%) |
| sipu unbalance2 | dev sipu unbalance (same points, different ground truth) |
| cran FCPS Lsun3D | dev fcps lsun (2 of its 3 columns are lsun's 2 columns) |

Probable partial copies, dropped by hand (2): barton **ds2c2sc13** (56% of cdc DS16's points have a ds2c2sc13
point within 0.005 vs 33% after shifting, same bounding box: likely DS16's source) and barton **dpb** (contains
41% of the exact points of dpc, which is cdc DS13).

Internal near-duplicates, one kept per family (drop if >= 50% of its points are exactly in a kept set; 14):
2d-4c (97% in 2d-10c), DS-577 (all in DS-850), curves2 (50% with curves1), donut2 (50% with donut1), long2 / long3
(90% / 70% with long1), sizes1-4 (66-92% with sizes5 or square1), spiral (all in spiralsquare);
ELKI SNN 10-D files of 10-relevant / all-dependent / 10-dependent (identical to all-relevant 10-D: the four
families only differ after column 10). Smaller sharing is left in: donut1/curves1 25%, smile2/smile3 25%,
dartboard1/2 25%, longsquare/spiralsquare 39%, curves1/donut3 1%. **The ELKI 10-D and 40-D files of one family
share their first 10 columns** (10-D = first 10 columns of 40-D), and the four 40-D families share columns 1-10.

Never converted: Barton birch-rg1/2/3, mopsi-finland, mopsi-joensuu, s-set3, s-set4 (no labels), golfball (one
class); the whole Barton real-world folder (every file is either a used set - dermatology, ecoli, glass, haberman,
heart-statlog, iono, iris, segment, sonar, thy, vehicle, wdbc, wine, wisc, yeast, zoo, letter, vowel - or has no
class / non-cluster classes: arrhythmia d = 262, balance-scale, cpu, german, tae, water-treatment); SIPU DIM-sets
low (no ground truth published), nested N1/N2 (centroids only), leaves; mclust wreath, chevron, Baudry examples
(no labels or a single cluster + noise); flow-cytometry benchmarks (FlowRepository unreachable, R-only formats).

### Kept despite a name hint (checked, different data)

barton circle (dev wut circles), dense-disk-3000/5000 (graves dense), rings (graves ring), smile1-3 (wut smile),
square1-5, longsquare, spiralsquare (other square / sipu spiral), cran mclust_cross (wut cross), cran swiss_banknote
(Flury's Swiss banknotes, not the UCI banknote-authentication data in pool and TabClustPFN), rdatasets
diabetes_reaven_miller (Reaven & Miller, not Pima). **barton banana**: same name as pool OpenML 1460 *banana*;
the points differ (<= 0.6% near-matches after raw, min-max or z-score scaling), but it is the same "two
overlapping bananas" design, so the model has seen this kind of problem. Flag for the pre-registration.

## 1. Barton clustering-benchmark (`barton/`, 72)

Source: https://github.com/deric/clustering-benchmark, `src/main/resources/datasets/artificial/<name>.arff`
(collection of labelled clustering problems "that can be found in the literature"; no licence stated in the repo;
cite the original papers). Label = the ARFF class attribute, mapped to 0..K-1; class `noise` -> -1 (Barton's
class `0` is an ordinary cluster). K counts the classes present (2d-10c declares 10, has 9; zelnik3 declares 5,
has 3). The repo gives no per-file provenance; recognisable origins: Zelnik-Manor & Perona's self-tuning spectral
clustering sets (zelnik1-6), CURE (cure-t0), the R mlbench generators (2dnormals, cassini, cuboids, hypercube,
simplex, shapes, threenorm, xor), and (apparently) Handl & Knowles-style generated sets (2d-*c, sizes, square,
triangle, long, smile, donut, curves, dartboard, twenty, fourty).

| dataset | n | d | K | noise |
|---|---:|---:|---:|---:|
| 2d-10c | 2990 | 2 | 9 | 0 |
| 2d-20c-no0 | 1517 | 2 | 20 | 0 |
| 2d-3c-no123 | 715 | 2 | 3 | 0 |
| 2d-4c-no4 | 863 | 2 | 4 | 0 |
| 2d-4c-no9 | 876 | 2 | 4 | 0 |
| 2dnormals | 1000 | 2 | 2 | 0 |
| 2sp2glob | 2000 | 2 | 4 | 0 |
| 3MC | 400 | 2 | 3 | 0 |
| DS-850 | 850 | 2 | 5 | 0 |
| aml28 | 804 | 2 | 5 | 0 |
| banana | 4811 | 2 | 2 | 0 |
| blobs | 300 | 2 | 3 | 0 |
| cassini | 1000 | 2 | 3 | 0 |
| circle | 1000 | 2 | 2 | 0 |
| cuboids | 1002 | 3 | 4 | 0 |
| cure-t0-2000n-2D | 2000 | 2 | 3 | 0 |
| curves1 | 1000 | 2 | 2 | 0 |
| dartboard1 | 1000 | 2 | 4 | 0 |
| dartboard2 | 1000 | 2 | 4 | 0 |
| dense-disk-3000 | 3000 | 2 | 2 | 0 |
| dense-disk-5000 | 5000 | 2 | 2 | 0 |
| disk-1000n | 1000 | 2 | 2 | 0 |
| disk-3000n | 3000 | 2 | 2 | 0 |
| disk-4000n | 4000 | 2 | 2 | 0 |
| disk-4500n | 4500 | 2 | 2 | 0 |
| disk-4600n | 4600 | 2 | 2 | 0 |
| disk-5000n | 5000 | 2 | 2 | 0 |
| disk-6000n | 6000 | 2 | 2 | 0 |
| donut1 | 1000 | 2 | 2 | 0 |
| donut3 | 999 | 2 | 3 | 0 |
| donutcurves | 1000 | 2 | 4 | 0 |
| ds3c3sc6 | 905 | 2 | 6 | 0 |
| ds4c2sc8 | 485 | 2 | 8 | 0 |
| elliptical_10_2 | 500 | 2 | 10 | 0 |
| elly-2d10c13s | 2796 | 2 | 10 | 0 |
| fourty | 1000 | 2 | 40 | 0 |
| gaussians1 | 100 | 2 | 2 | 0 |
| hypercube | 800 | 3 | 8 | 0 |
| impossible | 3673 | 2 | 7 | 78 |
| insect | 30 | 3 | 3 | 0 |
| long1 | 1000 | 2 | 2 | 0 |
| longsquare | 900 | 2 | 6 | 0 |
| pmf | 649 | 3 | 5 | 0 |
| rings | 1000 | 2 | 3 | 0 |
| shapes | 1000 | 2 | 4 | 0 |
| simplex | 500 | 3 | 4 | 0 |
| sizes5 | 1000 | 2 | 4 | 0 |
| smile1 | 1000 | 2 | 4 | 0 |
| smile2 | 1000 | 2 | 4 | 0 |
| smile3 | 1000 | 2 | 4 | 0 |
| spherical_4_3 | 400 | 3 | 4 | 0 |
| spherical_5_2 | 250 | 2 | 5 | 0 |
| spherical_6_2 | 300 | 2 | 6 | 0 |
| spiralsquare | 1500 | 2 | 6 | 0 |
| square1 | 1000 | 2 | 4 | 0 |
| square2 | 1000 | 2 | 4 | 0 |
| square3 | 1000 | 2 | 4 | 0 |
| square4 | 1000 | 2 | 4 | 0 |
| square5 | 1000 | 2 | 4 | 0 |
| st900 | 900 | 2 | 9 | 0 |
| threenorm | 1000 | 2 | 2 | 0 |
| triangle1 | 1000 | 2 | 4 | 0 |
| triangle2 | 1000 | 2 | 4 | 0 |
| twenty | 1000 | 2 | 20 | 0 |
| xclara | 3000 | 2 | 3 | 0 |
| xor | 1000 | 3 | 4 | 0 |
| zelnik1 | 299 | 2 | 3 | 0 |
| zelnik2 | 303 | 2 | 3 | 0 |
| zelnik3 | 266 | 2 | 3 | 0 |
| zelnik4 | 622 | 2 | 4 | 138 |
| zelnik5 | 512 | 2 | 4 | 0 |
| zelnik6 | 238 | 2 | 3 | 0 |

## 2. SIPU (`sipu/`, 5)

Source: https://cs.uef.fi/sipu/datasets/ (`<name>.txt` data, `<name>.pa` ground-truth partition). No licence
stated; the page asks to cite the original articles.

| dataset | n | d | K | reference |
|---|---:|---:|---:|---|
| dim032 | 1024 | 32 | 16 | Fränti, Virmajoki & Hautamäki, TPAMI 28(11) 2006 (DIM-sets high; well separated Gaussians) |
| dim064 | 1024 | 64 | 16 | same |
| asymmetric | 1000 | 2 | 5 | Rezaei & Fränti, IEEE Access 8, 2020 ("Can the number of clusters be determined by external indices?") |
| overlap | 1000 | 2 | 6 | same |
| skewed | 1000 | 2 | 6 | same |

## 3. ELKI (`elki/`, 11)

* SNN sets: Houle, Kriegel, Kröger, Schubert & Zimek, "Can shared-neighbor distances defeat the curse of
  dimensionality?", SSDBM 2010. http://elki.dbs.ifi.lmu.de/datasets/snn/<family>/<d>.csv.gz (page:
  https://elki-project.github.io/datasets/snn). Gaussian clusters; label = last column `C<k>`. Only 10-D and 40-D
  kept (20-D = first 20 columns of 40-D; 80-640-D are > 64). n = 10 000, K = 100, except cyc-relevant n = 1000,
  K = 10. Families: all-relevant, 10-relevant (only the first 10 dims carry clusters), half-relevant, cyc-relevant,
  all-dependent, 10-dependent.
* mouse (500 x 2, K = 3 + 10 noise) and pov ("vary density", 150 x 2, K = 3): teaching sets from the ELKI repo,
  `data/synthetic/Vorlesung/mouse.csv`, `data/synthetic/ABC-publication/pov.csv`. ELKI is AGPL-3.0.

| dataset | n | d | K | noise |
|---|---:|---:|---:|---:|
| snn_all-relevant_10d | 10000 | 10 | 100 | 0 |
| snn_all-relevant_40d | 10000 | 40 | 100 | 0 |
| snn_10-relevant_40d | 10000 | 40 | 100 | 0 |
| snn_half-relevant_10d | 10000 | 10 | 100 | 0 |
| snn_half-relevant_40d | 10000 | 40 | 100 | 0 |
| snn_cyc-relevant_10d | 1000 | 10 | 10 | 0 |
| snn_cyc-relevant_40d | 1000 | 40 | 10 | 0 |
| snn_all-dependent_40d | 10000 | 40 | 100 | 0 |
| snn_10-dependent_40d | 10000 | 40 | 100 | 0 |
| mouse | 500 | 2 | 3 | 10 |
| pov | 150 | 2 | 3 | 0 |

## 4. Other synthetic (`synthetic/`, 1)

| dataset | n | d | K | source |
|---|---:|---:|---:|---|
| mclust_cross | 500 | 2 | 2 | R package mclust (GPL >= 2), `data/cross.R` via https://github.com/cran/mclust; two crossing elongated Gaussian groups |

## 5. Real data (`real/`, 10)

| dataset | n | d | K | y_alt | what / source | licence |
|---|---:|---:|---:|---|---|---|
| uci__wifi_localization | 2000 | 7 | 4 | - | WiFi signal strengths, label = room; UCI 422 | CC BY 4.0 |
| uci__anuran_calls | 7195 | 22 | 10 | Family (4) | MFCCs of frog calls, y = species; UCI 406 | CC BY 4.0 |
| uci__dry_bean | 13611 | 16 | 7 | - | bean shape features, label = variety; UCI 602 (Koklu & Ozkan 2020) | CC BY 4.0 |
| rdatasets__crabs | 200 | 5 | 4 | species (2) | Leptograpsus crabs, y = species x sex; MASS | GPL-2/3 |
| rdatasets__diabetes_reaven_miller | 145 | 5 | 3 | - | normal / chemical / overt diabetes; heplots `Diabetes` | GPL >= 2 |
| rdatasets__olive | 572 | 8 | 3 | area (9) | fatty acids of Italian olive oils, y = region; dslabs | Artistic-2.0 |
| rdatasets__hawks | 891 | 5 | 3 | - | Wing, Weight, Culmen, Hallux, Tail of 3 hawk species; Stat2Data (17 rows with a missing value dropped) | GPL-3 |
| cran__swiss_banknote | 200 | 6 | 2 | - | genuine / counterfeit Swiss notes (Flury & Riedwyl); mclust `banknote.txt` | GPL >= 2 |
| cran__flea | 74 | 6 | 3 | - | flea beetle species (Lubischew 1962); tourr `flea.rda` | MIT |
| cran__coffee | 43 | 12 | 2 | - | Arabica / Robusta chemistry; pgmm `coffee.rda` | GPL >= 2 |

URLs: UCI `https://archive.ics.uci.edu/static/public/<id>/<name>.zip`; Rdatasets
`https://vincentarelbundock.github.io/Rdatasets/csv/<package>/<item>.csv`; CRAN data from the GitHub mirror
`https://raw.githubusercontent.com/cran/<package>/master/data/<file>`. Exact URLs are in `manifest.json`.

## Doubts about label quality (decide before running anything)

* Heavily overlapping by design, so the label is not recoverable even in principle: barton threenorm,
  2dnormals, banana, gaussians1, dense-disk-*, disk-*n; sipu overlap; mclust_cross (the two groups cross in the
  middle). These test "does the method admit overlap" rather than cluster recovery.
* Real labels that are only partly clusters: crabs (species x sex barely separate without a log / ratio
  transform), diabetes (groups grade into each other), dry_bean (SIRA / DERMASON overlap), anuran (species are
  very unbalanced; one family dominates), hawks (the Hallux column has large outliers), olive (regions separate
  well, the 9 areas less so).
* Tiny n: barton insect (30), cran coffee (43), cran flea (74), barton gaussians1 (100), diabetes (145), pov (150).
* Families with shared structure (same generator, partly shared points): Handl-style sets (square1-5, sizes5,
  triangle1/2, smile1-3, donut1/3, curves1, dartboard1/2, long1), disk-*n (7 sizes of one design), and the
  ELKI SNN sets (shared first 10 columns). Consider weighting by family, or pre-register a subset.
* SNN sets: K = 100 is far above anything in the training prior; 10-relevant / half-relevant have many pure-noise
  dimensions.
* Noise convention: only barton impossible / zelnik4 and elki mouse have points labelled -1; Lsun3D-style
  "outlier clusters" were not kept.
