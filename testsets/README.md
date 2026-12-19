# Frozen test sets (gathered 2026-12-18, NOT yet looked at)

Nothing in this folder has been run through any clustering model or baseline, and no score has been
computed on it. The only things computed are n, d, K and the overlap check below (name / OpenML id /
raw-value matching). Keep it that way until the test plan is frozen.

| group | folder | datasets | format |
|---|---|---:|---|
| 1. Gagolewski clustering-data-v1, everything not in the 71 dev sets | `gagolewski/` | 166 | `<battery>__<name>.data.gz` + `.labels0.gz` (+ `.labels1..` where they exist) + `.txt` description, same style as `realdata/data` |
| 2. TabClustPFN real-world benchmark | `tabclustpfn/` | 44 | `<name>.npz`: `X` float32, `y` int64, `name`, `cat_mask`, `feature_names`, `source`, `openml_id`, `group` |
| 3. Cluster-PFN real-world sets | `clusterpfn/` | 5 (4 labelled + Old Faithful unlabelled) | `<name>.npz`: `X` float32, `y` int64 (-1 = no label), `name`, `feature_names`, `source` |

Total: 215 datasets (214 with labels). Re-create with `gagolewski/download.sh`, `tabclustpfn/fetch.py`,
`clusterpfn/fetch.py`; overlap check: `overlap_check.py` (writes `overlap.json`, log in `overlap_log.txt`).
`X` is stored raw (no scaling, no PCA): apply each protocol's preprocessing at test time.

## 1. Gagolewski suite (`gagolewski/`)

Source: https://github.com/gagolews/clustering-data-v1 (master), raw files from
`https://raw.githubusercontent.com/gagolews/clustering-data-v1/master/<battery>/<name>.<ext>`.
Batteries in the repo: cdc, fcps, g2mg, graves, h2mg, mnist, other, sipu, uci, wut (cdc is newer than the
list in the brief). The dev set (`realdata/download.sh`) took 71 datasets (72 file pairs: fcps/hepta is there
twice, as `fcps__hepta` and `hd_fcps__hepta`): all of fcps (9), graves (10), uci (8), wut (22), sipu minus 4,
other minus 2. **Unused, downloaded here: 166** = cdc 12, g2mg 72, h2mg 72, mnist 4, sipu 4, other 2.
Nothing was skipped; the largest is mnist/fashion70k (38.5 MB); whole folder 97 MB.
`filelist.txt` lists every file fetched; `manifest.json` has n, d, K, noise count, extra label files;
`_catalogue__*.csv` are Gagolewski's own catalogue tables; `<battery>__README.txt` are the battery notes.

Label convention (same as dev): `labels0` uses 1..K, 0 = noise/outlier point (cdc DS10-DS13 have noise).
K below counts labels > 0.


| battery | dataset | n | d | K (labels0) | noise pts | extra label files |
|---|---|---:|---:|---:|---:|---|
| cdc | DS1 | 999 | 2 | 10 | 0 | - |
| cdc | DS10 | 619 | 2 | 2 | 88 | - |
| cdc | DS11 | 2930 | 2 | 5 | 61 | - |
| cdc | DS12 | 1030 | 2 | 7 | 116 | - |
| cdc | DS13 | 998 | 2 | 5 | 148 | - |
| cdc | DS15 | 3603 | 2 | 3 | 0 | - |
| cdc | DS16 | 356 | 2 | 7 | 0 | - |
| cdc | DS17 | 611 | 2 | 5 | 0 | - |
| cdc | DS4 | 442 | 2 | 8 | 0 | - |
| cdc | DS6 | 1000 | 2 | 7 | 0 | - |
| cdc | DS7 | 1487 | 2 | 3 | 0 | - |
| cdc | DS8 | 3000 | 2 | 9 | 0 | - |
| mnist | digits10k | 10000 | 784 | 10 | 0 | - |
| mnist | digits70k | 70000 | 784 | 10 | 0 | - |
| mnist | fashion10k | 10000 | 784 | 10 | 0 | - |
| mnist | fashion70k | 70000 | 784 | 10 | 0 | - |
| other | iris | 150 | 4 | 3 | 0 | - |
| other | iris5 | 105 | 4 | 3 | 0 | - |
| sipu | birch1 | 100000 | 2 | 100 | 0 | - |
| sipu | birch2 | 100000 | 2 | 100 | 0 | - |
| sipu | worms_2 | 105600 | 2 | 35 | 0 | - |
| sipu | worms_64 | 105000 | 64 | 25 | 0 | - |

* **g2mg** (72): `g2mg_<d>_<s>`, d in {1, 2, 4, 8, 16, 32, 64, 128} x s in {10, 20, ..., 90}; n = 2048, K = 2
  (two equal Gaussian blobs, spread grows with s). All have `labels1`.
* **h2mg** (72): `h2mg_<d>_<s>`, same grid; n = 2048, K = 2 (two Gaussian-like spherical hubs). All have `labels1`.
* Gagolewski's own notes: g2mg/h2mg "should be studied separately from other batteries, because they are
  too plentiful"; d = 1 and very low/high-variance ones "should probably be discarded". cdc excludes DS2/3/5/9
  (copies of compound / chameleon / aggregation). sipu birch1/2, worms_2/64 and mnist 70k are 100k-scale.
* Overlap: `other__iris` is the same data as TabClustPFN's `iris` (group 2). mnist/fashion10k and
  fashion70k: the training pool contains Fashion-MNIST (OpenML 44698-44702, 2000-row / 100-column subsamples),
  so **fashion10k/fashion70k are leaked into training**. digits10k/70k: no MNIST in the pool (only USPS,
  optdigits, pendigits, semeion, which are different digit sets). cdc, g2mg, h2mg, sipu: synthetic 2-D/Gaussian,
  no OpenML copies, not in pool by name.

## 2. TabClustPFN benchmark (`tabclustpfn/`)

Paper: Zhao et al., "TabClustPFN: A Prior-data Fitted Network for Tabular Data Clustering",
arXiv 2601.21656 (v1 and v2 list the same datasets), Sec. 4.2 and App. C.1 Tables 10-11, App. C.3.
Repo `baselines/TabClustPFN` (github.com/Tianqi-Zhao/TabClustPFN) contains **no** evaluation datasets
or eval script; only `cluster.py` (inference) and training code.

**Datasets.** 44 = 22 by OpenML id (from OpenML-CC18, TabArena, AMLB, ZEUS eval group) + 22 "UCI" from
the milaan9/Clustering-Datasets collection (https://github.com/milaan9/Clustering-Datasets, folder `01. UCI`).
The authors uploaded 21 of them to OpenML (ids 48185-48205, names `TabClustPFN-<src>-<name>-v1-<hash>`,
uploaded 2026-11-06, target `reference_label`); a scan of OpenML ids 47900-48347 (the newest) finds no others.
Those uploads are their exact eval copies (already subsampled), so they are used here. The other 23 come from:
the original OpenML dataset (19 ids with N <= 1000, all rows, OpenML default target) and the milaan9 ARFF
files (haberman, ecoli, wdbc, dermatology; target = `class`). All n, d, #categorical, K match the paper's tables.
Notes: `pima` is the collection's max-scaled version (each feature / column max), as uploaded by the authors;
`wdbc` (milaan9) keeps the patient `IDNumber` as feature 0, which is what the paper's d = 31 counts (OpenML
1510 is the same data without the ID, d = 30); `openml-16/18/22`, `banknote`, `biodeg`, `landsat`, `segment`,
`spambase` are fixed 1000-row subsets (as the paper did). Categorical columns are ordinal codes (`cat_mask`),
missing cells are NaN (openml-51, 481, 840, 854, 42585, dermatology).

**Protocol (as stated in the paper).**
* Filters: D <= 64, K <= 10; N <= 1000 for the big suites; UCI/ZEUS groups uniformly subsampled to 1000
  with a fixed seed when N > 1000. The paper also says datasets where the best of all methods gets ARI < 0.1
  are excluded (difficulty strata: max ARI >= 0.4 "low", 0.1-0.4 "high"); the 44 are the final list.
* Preprocessing: every numerical feature z-scored (all methods). Categoricals: fed natively to TabClustPFN
  (TabICL-style encoder), one-hot for sklearn baselines and ZEUS; ZEUS additionally MinMax after z-score.
  Missing values: not stated in the paper; `cluster.py` defaults are `--nan_strategy zero`, `--normalization z-norm`.
* Two settings: **known K** (method gets true K; marked *) and **unknown K** (TabClustPFN infers K with its
  CIN head over K in {2..10}; baselines marked + pick K by max silhouette; DBSCAN/HDBSCAN/OPTICS/MeanShift/AP
  choose K themselves). Reported for both.
* Metrics: ARI and NMI, reported as **median rank (IQR) across datasets** among 31 method variants
  (13 known-K, 18 selected-K); k-MAE = median |K_pred - K_true| for unknown K; raw median ARI/NMI in App. D.1.
  Baselines: sklearn defaults (AP, KMeans, GMM-full, Agg, Spectral, Birch, DBSCAN, HDBSCAN, OPTICS, MeanShift),
  ZEUS+{KMeans, GMM, S-GMM}, T+{KMeans, GMM, Agg, Spec} (TabPFN-v2 pseudo-label iteration). Cluster-PFN excluded
  from the real benchmark (compared only on 2-5-D synthetic GMMs, App. D.4).
* Their 49 synthetic held-out sets (25 GMM-prior, 24 ZEUS-prior) are generated, not published; not included.


| file | src | n | d | cat | NaN cells | K | overlap / leak |
|---|---|---:|---:|---:|---:|---:|---|
| [openml-16](https://www.openml.org/d/48185) | openml | 1000 | 64 | 0 | 0 | 10 | pool: 16 mfeat-karhunen (identical rows) |
| [openml-18](https://www.openml.org/d/48186) | openml | 1000 | 6 | 0 | 0 | 10 | pool: 18 mfeat-morphological (identical rows) |
| [openml-22](https://www.openml.org/d/48187) | openml | 1000 | 47 | 0 | 0 | 10 | pool: 22 mfeat-zernike (identical rows) |
| [banknote](https://www.openml.org/d/48188) | uci | 1000 | 4 | 0 | 0 | 2 | pool: 1462 banknote-authentication (identical rows) |
| [biodeg](https://www.openml.org/d/48189) | uci | 1000 | 41 | 0 | 0 | 2 | pool: 1494 qsar-biodeg + 5 seed subsamples (identical rows) |
| [breast](https://www.openml.org/d/48190) | uci | 277 | 9 | 0 | 0 | 2 | none found |
| [glass](https://www.openml.org/d/48191) | uci | 214 | 9 | 0 | 0 | 6 | dev: hd_uci__glass |
| [heart](https://www.openml.org/d/48192) | uci | 303 | 13 | 0 | 0 | 2 | Cleveland heart; openml-53 heart-statlog is a 270-row derivative of it |
| [iono](https://www.openml.org/d/48193) | uci | 351 | 34 | 0 | 0 | 2 | dev: hd_uci__ionosphere |
| [iris](https://www.openml.org/d/48194) | uci | 150 | 4 | 0 | 0 | 3 | same data as Gagolewski other/iris (test group 1) |
| [landsat](https://www.openml.org/d/48195) | uci | 1000 | 36 | 0 | 0 | 6 | pool: 40900 Satellite + 5 seed subsamples (identical rows) |
| [pima](https://www.openml.org/d/48196) | uci | 768 | 8 | 0 | 0 | 2 | pool: 37 diabetes (same data; TabClustPFN copy is max-scaled so rows differ) |
| [seeds](https://www.openml.org/d/48197) | uci | 210 | 7 | 0 | 0 | 3 | none found |
| [segment](https://www.openml.org/d/48198) | uci | 1000 | 19 | 0 | 0 | 7 | dev: hd_uci__statlog (= Statlog Image Segmentation; identical rows) |
| [spambase](https://www.openml.org/d/48199) | uci | 1000 | 57 | 0 | 0 | 2 | pool: 44 spambase, 44095, 47153 spam (identical rows) |
| [thyroid](https://www.openml.org/d/48200) | uci | 215 | 5 | 0 | 0 | 3 | none found |
| [vehicle](https://www.openml.org/d/48201) | uci | 846 | 18 | 0 | 0 | 4 | pool: 54 vehicle, 44153, 5 seed subsamples (identical rows) |
| [vote](https://www.openml.org/d/48202) | uci | 435 | 16 | 0 | 0 | 2 | none found |
| [wine](https://www.openml.org/d/48203) | uci | 178 | 13 | 0 | 0 | 3 | dev: hd_uci__wine |
| [wisc](https://www.openml.org/d/48204) | uci | 699 | 9 | 0 | 0 | 2 | breast-w; not the same as wdbc |
| [zoo](https://www.openml.org/d/48205) | uci | 101 | 16 | 0 | 0 | 7 | none found |
| [openml-51](https://www.openml.org/d/51) | openml | 294 | 13 | 7 | 782 | 2 | none found |
| [openml-53](https://www.openml.org/d/53) | openml | 270 | 13 | 0 | 0 | 2 | heart-statlog, overlaps `heart` (Cleveland) |
| [openml-481](https://www.openml.org/d/481) | openml | 209 | 8 | 1 | 15 | 2 | none found |
| [openml-694](https://www.openml.org/d/694) | openml | 310 | 8 | 0 | 0 | 9 | pool: same id 694 (identical rows) |
| [openml-721](https://www.openml.org/d/721) | openml | 200 | 10 | 0 | 0 | 2 | none found |
| [openml-733](https://www.openml.org/d/733) | openml | 209 | 6 | 0 | 0 | 2 | none found |
| [openml-756](https://www.openml.org/d/756) | openml | 159 | 15 | 0 | 0 | 2 | none found |
| [openml-796](https://www.openml.org/d/796) | openml | 209 | 7 | 1 | 0 | 2 | none found |
| [openml-820](https://www.openml.org/d/820) | openml | 235 | 12 | 0 | 0 | 2 | none found |
| [openml-840](https://www.openml.org/d/840) | openml | 205 | 25 | 8 | 57 | 2 | none found |
| [openml-854](https://www.openml.org/d/854) | openml | 158 | 7 | 2 | 87 | 2 | none found |
| [openml-1063](https://www.openml.org/d/1063) | openml | 522 | 21 | 0 | 0 | 2 | pool: same id 1063 kc2; also kc1 shares rows |
| [openml-1495](https://www.openml.org/d/1495) | openml | 250 | 6 | 6 | 0 | 2 | none found |
| [openml-1510](https://www.openml.org/d/1510) | openml | 569 | 30 | 0 | 0 | 2 | dev: hd_uci__wdbc (identical rows); also duplicates `wdbc` in this suite |
| [openml-1523](https://www.openml.org/d/1523) | openml | 310 | 6 | 0 | 0 | 3 | pool: same id 1523 (identical rows) |
| [openml-40496](https://www.openml.org/d/40496) | openml | 500 | 7 | 0 | 0 | 10 | pool: same id 40496 (identical rows) |
| [openml-40705](https://www.openml.org/d/40705) | openml | 959 | 44 | 2 | 0 | 2 | none found |
| [openml-42585](https://www.openml.org/d/42585) | openml | 344 | 6 | 2 | 18 | 3 | none found |
| [openml-40981](https://www.openml.org/d/40981) | openml | 690 | 14 | 8 | 0 | 2 | none found |
| [haberman](https://raw.githubusercontent.com/milaan9/Clustering-Datasets/master/01.%20UCI/haberman.arff) | uci | 306 | 3 | 1 | 0 | 2 | none found |
| [ecoli](https://raw.githubusercontent.com/milaan9/Clustering-Datasets/master/01.%20UCI/ecoli.arff) | uci | 336 | 7 | 0 | 0 | 8 | dev: hd_uci__ecoli (identical rows) |
| [wdbc](https://raw.githubusercontent.com/milaan9/Clustering-Datasets/master/01.%20UCI/wdbc.arff) | uci | 569 | 31 | 0 | 0 | 2 | dev: hd_uci__wdbc (22/22 precise columns; this copy also keeps the ID column) |
| [dermatology](https://raw.githubusercontent.com/milaan9/Clustering-Datasets/master/01.%20UCI/dermatology.arff) | uci | 366 | 34 | 33 | 8 | 6 | none found |

OpenML names of the 19 original-id sets: 51 heart-h, 53 heart-statlog, 481 biomed, 694 diggle_table_a2,
721 pwLinear, 733 machine_cpu, 756 autoPrice, 796 cpu, 820 chatfield_4, 840 autoHorse, 854 fishcatch, 1063 kc2,
1495 qualitative-bankruptcy, 1510 wdbc, 1523 vertebra-column, 40496 LED-display-domain-7digit, 40705 tokyo1,
42585 penguins, 40981 Australian.

**Overlap summary (44):** 13 are in the training pool (`realpool/cache`): openml-16, -18, -22, -694, -1063,
-1523, -40496, banknote, biodeg, landsat, pima, spambase, vehicle. 7 are dev datasets (Gagolewski uci battery):
ecoli, glass, iono, wine, segment (= uci/statlog), wdbc and openml-1510 (both wdbc). **24 are clean**:
breast, dermatology, haberman, heart, iris, seeds, thyroid, vote, wisc, zoo, openml-51, -53, -481, -721, -733,
-756, -796, -820, -840, -854, -1495, -40705, -40981, -42585 (iris is shared with Gagolewski `other__iris`;
heart / openml-51 heart-h / openml-53 heart-statlog are related heart-disease tables).
Already banned: the authors' uploads 48185-48204 sit in `realpool/cache_banned`, but the *original* OpenML
copies above were not caught by the name ban. Name-only false alarms checked and dismissed: seeds vs
Pumpkin_Seeds, thyroid (new-thyroid, 215 rows) vs thyroid-ann, cpu vs cpu_small/cpu_act, wdbc vs
taiwanese_bankruptcy (11/22 column collision, chance), openml-53 heart-statlog vs dev statlog (image segmentation).
Caveat: the content test is weak for all-integer tables (vote, zoo, breast, wisc, iris, LED, dermatology);
those were checked by name only.

## 3. Cluster-PFN real-world sets (`clusterpfn/`)

Paper: Bhaskaran & Viering, "Transformers can do Bayesian clustering", arXiv 2510.24318 (Sec. 4-5, App. E.5).
Repo `baselines/Cluster-PFN` (github.com/pbhaskaran/Cluster-PFN): the CSVs in its `datasets/` and
`notebooks/experiments_missingness/missingness_vs_performance.ipynb`. These are the only real data they use;
all other experiments are on samples from their own GMM prior.

| file | n | d (raw) | K | what | source |
|---|---:|---:|---:|---|---|
| rna | 801 | 20 | 5 | TCGA pan-cancer RNA-seq, top-20 genes (BRCA/COAD/KIRC/LUAD/PRAD) | repo `datasets/data_top_20_RNA.csv` + `labels_RNA.csv` |
| gls1 | 165 | 3 | 3 | GWAS summary-statistic z-scores (LDL, BMI, CAD) | repo `datasets/GWAS_cl_data1.csv` |
| gls2 | 166 | 5 | 3 | GWAS z-scores (LDL, TG, CAD, BMI, WHR) | repo `datasets/GWAS_cl_data2.csv` |
| gls3 | 179 | 5 | 3 | GWAS z-scores (LDL, TG, BMI, stroke, CAD) | repo `datasets/GWAS_cl_data3.csv` |
| old_faithful | 272 | 2 | - | eruptions / waiting; **no labels** (y = -1), qualitative figure only | Rdatasets faithful.csv (URL in their demo notebook) |

Caveat: the GWAS `Cluster` labels (and the `entropy` column, dropped here) come from a model-based clustering
in McCaw et al. (2022), not an external ground truth.

**Protocol (as stated).** Unknown K: Cluster-PFN first predicts K (argmax of its K-head over 1..10), then
assignments conditioned on that K. Preprocessing: RNA reduced to 5 dims by PCA, then MinMax to [0,1]; GLS
MinMax; GLS1 (3-D) zero-padded to the model's 5 inputs. Missingness study: levels 0, 0.1, ..., 1.0 of entries
masked (nested masks, >= 1 observed entry per row; masked value = -2 for the PFN, mean/median imputation for
baselines), 20 repetitions (mask seeds 3000-3019). Baselines: GMM with K by AIC/BIC over 1..10 (n_init 10,
reg_covar 1e-4), Bayesian GMM / VI (10 inits), silhouette; model = 5-D "hard"-prior PFN (and its missingness
variant). Metrics: ARI, AMI, Purity (mean +- s.e. over the 20 runs), plus NLL on synthetic data.
Overlap: none of the 5 is in the dev set, the training pool (name and content), or the other two groups.
