# Test 8: candidate datasets (DRAFT, Dec 21 2026; nothing downloaded, no model run)

These are candidates. They are not frozen yet. The frozen list (DATASETS.md) is chosen from them after the download and leak checks.

## Rules used to pick them
- **Real data with 2 to 20 ground-truth groups.** The label says **what the thing is**: object or product type, topic or
  subject, species, scene type, material, device or activity class, or disease or tissue class. No subjective or style labels
  (sentiment, emotion, style, sentence role, author or copyist, rating). In test 7 every method scored ARI about 0 on those.
- **Mix:** 14 image datasets (CLIP ViT-L/14 openai, image features), 11 text datasets (all-mpnet-base-v2) and 8 tables
  (UCI, numeric, at least 300 rows), plus reserves in case some fail.
- **Hard exclusions.** A candidate may not share images, texts or a source with any of these:
  - everything in `picker/results/practice_sources.json` (the 618 OpenML `*.npz` ids are checked by the later leak check),
    `final4/DATASETS.md`, `final5/DATASETS.md`, `final6/DATASETS.md`, `final7/DATASETS.md` and `final4/CANDIDATES.md`;
  - image: anything derived from ImageNet (Imagenette, Imagewoof, Tiny-ImageNet, ImageNet-R/-Sketch/-A, STL-10), CIFAR, the
    MNIST family (MNIST, Fashion-MNIST, KMNIST, EMNIST, USPS), SVHN, COIL, Caltech-101/256, Food-101, Oxford Flowers / TF
    flowers, Oxford Pets, GTSRB, EuroSAT, beans, rock-paper-scissors, horses-or-humans;
  - text: AG News, BBC News, 20 Newsgroups, Yahoo Answers, DBpedia, StackOverflow / StackExchange, SearchSnippets, Reddit,
    TREC, arXiv-classification (ccdv), tweet_topic, PubMed RCT, emotion, IMDB, and WOS (it was on the test-6 list);
  - all single-cell and cytometry data; Gagolewski's batteries (fcps, sipu, wut, graves, uci, other, mnist); the Barton,
    ELKI and SIPU sets;
  - TabClustPFN's 44 real benchmarks. From arXiv 2601.21656 these are OpenML 16, 18, 22, 51, 53, 481, 694, 721, 733, 756,
    796, 820, 840, 854, 1063, 1495, 1510, 1523, 40496, 40705, 42585, 40981 and UCI haberman, banknote, iris, thyroid, ecoli,
    seeds, pima, breast, wisc, glass, wine, heart, vote, zoo, vehicle, segment, wdbc, iono, dermatology, landsat, biodeg and
    spambase. Also Cluster-PFN's TCGA, GWAS and Old Faithful sets. None of the candidates below is one of these;
  - tables: no well-known OpenML staples. The 645 OpenML names in `realpool/openml_keep.json` were scanned by name, and no
    candidate name appears there. `realpool/leak_check.py` still has to be run on every table before freezing.
- **Routes need no login.** They are a Hugging Face repo with parquet files (checked through datasets-server `/info` and
  `/parquet` on Dec 21), a static UCI zip, or a direct URL. "Verified" means the repo's features, splits and parquet files
  were read, or an HTTP HEAD returned 200, on Dec 21. Nothing was downloaded.
- **Same rules as tests 4-7 once frozen.** Unobtainable data is dropped before any model runs. More than 20,000 points
  means a fixed random subset of 20,000. More than 16 features means PCA to 16. Then z-score, and the leak check on every
  table.

---

## A. Image (14): CLIP ViT-L/14

| # | name | route (no login) | label -> groups | size | why it is not a relative of an exclusion | verified |
|---|---|---|---|---|---|---|
| 1 | trashnet | HF `garythung/trashnet`, split `train` (parquet, 4 files) | `label`: cardboard, glass, metal, paper, plastic, trash -> **6** (material) | 5,054 rows | Stanford TrashNet photos (Thung & Yang 2016), taken by the authors; not from any excluded source. **Dedup by image hash first:** 5,054 is exactly twice the original 2,527, so the rows look doubled | yes (HF info + parquet) |
| 2 | fmd_materials | HF `mcimpoi/fmd_materials`, `train` + `test` (parquet); mirror `https://people.csail.mit.edu/celiu/CVPR2010/FMD/FMD.zip` (HEAD 200, 59 MB) | `label`: fabric, foliage, glass, leather, metal, paper, plastic, stone, water, wood -> **10** (material) | 1,000 | Flickr Material Database (Sharan et al.), Flickr photos picked by hand; no overlap with the exclusions | yes |
| 3 | kth_tips | `https://www.csc.kth.se/cvap/databases/kth-tips/kth_tips_col_200x200.tar` (HEAD 200, 72 MB; **not** the .tar.gz, which is 404) | folder name -> **10** materials (sandpaper, aluminium foil, styrofoam, sponge, corduroy, linen, cotton, brown bread, orange peel, cracker) | 810 | KTH lab photos of 10 material samples taken under controlled lighting and scale; different photos from FMD | yes (HEAD) |
| 4 | scene15 | HF `Sean-DL/15-Scene-Recognition-With-Small-Training-Set`, `train` + `test` (parquet) | `label` -> **15** scene types (coast, forest, highway, kitchen, office, store, ...) | 4,570 | Lazebnik 15-Scenes (2006): Oliva-Torralba, Fei-Fei-Perona and Lazebnik photos. Not ImageNet, not Caltech | yes |
| 5 | intel_scenes | HF `sfarrukhm/intel-image-classification`, `train` + `test` (parquet) | `label`: buildings, forest, glacier, mountain, sea, street -> **6** (scene) | 17,034 | Intel / Analytics Vidhya scene challenge photos; separate from scene15 and the exclusions | yes |
| 6 | whu_rs19 | HF `jonathan-roberts1/WHU-RS19`, `train` (parquet) | `label` -> **19** aerial scene types (airport, beach, bridge, port, viaduct, ...) | 1,005 | Google Earth aerial images at about 0.5 m per pixel. EuroSAT is 64 px Sentinel-2 at 10 m: a different sensor, different images and a different source | yes |
| 7 | galaxy10_decals | HF `matthieulel/galaxy10_decals`, `train` + `test` (parquet); original `https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5` (HEAD 200, 2.7 GB) | `label` (int 0-9) -> **10** galaxy morphology classes (Galaxy Zoo DECaLS votes) | 17,736 | Astronomy images. The test-6 `sdss` table was SDSS colour photometry, not DECaLS images, and labelled star / galaxy / QSO, not morphology | yes |
| 8 | kvasir_v2 | `https://datasets.simula.no/downloads/kvasir/kvasir-dataset-v2.zip` (HEAD 200, 2.5 GB) | folder -> **8** GI-tract classes (polyps, esophagitis, ulcerative colitis, normal z-line / pylorus / cecum, dyed-lifted-polyps, dyed-resection-margins) | 8,000 | Endoscopy images from Vestre Viken hospital (Simula). The HF copy `San-D/Kvasir_V2` has only 800 rows, so use the zip. Do not use HyperKvasir: it has 23 classes and is a superset relative | yes (HEAD) |
| 9 | dermamnist | `https://zenodo.org/records/10519652/files/dermamnist_128.npz` (MedMNIST+; HEAD shows 373 MB; the 28 px `dermamnist.npz` is HEAD 200) | `train/val/test_labels` -> **7** skin-lesion diagnoses (HAM10000) | 10,015 | MNIST only in name: these are dermatoscope photos from HAM10000 with no MNIST images. Use 128 px so CLIP does not see 28 px thumbnails | yes (HEAD) |
| 10 | organamnist | `https://zenodo.org/records/10519652/files/organamnist_128.npz` (the 28 px `organamnist.npz` is HEAD 200, 38 MB; I did not HEAD-check the 128 px file) | labels -> **11** abdominal organs (axial CT, LiTS) | 58,850 -> 20,000 | CT slices of organs, with no MNIST content. Same MedMNIST packaging as dermamnist but a different source, modality and label, so they are separate families | 28 px file yes; 128 px **not checked** |
| 11 | kather2016 | HF `1aurent/Kather-texture-2016`, `train` (parquet) | `label`: adipose, complex, debris, empty, lympho, mucosa, stroma, tumor -> **8** tissue types | 5,000 | Colorectal H&E histology patches (Kather 2016, Zenodo 53169). Same lab as NCT-CRC-HE / PathMNIST, so use only one of the two (PathMNIST is a reserve) | yes |
| 12 | brain_tumor_mri | HF `BJyotibrat/Masoud-Nickparvar-Brain-Tumor-MRI-Dataset`, `train` (parquet) | `label`: glioma, meningioma, notumor, pituitary -> **4** (1,800 each) | 7,200 | Brain MRI slices (figshare + SARTAJ + Br35H). The Kaggle original has 7,023 images and this copy has 7,200, so **dedup by image hash first**; the Kaggle set is known to repeat images across its sources | yes |
| 13 | deepweeds | HF `Project-AgML/DeepWeeds_classification`, `train` (parquet) | `species`, **drop "Negative"** -> **8** weed species (about 1,000 each) | 8,403 of 17,509 | Field photos from Queensland (Olsen et al. 2019). Plant species, but not Oxford flowers or beans | yes |
| 14 | fashion_master | HF `ashraq/fashion-product-images-small`, `train` (parquet) | `masterCategory`, keep groups with at least 200 items -> **4** (Apparel, Accessories, Footwear, Personal Care) | 43,941 -> 20,000 | Myntra catalogue photos (Kaggle "Fashion Product Images"). Not Fashion-MNIST, which uses Zalando 28 px greyscale images | yes (label counts from HF statistics) |

## B. Text (11): all-mpnet-base-v2

| # | name | route (no login) | label -> groups | size | why it is not a relative of an exclusion | verified |
|---|---|---|---|---|---|---|
| 15 | massive_scenario | HF `mteb/amazon_massive_scenario`, config **`en`**, train + validation + test (parquet; the original `AmazonScience/massive` is script-only) | `label_text` -> **18** scenarios (alarm, calendar, cooking, email, iot, music, news, qa, weather, ...) | 16,521 | Amazon voice-assistant requests (SLURP-based). Not TREC, which labels the type of answer a question wants; this labels the domain of the request. **Do not also use HWU64**, because SLURP re-uses the HWU64 texts | yes |
| 16 | mtop_domain | HF `mteb/MTOPDomainClassification`, config **`en`**, all splits (parquet) | `label` -> **11** domains (alarm, calling, event, messaging, music, news, people, recipes, reminder, timer, weather) | 22,288 -> 20,000 | Facebook MTOP. Separate from MASSIVE (different company and annotators), but the same kind of data, so it may be safest to treat 15 and 16 as one family | yes |
| 17 | medical_abstracts | HF `TimSchopf/medical_abstracts`, config `default`, train + test (parquet) | `condition_label` 1-5 -> **5** (neoplasms, digestive, nervous system, cardiovascular, general pathological) | 14,438 | Whole abstracts labelled by disease class (Schopf et al. 2023). PubMed RCT labels the role of each sentence, which is a different task and text unit | yes |
| 18 | reuters_r8 | HF `yangwang825/reuters-21578`, train + test (parquet) | `label`: acq, crude, earn, grain, interest, money-fx, ship, trade -> **8** | 7,674 | Reuters-21578 R8 newswire (1987). Not AG News, BBC or 20NG. Imbalanced: earn and acq are about 70% | yes |
| 19 | patent_cpc | HF `ccdv/patent-classification`, config **`abstract`**, train + validation + test (parquet) | `label` -> **9** CPC sections (Human Necessities, Chemistry, Physics, Electricity, ...) | 35,000 -> 20,000 | BigPatent-derived. Same uploader as the excluded ccdv/arxiv-classification, but different texts (US patents vs arXiv papers) and a different label set | yes |
| 20 | scotus_issue | HF `coastalcph/lex_glue`, config **`scotus`**, all splits (parquet) | `label` -> **13** issue areas (criminal procedure, civil rights, economic activity, ...) | 7,800 | US Supreme Court opinions (Spaeth issue areas). Legal domain, no overlap with any exclusion. Opinions are long, and mpnet keeps only the first 384 tokens | yes |
| 21 | bitext_support | HF `bitext/Bitext-customer-support-llm-chatbot-training-dataset`, `train` (parquet) | `category` -> **11** (ACCOUNT, ORDER, REFUND, INVOICE, DELIVERY, SHIPPING, PAYMENT, ...) | 26,872 -> 20,000 | Customer-support requests labelled by topic. **Caveat:** the texts are partly machine-generated (template + LLM), so they are less "real" than the others | yes |
| 22 | code_language | HF `code-search-net/code_search_net`, config `all`, split `test` (parquet) | `language` -> **6** (go, java, javascript, php, python, ruby) | 100,529 -> 20,000 | GitHub functions (`func_code_string`). Not StackOverflow posts. The label is the programming language, an objective fact about the text | yes |
| 23 | language_id | HF `papluca/language-identification`, `test` (or all splits) (parquet) | `labels` -> **20** languages (500 each in test) | 10,000 (90,000 in all) | Amazon reviews + XNLI + STSb + Opus sentences labelled by language. The label is objective, not sentiment. Caveat: mpnet is English-centred, so this mostly tests whether the embeddings separate scripts | yes |
| 24 | nigeria_news | HF `okite97/news-data`, train + test (parquet) | `Category`: sports, business, politics, health, entertainment, tech -> **6** | 5,514 | Nigerian news headlines + excerpts: a different outlet, country and years from AG News and BBC. It is still "news by topic", so it is the closest in spirit to the excluded news sets (sources differ) | yes |
| 25 | snips | HF `benayas/snips`, train + test (parquet) | `category` -> **7** intents (GetWeather, PlayMusic, BookRestaurant, RateBook, AddToPlaylist, SearchScreeningEvent, SearchCreativeWork) | 14,484 | Sonos/Snips 2017 voice-assistant queries. Same kind of data as 15 and 16, so pick at most two of {15, 16, 25} if families should be distinct | yes |

## C. Tables (8): UCI, numeric

| # | name | route (no login) | label -> groups | size | why it is not a relative of an exclusion | verified |
|---|---|---|---|---|---|---|
| 26 | dry_bean | `ucimlrepo.fetch_ucirepo(id=602)` (API has a CSV) or `https://archive.ics.uci.edu/static/public/602/dry+bean+dataset.zip` (HEAD 200) | `Class` -> **7** bean varieties | 13,611 x 16 | Koklu & Ozkan 2020. Not in the 645 pool names. OpenML seems to have a copy (did 45741 "beans", name only, not opened), so the **leak check matters here**. Same author as Pumpkin_Seeds (in the pool) and rice/raisin (used), but different seeds and images | yes |
| 27 | sensorless_drive | `https://archive.ics.uci.edu/static/public/325/dataset+for+sensorless+drive+diagnosis.zip` (HEAD 200; ucimlrepo has no CSV for id 325) | last column -> **11** motor component conditions | 58,509 x 48 -> 20,000, PCA16 | Electric motor current features. On OpenML (4536 / 42174) but not in the 645-name pool and not a staple | yes |
| 28 | codon_usage | `https://archive.ics.uci.edu/static/public/577/codon+usage.zip` (HEAD 200) | `Kingdom` -> **11** (archaea, bacteria, phage, plasmid, plant, invertebrate, vertebrate, mammal, rodent, primate, virus) | 13,028 x 64 codon frequencies -> PCA16 | Organism kingdom from codon frequencies (CUTG). No OpenML name match. Two rows have bad values in the first codon columns; drop them | yes |
| 29 | anuran_species | `https://archive.ics.uci.edu/static/public/406/anuran+calls+mfccs.zip` (HEAD 200) | `Species` -> **10** frog species (Family 4 and Genus 8 are alternatives) | 7,195 x 22 MFCCs | Frog call syllables. No OpenML name match. Drop RecordID before clustering | yes |
| 30 | crop_mapping | `https://archive.ics.uci.edu/static/public/525/crop+mapping+using+fused+optical+radar+data+set.zip` (HEAD 200) | `label` -> **7** crop types (corn, peas, canola, soybeans, oats, wheat, broadleaf) | 325,834 x 174 -> 20,000, PCA16 | RapidEye optical + UAVSAR radar over Manitoba. Not EuroSAT, not covertype, no OpenML name match | yes |
| 31 | daily_sports | `https://archive.ics.uci.edu/static/public/256/daily+and+sports+activities.zip` (HEAD 200) | folder a01-a19 -> **19** activities | 9,120 segments x (125 x 45) -> flatten or per-channel mean/std -> PCA16 | Body-worn IMU recordings (Bilkent, Altun & Barshan). Not UCI HAR (test 6), which used different subjects, sensors and lab. Activity class is allowed. **Fix the feature rule before freezing** (suggestion: per-channel mean, std, min and max = 180 features -> PCA16) | yes |
| 32 | pavia_university | HF raw files `https://huggingface.co/datasets/danaroth/pavia/resolve/main/PaviaU.mat` + `PaviaU_gt.mat` (HEAD 302 to the HF CDN; the ehu.eus originals return 403) | ground truth 1-9 (0 = unlabelled, dropped) -> **9** surface materials (asphalt, meadows, gravel, trees, metal sheets, bare soil, bitumen, bricks, shadows) | 42,776 labelled pixels x 103 bands -> 20,000, PCA16 | ROSIS hyperspectral image of Pavia. The pool has **Indian_pines** (AVIRIS, a different scene and sensor), so this is the same kind of task but different data. The leak check should pass. Flag it if families must differ by kind | yes (HEAD) |
| 33 | urban_land_cover | `https://archive.ics.uci.edu/static/public/295/urban+land+cover.zip` (HEAD 200) | `class` -> **9** urban cover types (trees, grass, soil, concrete, asphalt, buildings, cars, pools, shadows) | 168 + 507 = 675 x 147 -> PCA16 | Johnson & Xie, multi-scale image segments. No OpenML name match | yes |

## Reserves (use in this order if main candidates fail the download or leak check)

| name | kind | route | label -> groups | notes |
|---|---|---|---|---|
| rsscn7 | image | HF `jonathan-roberts1/RSSCN7`, train (parquet, verified) | 7 aerial scene types, 2,800 | Same domain as whu_rs19, so a different family is not guaranteed |
| siri_whu | image | HF `jonathan-roberts1/SIRI-WHU` (verified) | 12 aerial scene types, 2,400 | Same Wuhan group as WHU-RS19; use only if whu_rs19 fails |
| lc25000 | image | HF `1aurent/LC25000` (verified) | `organ` x `label` -> 5 (lung benign / adeno / squamous, colon benign / adeno), 25,000 | Grown by augmentation from 1,250 originals, so near-duplicates inflate scores. Low priority |
| animals10 | image | HF `dgrnd4/animals-10` (verified) | 10 animals (Italian names), 26,179 | Google Images, not ImageNet-derived, but the classes look CIFAR / STL-like |
| pacs_art_cartoon | image | HF `flwrlabs/pacs` (verified), **only `domain` in {art_painting, cartoon}** | 7 objects, 4,392 | The photo domain uses Caltech-256 and the sketch domain uses Sketchy / TU-Berlin (Sketchy photos come from ImageNet), so both are excluded |
| afhq | image | HF `huggan/AFHQ` (verified) | cat / dog / wild -> 3, 16,130 | Animal faces; very easy for CLIP |
| chest_xray | image | HF `hf-vision/chest-xray-pneumonia` (verified) | normal / pneumonia -> 2, 5,856 | Disease class; weak for CLIP |
| pathmnist | image | `https://zenodo.org/records/10519652/files/pathmnist.npz` (HEAD 200) | 9 tissue types | NCT-CRC-HE: the same family as kather2016, so use only one |
| bloodmnist | image | zenodo `bloodmnist_128.npz` (size shown) | 8 blood-cell types | **Possibly excluded:** these are single-cell microscope images, so the "no single-cell" rule may cover them. Ask before using |
| wireless_indoor | table | `https://archive.ics.uci.edu/static/public/422/wireless+indoor+localization.zip` (HEAD 200) | 4 rooms, 2,000 x 7 | Room location from WiFi signal strength; no OpenML name match |
| wisdm | table | `https://archive.ics.uci.edu/static/public/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip` (HEAD 200), `arff_files/phone/accel` | 18 activities | Needs ARFF parsing and has several eating activities that are hard to separate. Activity class, separate from UCI HAR |
| hcv | table | `ucimlrepo` id 571 (has a CSV) | `Category` -> 5 (donor, suspect donor, hepatitis, fibrosis, cirrhosis), 615 | 87% donors; fibrosis and cirrhosis are disease stages. On OpenML (43009 / 46593), not in the pool names |
| libras | table | UCI 181 | 15 hand movements, 360 x 90 | On OpenML (299, 40736). Small |

## Not used, and why (so nobody re-proposes them)
- biorxiv / medrxiv clustering (MTEB): 26 / 51 categories, over 20.
- HuffPost news category: 42 categories. Ohsumed: 23. MTSamples: 40. Symptom2Disease: 22. HyperKvasir: 23.
- CLINC150: 150 intents, and the HF copies have no domain field.
- `Lezh1n/ecommerce-product-classification-by-categories`: 33 classes and looks LLM-generated.
- CFPB complaints `Product`: categories were renamed over time and overlap each other.
- UIUC Sports Event (Stanford URL 404). Leeds Butterfly (URL 404; the HF copy has only segmentation masks as label).
- Gene-expression cancer RNA-seq (UCI 401): TCGA, which is Cluster-PFN's benchmark source.
- Stanford Dogs, Imagewoof-like sets (ImageNet). Office-Caltech, Natural Images (Kaggle; uses Caltech / Flowers).
- HWU64 (SLURP / MASSIVE re-use its texts). WOS (was on test 6).
- Turkish music, emotion, sentiment, rating, author and copyist labels (subjective, or ARI about 0 in test 7).

## Counts
Main: 14 image + 11 text + 8 table = **33**. Reserves: 9 image + 4 table.

**Possible family overlaps to settle before freezing:** {massive_scenario, mtop_domain, snips} (all voice-assistant
requests); {kather2016, pathmnist}; {dermamnist, organamnist} share only the MedMNIST packaging, so I treat them as
separate.
