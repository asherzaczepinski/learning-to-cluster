# Test 8: FROZEN dataset list (Dec 21 2026; committed before any download and before any model runs on these data)

Purpose: test Asher's hard picker (picker/; pick ONE method per dataset, no mixing) on data nobody has looked at. Its
dev result (picker/results/cv.md, leave-family-out CV on the spent sets of tests 4-7) is not a claim.
Candidates, routes and the reasons for each exclusion: final8/CANDIDATES.md (researched Dec 21, nothing downloaded).

**Scope, fixed in advance: real data with 2 to 20 groups whose label says what the thing is** (object, material,
scene, topic, species, organ / tissue / disease class, device or activity class). No sentiment, emotion, style,
sentence role, author or rating labels (test 7: every method scored about 0 on those).

None of these is in picker/results/practice_sources.json or a close relative of one (same images, same corpus, same
lab's tissue patches), nor in TabClustPFN's or Cluster-PFN's benchmarks, nor in the Gagolewski / Barton / ELKI / SIPU
sets. No single-cell or cytometry data (bloodmnist is excluded for that reason).

## Rules (as tests 4-7, plus three fixed now)
- Unobtainable data, or a table the leak check (realpool/leak_check.py, raw table vs the training pool) flags, is
  dropped before any model runs and replaced by the next reserve of the same kind, in the order below (DEVIATIONS.md).
- **Duplicates (new):** exact duplicate items (identical image bytes, identical text, identical table rows) are removed
  before embedding, keeping the first (trashnet looks doubled; brain_tumor_mri repeats images).
- More than 20,000 items -> fixed subset (default_rng(6)); more than 16 features -> PCA to 16; z-score per feature;
  non-numeric table columns and ID columns dropped; missing values -> the feature's median.
- Images: CLIP ViT-L/14 (openai) image embeddings. Text: all-mpnet-base-v2 (first 384 tokens).
- data/<name>.npz + FROZEN_SHA256.txt before any run. Each dataset is its own family, except massive_scenario +
  mtop_domain, which count as one family (both voice-assistant requests).

## Real data
| # | name | kind | route (final8/CANDIDATES.md) | label (groups) |
|---|---|---|---|---|
| 1 | trashnet | image | HF garythung/trashnet, train | material (6) |
| 2 | fmd_materials | image | HF mcimpoi/fmd_materials, train + test (mirror: MIT FMD.zip) | material (10) |
| 3 | kth_tips | image | KTH kth_tips_col_200x200.tar | material (10) |
| 4 | scene15 | image | HF Sean-DL/15-Scene-Recognition-With-Small-Training-Set, train + test | scene (15) |
| 5 | intel_scenes | image | HF sfarrukhm/intel-image-classification, train + test | scene (6) |
| 6 | whu_rs19 | image | HF jonathan-roberts1/WHU-RS19, train | aerial scene (19) |
| 7 | galaxy10_decals | image | HF matthieulel/galaxy10_decals, train + test | galaxy morphology (10) |
| 8 | kvasir_v2 | image | Simula kvasir-dataset-v2.zip | GI-tract finding (8) |
| 9 | dermamnist | image | Zenodo 10519652 dermamnist_128.npz (else 64, else 28 px), all splits | skin lesion (7) |
| 10 | organamnist | image | Zenodo 10519652 organamnist_128.npz (else 64, else 28 px), all splits | organ (11) |
| 11 | kather2016 | image | HF 1aurent/Kather-texture-2016, train | tissue (8) |
| 12 | brain_tumor_mri | image | HF BJyotibrat/Masoud-Nickparvar-Brain-Tumor-MRI-Dataset, train | tumour type (4) |
| 13 | deepweeds | image | HF Project-AgML/DeepWeeds_classification, train; "Negative" dropped | weed species (8) |
| 14 | fashion_master | image | HF ashraq/fashion-product-images-small, train; masterCategory groups with >= 200 items | product type (4) |
| 15 | massive_scenario | text | HF mteb/amazon_massive_scenario, en, all splits | request domain (18) |
| 16 | mtop_domain | text | HF mteb/MTOPDomainClassification, en, all splits | request domain (11) |
| 17 | medical_abstracts | text | HF TimSchopf/medical_abstracts, train + test | disease class (5) |
| 18 | reuters_r8 | text | HF yangwang825/reuters-21578, train + test | topic (8) |
| 19 | patent_cpc | text | HF ccdv/patent-classification, abstract, all splits | CPC section (9) |
| 20 | scotus_issue | text | HF coastalcph/lex_glue, scotus, all splits | issue area (13) |
| 21 | bitext_support | text | HF bitext/Bitext-customer-support-llm-chatbot-training-dataset, train | request category (11) |
| 22 | code_language | text | HF code-search-net/code_search_net, all, test; func_code_string | programming language (6) |
| 23 | language_id | text | HF papluca/language-identification, test | language (20) |
| 24 | nigeria_news | text | HF okite97/news-data, train + test | topic (6) |
| 25 | dry_bean | table | UCI 602 | bean variety (7) |
| 26 | sensorless_drive | table | UCI 325 static zip | motor condition (11) |
| 27 | codon_usage | table | UCI 577 static zip; rows with non-numeric codon values dropped | kingdom (11) |
| 28 | anuran_species | table | UCI 406 static zip; RecordID dropped | frog species (10) |
| 29 | crop_mapping | table | UCI 525 static zip | crop type (7) |
| 30 | daily_sports | table | UCI 256 static zip; per segment and channel: mean, std, min, max (180) -> PCA16 | activity (19) |
| 31 | pavia_university | table | HF danaroth/pavia PaviaU.mat + PaviaU_gt.mat; unlabelled pixels dropped | surface material (9) |
| 32 | urban_land_cover | table | UCI 295 static zip, training + testing files | land cover (9) |

## Reserves (in this order, same kind only)
Image: rsscn7, siri_whu, pacs_art_cartoon (art_painting + cartoon only), afhq, animals10, chest_xray, pathmnist
(only if kather2016 fails), lc25000. Text: snips. Table: wireless_indoor, hcv, libras, wisdm.

## Fresh synthetic shapes
40 datasets from proto/convention.py sample() with switch c=1 at seeds 8000-8039 (n = 2,000, D from 2,2,2,3,4,8);
fewer than 2 groups -> next seed.
