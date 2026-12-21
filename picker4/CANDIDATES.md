# Picker v4: candidate datasets (written 2026-12-21, before any split or download)

## Rules every candidate follows
- Real data. The label says **what the thing is** (object/product type, topic/subject, species, scene, material,
  device/activity class, disease/tissue class, language, domain). No subjective labels (sentiment, emotion, style, rating, author).
- 2 to 20 ground-truth groups after the stated filter. If a set has more than 20 fine classes, a coarse label
  **column** with 20 or fewer groups is named.
- At least about 500 items (most are 1,000 to 50,000; bigger sets get capped at 20,000 by `finish` anyway).
- No login: a Hugging Face repo with parquet files (checked on `datasets-server.huggingface.co` /info and /parquet;
  label counts from /statistics where shown), or a static UCI zip / direct URL (HTTP HEAD 200). No Zenodo-only routes,
  no script-only HF repos.
- Hard exclusions: nothing that shares images, texts or source with the sets already used (agnews ... single-cell,
  MNIST family, ImageNet-derived, Gagolewski, UCI classics), test 8's used/considered list, the TabClustPFN OpenML ids,
  or (for tables) well-known OpenML staples. Tables that ARE on OpenML give the id.
- **family** = sets sharing a source or a lab. Sets in one family must land on the same side of the split
  (`split.py` deals families, not sets).

How "verified" was checked (all on 2026-12-21):
- **DS** = datasets-server `/info` (features, splits, row counts) and `/parquet` (parquet files exist, `failed=[]`).
- **ST** = datasets-server `/statistics` gave the label frequencies quoted in the "label" column.
- **HEAD** = UCI API metadata (`archive.ics.uci.edu/api/dataset?id=N`) plus HTTP HEAD 200 on the static zip; or
  HEAD 200 with `content-type: application/zip` on timeseriesclassification.com (a wrong name returns 302 to 404.php, so the 200 is real).
- **OML** = name searched in the full OpenML active list (7,467 datasets, ids up to 48586).

Flags: **[DOUBT]** = verified to exist and to meet the rules, but there is a judgement call (written in the row); the
caller should decide before the split. Rows without a flag are clean as far as I could check.

Counts: 38 image, 28 text, 28 table rows below = 94 rows in 91 families (see the family column; the families
shared by more than one row are `openrxiv` (text #12-13) and `ucr_keogh_lab` (table #21, #22, #24)). Rows marked
[DOUBT]: 3 image, 2 text, 3 table. Without the [DOUBT] rows: 35 image, 26 text, 25 table.

---

## Image (embedded with CLIP)

| # | name | family | route | label -> groups (+ filter) | size | why not related to an exclusion | verified |
|---|---|---|---|---|---|---|---|
| 1 | asirra_cats_dogs | asirra | HF `microsoft/cats_vs_dogs`, cfg `default`, split `train` | `labels` -> 2 (cat, dog) | 23,410 | Microsoft Asirra photos (Petfinder); not Oxford Pets, not ImageNet | DS |
| 2 | alzheimer_mri | alzheimer_mri_kaggle | HF `Falah/Alzheimer_MRI`, `default`, `train`+`test` | `label` -> 4 (Mild / Moderate / Non / Very-mild demented) | 6,400 | brain MRI slices; brain_tumor_mri (test 8) is a different Kaggle set (tumour types) | DS |
| 3 | malaria_cells | nih_malaria | HF `dpdl-benchmark/malaria`, `default`, `train` | `label` (int) -> 2 (parasitized, uninfected), 13,779 each | 27,558 | NIH thin blood-smear cell crops; not MedMNIST (bloodmnist is Acevedo 2020) | DS, ST |
| 4 | patch_camelyon | camelyon | HF `dpdl-benchmark/patch_camelyon`, `default`, `train` (+`validation`,`test`) | `label` -> 2 (tumour, normal lymph-node tissue) | 327,680 | Camelyon16 lymph-node patches; not Kather/NCT-CRC (pathmnist, kather2016), not LC25000 | DS |
| 5 | smallnorb | norb | HF `dpdl-benchmark/smallnorb`, `default`, `train`+`test` (use `image`) | `label_category` -> 5 (animals, humans, airplanes, trucks, cars) | 48,600 | NYU toy-object photos; not COIL, not ImageNet | DS |
| 6 | rvl_cdip | iit_cdip | HF `chainyo/rvl-cdip`, `default`, `test` (40,000) or `train` | `label` -> 16 document types (letter, form, invoice, resume, ...) | 400,000 | scanned tobacco-litigation documents; nothing document-like is excluded | DS |
| 7 | cnmc_leukemia | cnmc_2019 | HF `dwb2023/cnmc-leukemia-2019`, `default`, `train` | `label` / `class_label` (string) -> 2 (ALL blast vs normal HEM cell) | 10,661 | C-NMC 2019 B-ALL cell images; not bloodmnist source. /statistics failed (image decode error on a few files), parquet is fine | DS |
| 8 | large_scale_fish | izmir_fish | HF `FriedParrot/a-large-scale-fish-dataset`, `default`, all splits | `class_name` -> 9 seafood species (sea bass, trout, shrimp, ...) ~800 each | 9,000 | Ulucan et al. 2020 supermarket fish photos (Izmir Univ. of Economics; not Koklu's lab) | DS, ST |
| 9 | kidney_ct | kidney_ct_kaggle | HF `mhmad240/kidney-ct-classification`, `default`, all splits | `label` -> 4 (cyst, normal, stone, tumour) | 12,446 | kidney CT slices (Islam et al. 2022, Dhaka hospitals); no CT set is excluded (organamnist is a different CT source) | DS |
| 10 | human_action_images | har_images_kaggle | HF `Bingsu/Human_Action_Recognition`, `default`, `train` only (test is unlabelled) | `labels` -> 15 actions (cycling, eating, texting, ...) 840 each | 12,600 | still photos of people doing actions; not UCI HAR (sensor) and not Stanford40 | DS, ST |
| 11 | bdd100k_scene | bdd100k | HF `dronefreak/BDD100K-Scenario-Classification`, `default`, `train` | `label` -> keep groups with >= 300 and drop `undefined`: city street 43,581 / highway 17,414 / residential 8,105 / parking lot 378 = 4 | 69,478 | dash-cam frames (Berkeley DeepDrive); sibling repos -Weather/-Period are the SAME images (same family, do not add) | DS, ST |
| 12 | cretan_pollen | cretan_pollen | HF `dronefreak/Cretan-Pollen-CPD-1`, cfg `default`, `train` | `label` -> 20 pollen taxa | 4,027 | microscope pollen grains (Cretan Pollen Dataset v1); nothing similar excluded | DS |
| 13 | isiis_plankton | isiis_plankton | HF `dronefreak/ISIIS-Plankton-Luo2018`, cfg `default`, `train` | `group` (37 coarse) -> keep groups with >= 1,000: fish, detritus, copepod_oithona, appendicularian, shrimp_lucifer, diatom_chain, copepod_calanoid, shrimp_sergestidae, siph_calycophoran, hydro_narcomedusae = 10 | 32,557 | in-situ plankton imager (Luo et al. 2018, Gulf of Mexico) | DS, ST |
| 14 | manitoba_weeds | manitoba_weeds | HF `dronefreak/Manitoba-Weed-Seedlings`, `default`, `train` | `label` -> 8 seedling species | 34,666 | Univ. of Manitoba weed seedlings; different lab and species from DeepWeeds (test 8) and Aarhus seedlings | DS |
| 15 | plant_seedlings_aarhus | aarhus_seedlings | HF `Project-AgML/plant_seedlings_aarhus`, `default`, `train` | `label` -> 12 species | 5,539 | Aarhus Univ. Plant Seedlings; not DeepWeeds | DS |
| 16 | sorghum_weeds | agml_sorghum_weed | HF `Project-AgML/sorghum_weed_classification`, `default`, `train` | `label` -> 3 (broadleaf weed, grass, sorghum) | 4,312 | sorghum field crops; independent source | DS |
| 17 | soybean_insects | agml_soybean_insect | HF `Project-AgML/soybean_insect_classification`, `default`, `train` | `label` -> 3 (caterpillar, Diabrotica speciosa, healthy leaf) | 6,410 | Brazilian soybean leaf images | DS |
| 18 | vegetables_bd | agml_vegetable_bd | HF `Project-AgML/vegetable_classification_bangladesh`, `default`, `train` | `label` -> 12 vegetables | 4,319 | Bangladeshi market vegetables; not Food-101, not fruit sets | DS |
| 19 | mh_weed16 | mh_weed16 | HF `Project-AgML/MH_Weed16_weed_variety_classification`, `default`, `train` | `label` -> 16 weed species (Maharashtra) | 19,141 | Indian weed photos; not DeepWeeds (Australian) | DS |
| 20 | rice_leaf_disease | agml_rice_leaf | HF `Project-AgML/rice_leaf_disease_classification`, `default`, `train` | `label` -> 6 (5 diseases + healthy) | 3,829 | rice LEAF photos; the excluded `rice` is UCI Cammeo/Osmancik grain measurements (Koklu), unrelated | DS |
| 21 | paddy_disease | paddy_doctor | HF `Project-AgML/paddy_disease_classification`, `default`, `train` | `label` -> 10 (9 diseases + normal) | 10,407 | Paddy Doctor (Tamil Nadu); separate source from #20 | DS |
| 22 | ccmt_crop_pest | ccmt_ghana | HF `Project-AgML/crop_pest_disease_classification`, cfg `raw` (NOT `augmented`), `train` | `label` -> 18 pest/disease classes (all >= 285); coarse alternative `crop` -> 4 (cassava, cashew, tomato, maize) | 25,170 | CCMT dataset (Ghana). Has cassava images but not the Makerere cassava set | DS, ST |
| 23 | fruitnet | fruitnet | HF `Project-AgML/FruitNet_quality_classification`, `default`, `train` | `crop` -> 7 fruits (apple, banana, guava, lemon, lime, orange, pomegranate) | 19,526 | Indian fruit photos (FruitNet, Meshram & Patil); not Fruits-360 | DS |
| 24 | fresh_rotten_fruit | agml_fresh_rotten | HF `Project-AgML/fresh_rotten_fruit_classification`, cfg `raw` (NOT `augmented`), `train` | `fruit_type` -> 8 fruits, 400 each | 3,200 | separate source from #23 | DS, ST |
| 25 | corn_leaf_disease | plantvillage | HF `Project-AgML/corn_maize_leaf_disease`, `default`, `train` | `label` -> 4 (blight, common rust, gray leaf spot, healthy) | 4,188 | Kaggle corn set built FROM PlantVillage + PlantDoc, so family = plantvillage (never put PlantVillage itself on the other side) | DS |
| 26 | canadian_cropland | canadian_cropland | HF `jonathan-roberts1/Canadian_Cropland`, `default`, `train` | `label` -> 10 crop types | 14,111 | Sentinel-2 patches over Canada (Jacques et al. 2023). Same satellite as EuroSAT but different images, regions and classes | DS |
| 27 | ustc_smoke_rs | ustc_smokers | HF `jonathan-roberts1/USTC_SmokeRS`, `default`, `train` | `label` -> 6 (cloud, dust, haze, land, seaside, smoke) | 6,225 | MODIS scenes (USTC); not an excluded aerial lab | DS |
| 28 | sat6 | deepsat | HF `jonathan-roberts1/SAT-6`, `default`, `train` | `label` -> 6 land covers | 81,000 | NAIP 28x28 patches (DeepSat). SAT-4 is the same source (same family, do not add) | DS |
| 29 | nasc_tg2 | nasc_tg2 | HF `jonathan-roberts1/NaSC-TG2`, `default`, `train` | `label` -> 10 natural scenes | 20,000 | Tiangong-2 space-station imagery | DS |
| 30 | rs_c11 | rs_c11 | HF `jonathan-roberts1/RS_C11`, `default`, `train` | `label` -> 11 scene classes | 1,232 | Google Earth scenes (Zhao et al. 2016, CAS); not WHU-RS19 / SIRI-WHU / RSSCN7 (Wuhan) | DS |
| 31 | cerrado_scenes | brazil_ufmg_scenes | HF `jonathan-roberts1/Brazilian_Cerrado-Savanna_Scenes`, `default`, `train` | `label` -> 4 vegetation types | 1,311 | RapidEye (UFMG). Brazilian_Coffee_Scenes is the same lab (same family, do not add) | DS |
| 32 | rsi_cb256 | csu_rsi_cb | HF `jonathan-roberts1/RSI-CB256`, `default`, `train` | `label_1` (coarse) -> 7; the 35-class `label_2` is too fine | 24,747 | Central South Univ. crowd-sourced benchmark; CLRS is the same lab (has 25 classes, not used) | DS |
| 33 | airbus_wind_turbines | airbus_turbines | HF `jonathan-roberts1/Airbus-Wind-Turbines-Patches`, `default`, `train` | `label` -> 2 (turbine, no turbine) | 71,504 | Airbus SPOT patches | DS |
| 34 | ships_in_satellite | planet_ships | HF `jonathan-roberts1/Ships-In-Satellite-Imagery`, `default`, `train` | `label` -> 2 (whole ship, no ship) | 4,000 | Planet imagery, San Francisco Bay | DS |
| 35 | hurricane_damage | hurricane_harvey | HF `jonathan-roberts1/Satellite-Images-of-Hurricane-Damage`, `default`, `train` | `label` -> 2 (flooded/damaged, undamaged buildings) | 10,000 | Hurricane Harvey imagery (Cao & Choe) | DS |
| 36 | domainnet_domain | domainnet | HF `wltjr1007/DomainNet`, `default`, `test` (176,743) | `domain` -> 6 (clipart, infograph, painting, quickdraw, real, sketch) | 586,575 | **[DOUBT]** Not PACS (different images, Peng et al. 2019). But the label is "how it is drawn", close to the banned "style"; PACS was in test 8, so domain labels may be allowed. Real photos partly from Flickr, not ImageNet | DS |
| 37 | office_home_domain | office_home | HF `flwrlabs/office-home`, `default`, `train` | `domain` -> 4 (Art 2,427 / Clipart 4,365 / Product 4,439 / Real World 4,357) | 15,588 | **[DOUBT]** same "domain vs style" question as #36. Office-Home (Venkateswara 2017) is NOT Office-31/Office-Caltech | DS, ST |
| 38 | rice_grain_variety | agml_rice_grain | HF `Project-AgML/rice_grain_variety_classification`, cfg `raw` (NOT `augmented`), `train` | `label` -> 20 Bangladeshi rice varieties | 4,730 | **[DOUBT]** Images of grains, a different source from the excluded UCI `rice` (Koklu, 2 Turkish varieties, measured features). Only the topic (rice varieties) matches. Drop it if "same topic" counts | DS |

Image notes: 10 aerial/satellite rows (#26-35) and 13 agriculture rows (#14-25, #38) in separate families.
If test 9 should not be aerial- or crop-heavy, cap those kinds before the split (decide before running `split.py`).

---

## Text (sentence embeddings; English unless noted)

| # | name | family | route | label -> groups (+ filter) | size | why not related to an exclusion | verified |
|---|---|---|---|---|---|---|---|
| 1 | twitter_financial_topic | twitter_fin_topic | HF `zeroshot/twitter-financial-news-topic`, `default`, `train`+`validation` | `label` (int 0-19; names in the card: Analyst Update, Fed/Central Banks, M&A, ...) -> 20 | 21,107 | finance-news tweets; not cardiffnlp tweet_topic | DS, ST |
| 2 | student_question_subject | student_questions | HF `SetFit/student-question-categories`, `default`, `train` | `label_text` -> 4 (Physics 36,819 / Chemistry 36,245 / Maths 31,878 / Biology 12,577) | 117,519 | student exam questions; not TREC / Yahoo / StackExchange | DS, ST |
| 3 | clothing_review_department | womens_clothing | HF `saattrupdan/womens-clothing-ecommerce-reviews`, `default`, `train` | `department_name` -> drop `Trend` (112) -> 5 (Tops, Dresses, Bottoms, Intimate, Jackets); text = `review_text` | 20,529 | label is the product type, NOT the rating; not Amazon reviews | DS, ST |
| 4 | cfpb_complaint_product | cfpb | HF `milesbutler/consumer_complaints`, `default`, `train` | `Product` -> keep groups >= 5,000 = 9 (Debt collection, Credit reporting [new name], Mortgage, Credit reporting [old name], Credit card, Student loan, Bank account, Credit card or prepaid card, Consumer Loan); text = `Consumer Complaint` (no nulls) | ~197,000 | US CFPB complaint narratives. Note: CFPB renamed products in 2017, so 2 pairs overlap in meaning (keep as given or merge; decide before split) | DS, ST |
| 5 | mmlu_pro_category | mmlu | HF `TIGER-Lab/MMLU-Pro`, `default`, `test` | `category` -> 14 (math 1,351 ... history 381) | 12,032 | exam questions; family `mmlu` (MMLU-Pro includes MMLU questions; never use cais/mmlu on the other side) | DS, ST |
| 6 | competition_math_type | hendrycks_math | HF `qwedsacf/competition_math`, `default`, `train` | `type` -> 7 (Algebra ... Counting & Probability) | 12,500 | MATH competition problems; text = `problem` | DS, ST |
| 7 | medmcqa_subject | medmcqa | HF `openlifescienceai/medmcqa`, `default`, `train` | `subject_name` -> drop `Unknown` -> 20 (Medicine ... Skin, all >= 1,771) | 179,777 | Indian medical entrance questions; not PubMed, not medical_abstracts | DS, ST |
| 8 | rosetta_code_language | rosetta_code | HF `christopher/rosetta-code`, `default`, `train` | `language_name` -> keep exactly these 10: Python 1,139 / Java 1,004 / C 1,024 / Go 1,172 / Haskell 1,021 / Kotlin 1,017 / Perl 1,147 / Julia 1,179 / Raku 1,168 / Ruby 990; text = `code` | 10,861 | program source code; code_search_net (test 8) is GitHub functions in 6 languages, a different source | DS, counts via /filter |
| 9 | drug_review_condition | drugs_com | HF `lewtun/drug-reviews`, `default`, `train` | `condition` -> keep exactly these 10: Birth Control 28,788 / Depression 9,069 / Anxiety 5,904 / Acne 5,588 / Bipolar Disorde[r] 4,224 / Insomnia 3,673 / Obesity 3,568 / ADHD 3,383 / Diabetes, Type 2 2,554 / High Blood Pressure 2,321 (spelling as in the data); text = `review` | 69,072 | UCI Drugs.com reviews; label is the disease the drug is for, not the rating | DS, counts via /filter |
| 10 | humaid_category | humaid | HF `QCRI/HumAID-all`, `default`, `train` | `class_label` -> keep >= 1,000 -> 9 (rescue/donation, infrastructure damage, injured/dead, displaced, caution, ...) | 53,281 | disaster tweets (QCRI). `QCRI/HumAID-event-type` is the same tweets (same family) | DS, ST |
| 11 | atis_intent | atis | HF `tuetschek/atis`, `default`, `train`+`test` | `intent` -> keep >= 100 -> 5 (flight 3,666 / airfare 423 / ground_service 255 / airline 157 / abbreviation 147) | about 5,500 | flight-booking queries; not SNIPS / MASSIVE / SLURP / CLINC. Very unbalanced (flight 79%) | DS, ST |
| 12 | biorxiv_subject | openrxiv | HF `mteb/biorxiv-clustering-p2p`, `default`, `test` | `labels` -> keep >= 1,000 -> 17 subject areas | about 51,000 | bioRxiv title+abstract; not arXiv (arxiv11 excluded), not PubMed | DS, ST |
| 13 | medrxiv_subject | openrxiv | HF `mteb/medrxiv-clustering-p2p`, `default`, `test` | `labels` (51) -> keep >= 400 -> 9 (infectious diseases, epidemiology, public health, genetic medicine, neurology, psychiatry, health informatics, oncology, cardiovascular) | about 12,000 | medRxiv; same preprint platform as #12, so ONE family | DS, ST |
| 14 | medquad_question_type | medquad | HF `lavita/MedQuAD`, `default`, `train` | `question_type` (39) -> keep >= 1,200 -> 15 (information, symptoms, treatment, causes, outlook, exams and tests, ...) ; text = `question` | about 35,000 | NIH consumer-health Q&A. `keivalya/MedQuad-MedicalQnADataset` is the same corpus (same family). Questions are templated ("What are the symptoms of X?") | DS, ST |
| 15 | wine_variety | wine_enthusiast | HF `spawn99/wine-reviews`, `default`, `train` | `variety` -> top 10 (Pinot Noir 19,317 ... Zinfandel 4,572); text = `description` | about 107,000 | WineEnthusiast tasting notes; label = grape/blend type, not the points. Unrelated to UCI `wine` (chemistry). The same reviews are on OpenML as text sets 41275/42074 (not tables) | DS, ST |
| 16 | play_store_genre | gp_apps | HF `Jl-wei/gp-app-description`, `default`, `train` | `genreId` (32) -> keep >= 20,000 -> 13 (EDUCATION ... FINANCE); text = `description` | about 450,000 | Google Play app descriptions | DS, ST |
| 17 | scienceqa_topic | scienceqa | HF `derek-thomas/ScienceQA`, `default`, `train` | `topic` (26) -> keep >= 400 -> 11 (biology, physics, geography, writing-strategies, ..., economics); text = `question` (+`hint`) | about 11,000 | grade-school science/language questions; some need an image (use the text only) | DS, ST |
| 18 | qanta_category | qanta | HF `community-datasets/qanta`, cfg `mode=full,char_skip=25`, split `guesstrain` | `category` -> keep >= 2,000 -> 10 (Literature, History, Science, Fine Arts, Social Science, Mythology, Trash [= pop culture], Geography, Philosophy, Religion) | about 96,000 | quiz-bowl questions; not TREC | DS, ST |
| 19 | mathqa_category | mathqa | HF `regisss/math_qa`, `default`, `train` | `category` -> 6 (general, physics, gain, geometry, other, probability 450) | 29,837 | MathQA word problems (built from AQuA-RAT); separate source from #6 | DS, ST |
| 20 | headqa_category | headqa | HF `EleutherAI/headqa`, cfg `en`, splits `train`+`validation`+`test` | `category` -> 6 (pharmacology, chemistry, medicine, psychology, biology, nursing) | 6,765 | Spanish health-exam questions (English version) | DS, ST |
| 21 | guardian_section | guardian | HF `jeferal/the_guardian_news`, `default`, `train`+`test` | `section` -> 10, about 1,040 each in train | 14,813 | Guardian articles; not BBC / HuffPost / Reuters / okite97 | DS, ST |
| 22 | cnn_news_category | cnn | HF `AyoubChLin/CNN_News_Articles_2011-2022`, `default`, `train` | `label` -> 6 (news 15,322 / sport 13,240 / politics / business / health 462 / entertainment 345) | 32,218 | CNN 2011-2022; AG News is 2004-05 aggregator text | DS, ST |
| 23 | hm_product_group | hm_products | HF `Qdrant/hm_ecommerce_products`, `default`, `train` | `product_group_name` -> keep >= 1,000 -> 9 (upper body, lower body, full body, accessories, underwear, shoes, swimwear, socks & tights, nightwear); text = `detail_desc` ONLY (`text_to_embed` contains the label) | about 104,000 | H&M catalogue text; fashion-product-images (test 8) is Myntra images | DS, ST |
| 24 | djinni_job_category | djinni | HF `lang-uk/recruitment-dataset-job-descriptions-english`, `default`, `train` | `Primary Keyword` -> keep >= 4,000 and drop `Other` -> 15 (JavaScript, Java, DevOps, .NET, QA Automation, Marketing, QA, Node.js, PHP, Python, Project Manager, HR, Design, Sales); text = `Long Description` | about 100,000 | Djinni (Ukraine) job ads in English | DS, ST |
| 25 | news_aggregator_uci | uci_news_aggregator | UCI 359 `https://archive.ics.uci.edu/static/public/359/news+aggregator.zip` | `CATEGORY` -> 4 (business, science/tech, entertainment, health); text = headline | 422,937 | 2014 news headlines (Gasparetti); AG News is a different 2004-05 corpus | HEAD |
| 26 | nsf_directorate | nsf_awards | HF `davidheineman/nsf-awards`, `default`, `train` | `dir_abbr` -> keep these 8 directorates: MPS 108,866 / GEO 72,862 / BIO 70,973 / ENG 69,503 / CSE 67,679 / EDU 48,246 / SBE 41,916 / TIP 19,914 (drop O/D = Office of the Director, a mixed bag, and tiny codes); text = `awd_abstract_narration` | 499,959 | NSF award abstracts; not arXiv / PubMed / WOS | DS, counts via /filter |
| 27 | nordic_langid | nordic_langid | HF `strombergnlp/nordic_langid`, cfg `10k`, `train` | `language` -> 6 (da, sv, nb, nn, fo, is) | 56,985 | **[DOUBT]** not English (the embedders are English models). Wikipedia sentences; not papluca (which is Amazon reviews/XNLI/STSb). `mteb/NordicLangClassification` is the same data | DS |
| 28 | south_african_langid | sa_langid | HF `mteb/SouthAfricanLangClassification`, `default`, `train` | `label` (int) -> 11 languages (afr, eng, nbl, nso, sot, ssw, tsn, tso, ven, xho, zul) | 33,000 | **[DOUBT]** non-English, as #27. NCHLT text (source `mlexplorer008/south_african_language_identification`); not papluca | DS, ST |

---

## Numeric tables (>= 300 rows, numeric features)

| # | name | family | route | label -> groups (+ filter) | size | why not related to an exclusion | verified |
|---|---|---|---|---|---|---|---|
| 1 | gas_home_activity | ucsd_gas_sensors | UCI 362 `https://archive.ics.uci.edu/static/public/362/gas+sensors+for+home+activity+monitoring.zip` | stimulus -> 3 (background, wine, banana); rows = sensor samples (8 MOX + temperature + humidity) | 919,438 rows | home gas-sensor recordings (Huerta/Fonollosa). Same lab as gas-drift (OpenML 1476) and twin-gas (UCI 361): family `ucsd_gas_sensors`, add only this one | HEAD, OML: not on OpenML |
| 2 | mhealth_activity | mhealth | UCI 319 `https://archive.ics.uci.edu/static/public/319/mhealth+dataset.zip` | activity 1-12 (drop 0 = null) -> 12 | about 340,000 labelled samples, 23 channels | Univ. Granada body sensors; not UCI HAR, WISDM or daily_sports | HEAD, OML: none |
| 3 | pamap2_activity | pamap2 | UCI 231 `https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip` | activityID -> the 12 protocol activities (drop 0 = transient) | 3,850,505 samples, 52 channels | DFKI IMU recordings; separate lab | HEAD, OML: none |
| 4 | arem_activity | arem | UCI 366 `https://archive.ics.uci.edu/static/public/366/activity+recognition+system+based+on+multisensor+data+fusion+arem.zip` | activity folder -> 7 (bending1, bending2, cycling, lying, sitting, standing, walking) | 42,240 rows, 6 RSS features | ISTI-CNR radio-signal-strength features | HEAD, OML: none |
| 5 | elderly_rfid_activity | adelaide_rfid | UCI 427 `https://archive.ics.uci.edu/static/public/427/activity+recognition+with+healthy+older+people+using+a+batteryless+wearable+sensor.zip` | activity -> 4 (sit on bed, sit on chair, lying, ambulating) | 75,128 rows, 9 features | Adelaide RFID sensor study | HEAD, OML: none |
| 6 | person_localization | jsi_localization | UCI 196 `https://archive.ics.uci.edu/static/public/196/localization+data+for+person+activity.zip` | activity -> 11 (keep groups >= 1,000 if any are tiny) | 164,860 rows; x,y,z + tag id | JSI Slovenia tag positions. Only 3 real numeric features | HEAD, OML: none |
| 7 | mocap_hand_postures | mocap_hand | UCI 405 `https://archive.ics.uci.edu/static/public/405/motion+capture+hand+postures.zip` | Class -> 5 hand postures | 78,095 rows, 36 marker coordinates (with missing values) | Vicon glove markers | HEAD, **OML 42997** |
| 8 | crowdsourced_landcover | crowdsourced_mapping | UCI 400 `https://archive.ics.uci.edu/static/public/400/crowdsourced+mapping.zip` | class -> 6 (impervious, farm, forest, grass, orchard, water) | 10,546 rows, 28 NDVI features | Landsat NDVI time series (Johnson & Iizuka); not crop_mapping (UCI 525), urban_land_cover (UCI 295) or forest_type | HEAD, OML: none |
| 9 | fan_accelerometer | fan_accel | UCI 846 `https://archive.ics.uci.edu/static/public/846/accelerometer.zip` | `wconfid` -> 3 fan-weight configurations | 153,000 rows, x/y/z (+ pctid) | cooler-fan vibration (Brazil, 2023); device state, not human activity. Few features | HEAD, OML: none |
| 10 | uji_indoor_building | ujiindoorloc | UCI 310 `https://archive.ics.uci.edu/static/public/310/ujiindoorloc.zip` | `BUILDINGID` -> 3 (or BUILDINGID x FLOOR -> 13) | 21,048 rows, 520 WiFi RSSI | Universitat Jaume I; not wireless_indoor (UCI 422, 7 signals, 4 rooms). OpenML has only the regression versions 46293/46294 | HEAD, OML: regression only |
| 11 | spoken_arabic_digit | arabic_digit | UCI 195 `https://archive.ics.uci.edu/static/public/195/spoken+arabic+digit.zip` (or aeon `SpokenArabicDigits.zip`) | digit -> 10 (one row per utterance after averaging the 13 MFCC frames; the raw file is frame-level) | 8,800 utterances | Arabic speech MFCCs; not ISOLET (English letters) | HEAD, **OML 1503** (frame-level) |
| 12 | character_trajectories | char_trajectories | UCI 175 `https://archive.ics.uci.edu/static/public/175/character+trajectories.zip` (or aeon `CharacterTrajectories.zip`) | character -> 20 letters (resample each pen trajectory to a fixed length) | 2,858 | pen-tip velocity sequences (Williams, Edinburgh); not pendigits/optdigits/libras | HEAD, OML: none |
| 13 | htru2_pulsars | htru2 | UCI 372 `https://archive.ics.uci.edu/static/public/372/htru2.zip` | class -> 2 (pulsar, RFI/noise) | 17,898 rows, 8 features | pulsar candidates (Lyon et al.); not SDSS | HEAD, **OML 45558** |
| 14 | emg_gestures | emg_lobov | UCI 481 `https://archive.ics.uci.edu/static/public/481/emg+data+for+gestures.zip` | class 1-6 (drop 0 = unmarked; 7 is rare) -> 6 | about 4M raw samples, 8 EMG channels | MYO armband (Lobov et al.) | HEAD, OML: none |
| 15 | hydraulic_cooler | hydraulic_zema | UCI 447 `https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip` | cooler condition -> 3 (3%, 20%, 100% efficiency) | 2,205 cycles, 43,680 raw values (17 sensors) | **[DOUBT]** ZeMA test rig. The label is the state of a part (ordinal), not a kind of thing. Very wide | HEAD, OML: none |
| 16 | hhar_activity | hhar | UCI 344 `https://archive.ics.uci.edu/static/public/344/heterogeneity+activity+recognition.zip` | gt -> 6 (bike, sit, stand, walk, stairs up, stairs down; drop null) | 43.9M raw samples (take one phone file) | Aarhus HHAR; separate from UCI HAR / WISDM | HEAD, OML: none |
| 17 | nbaiot_traffic | nbaiot | UCI 442 `https://archive.ics.uci.edu/static/public/442/detection+of+iot+botnet+attacks+n+baiot.zip` | for ONE device: traffic type -> 11 (benign + 5 gafgyt + 5 mirai) | about 1M rows per device, 115 features | IoT network statistics (Meidan et al.); not rt_iot (RT-IoT2022) | HEAD, OML: none |
| 18 | ucr_electric_devices | uk_household_power | aeon `https://www.timeseriesclassification.com/aeon-toolkit/ElectricDevices.zip` | class -> 7 appliance types | 16,637 series x 96 | UK household electricity study. Refrigeration/LargeKitchen/SmallKitchen/ScreenType are the same study (same family, do not add) | HEAD (zip, 5.3 MB), OML: none |
| 19 | ucr_starlight | starlight | aeon `.../StarLightCurves.zip` | class -> 3 (Cepheid, eclipsing binary, RR Lyrae) | 9,236 x 1,024 | star brightness curves; not SDSS spectra | HEAD, OML: none |
| 20 | ucr_ecg5000 | bidmc_ecg | aeon `.../ECG5000.zip` | class -> 5 heartbeat types; keep classes with >= 100 (from the UCR description, not re-counted: 3 classes, 2,919 / 1,767 / 194) | 5,000 x 140 | BIDMC congestive-heart-failure ECG beats | HEAD, **OML 44793/44794** (uploaded as forecasting) |
| 21 | ucr_insect_wingbeat | ucr_keogh_lab | aeon `.../InsectWingbeatSound.zip` | class -> 11 (insect species x sex) | 2,200 x 256 | Keogh lab (UC Riverside) wingbeat recordings | HEAD, OML: none |
| 22 | ucr_mixed_shapes | ucr_keogh_lab | aeon `.../MixedShapesRegularTrain.zip` | class -> 5 shape types | 2,925 x 1,024 | Keogh lab outline series; SAME family as #21 and #24 | HEAD, OML: none |
| 23 | ucr_swedish_leaf | swedish_leaf | aeon `.../SwedishLeaf.zip` | class -> 15 tree species | 1,125 x 128 | leaf outlines (Soderkvist, Linkoping); not UCI leaf / 100-plant-leaves | HEAD, OML: none |
| 24 | ucr_symbols | ucr_keogh_lab | aeon `.../Symbols.zip` | class -> 6 drawn symbols | 1,020 x 398 | Keogh lab; same family as #21-22 | HEAD, OML: none |
| 25 | ucr_uwave_gestures | uwave | aeon `.../UWaveGestureLibraryAll.zip` | class -> 8 gestures | 4,478 x 945 | Wii-remote accelerometer gestures (Liu et al., Rice) | HEAD, OML: none |
| 26 | ucr_medical_images | ucr_medical_images | aeon `.../MedicalImages.zip` | class -> 10 body regions | 1,141 x 99 | histograms of X-ray images; not MedMNIST | HEAD, OML: none |
| 27 | ucr_strawberry | ifr_spectra | aeon `.../Strawberry.zip` | class -> 2 (strawberry vs other fruit puree, FTIR spectra) | 983 x 235 | **[DOUBT]** only 983 items and 2 groups (meets the rules, but small) | HEAD, OML: none |
| 28 | cardiotocography | ctg | UCI 193 `https://archive.ics.uci.edu/static/public/193/cardiotocography.zip` | CLASS -> 10 FHR pattern classes | 2,126 rows, 21 features | **[DOUBT]** on OpenML (staple): **OML 1466** (10 classes) / 1560 (3 classes). Listed only as a reserve | HEAD, OML 1466 |

Table notes:
- Rows #2-#5, #14, #16 are human-activity tables from 6 different labs (6 families). Raw-sample rows (one row per time
  step) are what these files contain; say before the split whether to window them or use rows as is.
- #18-#27 are univariate time series used as fixed-length numeric vectors (UCR/aeon archive; each set has its own source).
- Not listed because they are OpenML staples (ids for reference): gas-drift 1476, steel-plates-fault 40982,
  wall-robot-navigation 1497, page-blocks 30, GesturePhaseSegmentation 4538, cnae-9 1468, wine-quality 40498/40691.

---

## Rejected (and why)
- **Project-AgML/plant_village_classification, dpdl-benchmark/plant_village** (PlantVillage): 38-39 classes and no coarse
  column (the crop name is only a prefix inside the class name). It is the parent of image #25 (same family).
- **dpdl-benchmark/cassava, Engineer101 cassava**: Makerere AI Lab, the same lab as the excluded `beans` (iBean).
  `Project-AgML/bean_disease_uganda` is iBean itself: excluded.
- **jonathan-roberts1/Million-AID, jonathan-roberts1/GID**: Wuhan Univ. (Gui-Song Xia's group), the lab behind the excluded
  WHU-RS19 (and AID). Same lab as an exclusion, so rejected to be safe.
- **jonathan-roberts1 SAT-4, Brazilian_Coffee_Scenes, CLRS, RSD46-WHU, PatternNet, NWPU-RESISC45, Optimal-31, UC Merced,
  EuroSAT, WHU-RS19, SIRI-WHU, RSSCN7**: SAT-4 and Coffee repeat families already listed (SAT-6, Cerrado); the others have
  more than 20 classes and no coarse column, or are excluded. SATIN and MultiScene: script-only / multi-label.
- **dpdl-benchmark/colorectal_histology**: this is Kather 2016 (excluded `kather2016`). **1aurent/NCT-CRC-HE**: pathmnist's
  source. **1aurent/LC25000**: excluded. **1aurent/BACH**: only 370 images.
- **dpdl-benchmark/cats_vs_dogs_pml, Bingsu/Cat_and_Dog**: same Asirra photos as image #1 (one family is enough).
- **andrewsunanda/fast_food_image_classification** (10 classes, 3,000): web-scraped food photos with 5 classes that are also
  in Food-101 (pizza, hot dog, donuts, fries, ...); overlap with the excluded food101 cannot be ruled out.
- **wltjr1007/DomainNet `label`, flwrlabs/office-home `label`, vumin001/sports-classification, dronefreak/Stanford40-Actions,
  dronefreak/NHM-British-Carabids, dronefreak/Santa-Barbara-Basin-Foraminifera, dpdl omniglot / quickdraw / SUN / places365**:
  more than 20 classes with no usable coarse column (places365-mini has unnamed labels; Places/SUN are scene sets close to
  scene15/intel_scenes).
- **Voxel51/FGVC-Aircraft, NMFS-OSI coral bleaching, dronefreak/Wood-Surface-Defects, Project-AgML/Sen2_LULC**: no class
  label in the parquet. **project-oceania/whoi-plankton**: gated. **Euniceyeee/kidney-ct-abnormality,
  leonelgv/pollinator-insects, Matthijs/snacks, 1aurent/Human-Embryo-Timelapse, jonathan-roberts1/SATIN**: script-only or
  broken. **hirundo-io/BreaKHis-original, Project-AgML/iNatAg-mini, jchoi0406/MINDNews**: parquet conversion failed.
  **rjaditya/sipakmed-dataset**: no label column. **ImtiazulIslam fabric defects**: text only.
- **Project-AgML/coffee_bean_quality_classification**: grades, and only 464 images. **Project-AgML/crop_weeds_greece**: 508
  images (borderline). **Hakureirm/bird-species-10k**: thousands of species, images given as strings.
- **dronefreak/BDD100K-Weather-Classification**: same images as image #11, and weather is a condition, not a thing.
- **COVID-19 radiography, chest X-ray, OCT, breast ultrasound, HAM10000/ISIC, Kvasir, brain tumour sets**: excluded sources
  (MedMNIST / test 8). Not searched further.
- **allenai/scirepeval `drsm`** (5 classes, 8,813): PubMed abstracts, the same source as the excluded pubmed_rct and
  medical_abstracts.
- **TIGER-Lab/MMLU-Pro `src`, cais/mmlu `subject`**: 57-91 classes; MMLU-Pro `category` (text #5) is used instead.
- **keivalya/MedQuad-MedicalQnADataset**: subset of lavita/MedQuAD (text #14). **lavita/MedQuAD `document_source`**: the
  label is the website it came from.
- **QCRI/HumAID-event-type, QCRI/CrisisBench**: same tweets as text #10.
- **shivam9980/Inshorts-english**: label is a list (multi-label). **Eitanli/cuisine_type**: multi-cuisine strings.
  **allenai/scirepeval `fos`**: multi-label. **NLBSE code comments**: multi-label. **finnmok/congressional_bills**: 1,145 rows
  and mostly an environment flag.
- **MartinThoma/wili_2018** (235 languages, no coarse column), **mteb/IndicLangClassification** (22 languages),
  **mteb/LanguageClassification** (= papluca, test 8).
- **heegyu/news-category-dataset** (HuffPost), **SetFit/bbc-news**, **ccdv arXiv / patent**, **mteb arxiv / reddit /
  stackexchange / twentynewsgroups clustering**, **mteb/PatentClassification**, **mteb/BigPatent**: excluded sources.
- **CFPB/consumer-finance-complaints, allenai/math_qa, dvilares/head_qa, McAuley-Lab/Amazon-Reviews-2023**: script-only
  (the parquet mirrors used above replace the first three).
- **spawn99/wine-reviews `country`**: country is where it was made, weaker than the variety (#15 uses variety).
- **tuetschek/atis** is kept (#11) but is the weakest text set (79% one class).
- **UCI 361 twin gas sensors, UCI 224 gas drift (OML 1476)**: same lab as table #1 (one family).
- **UCI 364 smartphone HAR for AAL**: same smartphone feature recipe as the excluded UCI HAR, so not clearly separate.
- **UCI 287 single chest accelerometer**: static zip returns 404.
- **UCI 526 BitcoinHeist** (OML 42553): 29 ransomware families (too many, and mostly "white").
- **aeon LSST**: PLAsTiCC light curves are simulated, not real. **aeon InsectWingbeat** (multivariate): same recordings as
  table #21. **aeon FreezerRegularTrain**: label is where the freezer stood. **aeon Refrigeration/LargeKitchen/SmallKitchen/
  ScreenType**: same study as table #18.
- **Koklu lab tables (Pistachio, Pumpkin seeds, Date fruit, Grapevine leaves, Rice image set)**: same lab as the excluded
  rice, raisin and dry_bean.
- **Palmer penguins**: OpenML 42585 (TabClustPFN). **Vertebral column**: OpenML 1523 (TabClustPFN). **Wine quality**: name
  family of the excluded `wine`, and on OpenML.

## Notes
- Counts marked "via /filter" came from `datasets-server /filter?where="col"='value'` (num_rows_total), 2026-12-21.
- Filters are fixed here, before the split. "keep >= N" means the label values are fixed by the counts quoted in the row.
- Labelled split sizes are what the files hold; `finish` caps every set at 20,000 items.
