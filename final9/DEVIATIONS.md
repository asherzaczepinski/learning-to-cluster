# Test 9: deviations (recorded after data preparation and BEFORE any model or baseline runs on test-9 data)

1. **Tables, by the frozen rules.** htru2_pulsars was dropped by the fixed leak check: it is OpenML 45558
   ("Pulsar-Dataset-HTRU2"), which is in the training pool (identical rows). ucr_uwave_gestures and ucr_ecg5000 could
   not be downloaded: timeseriesclassification.com answered 403 Forbidden to the box (unobtainable). Reserves in the
   frozen order replaced them.
2. **gas_home_activity failed on OUR side** (the loader missed that the readings sit in a zip inside the UCI zip).
   As in test 8, our bugs burn no reserve: the loader was fixed (prep9.py) and the set rebuilt before any model ran
   (rescue9.py); it takes its frozen place and the last table reserve it had displaced is moved to unused/.
3. **Images: rows with a missing or undecodable image are dropped** (the same rule as empty texts, picker4/PLAN.md
   candidate decision 3), decided before any model ran and without looking at labels or scores. It rescues
   cretan_pollen (2 of 4,027 rows without an image; the loader crashed on them), ccmt_crop_pest (44 of 25,170 images
   undecodable) and, for consistency, the first image reserve cnmc_leukemia (350 of 10,661 undecodable).
4. **rvl_cdip:** the loader first downloaded all 149 files (45.7 GB) of the repository for its 15-file test split
   (about 5 h); prep9.py now loads only the parquet files of the named split when the repository stores files per
   split (same rows). The first such load did not mark the image column as images (our bug, fixed); rebuilt by
   rescue9.py.
5. **Hugging Face rate-limited the box** (HTTP 429, anonymous IP) after the restarts: seven image sets (bdd100k_scene,
   human_action_images, mh_weed16 and the four image reserves) failed within a minute. Infrastructure, not data: none
   counted as unobtainable; they were taken off the failure list and rebuilt in the frozen order with a wait-and-retry
   on 429 (logs: data/failed_before_429.txt, prep_log.txt "stage 1b").
6. **bdd100k_scene is unobtainable:** its parquet lists 70,000 rows whose images point to files that are not in the
   repository (it holds 976 test images), so every read fails ("No such file"). Data, not our side: replaced by the
   first image reserve (cnmc_leukemia).
7. **Hugging Face API still rate-limited** after the first wait: the exact parquet files of each remaining image set
   were listed from the Mac (final9/hf_files.json; the frozen split only; for cretan_pollen only its default
   dataset `data/`, not its separate raw-image folder) and the box downloaded those files directly. Same files, same rows.
8. **Final data (FROZEN_SHA256.txt, 72 data files + 2 manifests):** 32 real datasets in the frozen order, all
   2-20 groups: 6 tables (pamap2_activity, person_localization, uji_indoor_building, gas_home_activity,
   arem_activity, mocap_hand_postures), 12 text (all 12 planned), 14 images (the 13 obtainable planned sets plus
   cnmc_leukemia for bdd100k_scene). Built but NOT used (unused/, later reserves pushed out by the rescues):
   mhealth_activity, sorghum_weeds, malaria_cells, hurricane_damage. Plus 40 synthetic shape sets (seeds
   9000-9042; 9025, 9034, 9036 had one group and were skipped by the rule). Near-copy check: every image and text set
   passed (largest: competition_math_type 0.13% vs mmlu_pro_category, under the 1% rule).

## After the run (no hypothesis affected)
9. **TabClustPFN (secondary, no hypothesis) ran afterwards.** Its code was not uploaded with the run (the launcher
   skips baselines/; test9.sh only fetched its checkpoint), so its column was empty in the first analysis. Its code was
   then uploaded and it was run by final9/tab9.py on the SAME saved 800-point samples (crn_in.npz), scored exactly as
   run9.py does, and analyze re-run. H1-H5 do not involve it and did not change.
