# Test 8: deviations (recorded before any model or baseline runs on test-8 data)

1. **Tables dropped by the leak check (frozen rule):** dry_bean, sensorless_drive, codon_usage, anuran_species,
   crop_mapping, daily_sports. Reserves used in the frozen order: wireless_indoor, hcv, libras; wisdm failed (its ARFF
   route was never implemented), so crop_mapping and daily_sports have no replacement. The rule was followed as
   written. It is almost certainly too strict: on random tables of the same shapes it flags 36 of 200 pool tables
   (RESEARCH_LOG Dec 21 ~14:00); a fixed check (realpool/leak_check.py check_table) is used from test 9 on.
   Tables in test 8: pavia_university, urban_land_cover, wireless_indoor, hcv, libras (5 of the planned 8).
2. **urban_land_cover** first failed on a bug in prep8.py (it read a macOS "__MACOSX/._*.csv" metadata file as
   data); fixed and rebuilt before any model ran; it passes the leak check (0 hits).
3. **Image preparation was run four times for infrastructure failures, none counted as "unobtainable":** (a) the
   30 GB disk filled with Hugging Face caches (CLIP weights could not download); (b) pip upgraded PyTorch past the
   box's CUDA and CLIP crashed; (c) the matching torchvision was missing; (d) decoding every full-size photo at once ran
   out of memory (now one batch at a time). Each time the image list was restarted from its start with the same
   reserve order; the failed attempts burned no reserve.
4. **TabClustPFN added as a secondary method** (no hypothesis, no claim), auto K exactly as tests 4-7, so test 8
   also compares against the newest pretrained clustering model; decided before any model ran.
5. **trashnet** looked doubled (5,054 rows vs 2,527 in the original) but only 6 rows were byte-identical; the
   frozen rule removes exact duplicates only, so 5,048 images remain.
6. **Synthetic shapes:** seeds 8000-8043; seeds 8001, 8017, 8025, 8033 had one group and were skipped by the rule.
7. **Images, sources:** dermamnist and organamnist could not be obtained: Zenodo answers 403 Forbidden to every file
   download (from the box and from the Mac; its record API answers). Replaced by the first two image reserves in the
   frozen order, **rsscn7** and **siri_whu** (both aerial scenes, like whu_rs19; the order was followed, not chosen).
   **kvasir_v2** first failed on our side: the server sends an incomplete certificate chain, then a download ended
   159 bytes short. Fixed without dropping verification (the issuer's intermediate certificate, from the address in
   the server's own certificate, added to the trust store; download resumed; exact size 2,489,312,085 bytes; zip
   opens with 8,009 members), so kvasir_v2 is in and no reserve replaces it. pacs_art_cartoon was built while kvasir
   was failing and is not used (final8/unused/).
8. **Final data (frozen in FROZEN_SHA256.txt, 69 files):** 29 real sets (14 image, 10 text, 5 table; 4-20 groups)
   and 40 synthetic shapes. Exact duplicates removed: trashnet 6, kvasir_v2 12, brain_tumor_mri 187, urban_land_cover 1
   row, plus text duplicates (logs: prep_log.txt, prep_image_log.txt, prep_kvasir_log.txt).
