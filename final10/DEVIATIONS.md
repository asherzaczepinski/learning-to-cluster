# Test 10: deviations (recorded after data preparation and BEFORE any model or baseline runs on test-10 data)

All three replacements follow rules fixed before any download (PREREGISTRATION.md and Amendment 2); no loader bug
had to be fixed on the box this time, and no set was rebuilt.

1. **pucrio_postures (table #4) unobtainable by its frozen route** (Amendment 2): the UCI zip holds only a 36-row
   example file. Replaced by the first table reserve, fermi_4fgl_class.
2. **cic_ids2017_attack (table #8) failed the fixed leak check** (realpool/leak_check.check_table) and was replaced by
   the next table reserve, hyrank_dioni, as the frozen rule says. Honest note: this is almost certainly a FALSE
   positive of the check, not a leak. It reported 39 "matches" with unrelated pool tables (e.g. 1 of 1 columns of
   each of 20 volcano image sets, 76 of 76 columns of mfeat-fourier), the signature of a wide table with many constant
   or near-constant columns. The rule was applied anyway (no case-by-case exceptions); the check's weakness on such
   tables is a known issue to fix before any later test.
3. **mic21_domain (image #5) over the 20 GB download limit** (Amendment 2; 70.4 GB): replaced by the first image
   reserve, jute_pest.
4. **Route notes, as written in Amendment 2:** domars16k_landforms (images stored as paths: 16,150 files fetched one
   by one; Hugging Face answered HTTP 429 on some requests, handled by waiting; all 16,150 obtained) and nffa_sem
   (16.7 GB) went through the streaming builder; its check that CLIP's input is identical passed, so it stored the
   CLIP-cropped lossless images. Malaysian_fish likewise (images as paths; 5,400 obtained).
5. **Final data (FROZEN_SHA256.txt: 40 real + 40 shape data files + 2 manifests):** 40 real datasets, all 2-20
   groups: 8 tables (hipparcos_spectral_class, mhealth_activity, harth_activity, tiselac_landcover,
   selfback_activity, botswana_hyperspectral, fermi_4fgl_class, hyrank_dioni), 16 text (all 16 planned), 16 images
   (15 planned + jute_pest). Every image and text set passed the near-copy check (largest: no_robots_category and
   opentrivia_category, 0.01% vs mmlu_pro_category; rule 1%). Every table passed the leak check except item 2. The 40
   shapes (seeds 10000-10041) match the checksums of the files built on the Mac.

## After the run (no hypothesis affected)
6. **The paper extras on development data (picker5/extras5.py) hit their 60-minute time limit** after 3 of the 5
   clue-group ablations (data clues -0.005 [-0.012, +0.001], internal indices +0.002 [-0.004, +0.007], stability
   -0.002 [-0.008, +0.003]; lines in test10_log.txt). The index-picker CV table and the last two ablations were lost
   (written only at the end). Development data only; test 10's results are complete.
7. **Exploratory ML2DAC + the rest of the extras (Dec 22 evening, one CPU box, $0.12):** cloud/ml2dac.sh first
   skipped ML2DAC because final10/data/manifest_synth.json was not uploaded (the rsync filter excluded final10/data;
   all 81 data files passed). The manifest was uploaded from the Mac and /root/after.sh reran the full checksum (OK)
   and final10/ml2dac_eval.py unchanged. Result in ML2DAC_EXPLORATORY.md (not pre-registered, decides nothing):
   ML2DAC 0.144 real / 0.382 shapes vs v5 0.308 / 0.898. extras5 completed all sections (picker5/results/extras5.md).
