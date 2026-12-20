# Test 4: deviations from DATASETS.md (written before any model or baseline has run on test-4 data)

1. **EuroSAT from a mirror.** zenodo record 7711810 returned HTTP 403 to every download route on Dec 20 (three URL
   forms tried, see prep_rerun_log.txt). Per the rule for unobtainable data we use the same EuroSAT RGB images
   (27,000, 10 classes) from the Hugging Face mirror blanchon/EuroSAT_RGB; the frozen subset rule (20,000, rng 4) and
   the CLIP pipeline are unchanged.
2. **Short-text route fixed (code bug, same source).** In rashadulrakib/short-text-clustering-enhancement the
   StackOverflow and SearchSnippets data are folders, not files; prep.py first looked for files and failed. Fixed to
   read data/<folder>/<folder>_true_text (label TAB text), the full labelled set (20,000 and 12,340 items).
3. **Digit tables dropped (leak).** pendigits, optdigits and USPS are in the OpenML training pool (realpool/cache:
   32 pendigits, 28 optdigits, 41082 USPS). Models fine-tuned with real puzzles from that pool (ckpt_adapt, ckpt_real,
   and ckpt_ab_control, which continued from ckpt_adapt with ~15% real puzzles) have trained on them;
   ckpt_ab_control is a member of the second test's ensemble. To keep every compared method on unseen data, the
   whole digit family is removed. Test 4 has **19 datasets in 4 kinds**: cytometry (3), scRNA-seq (5), image
   embeddings (6), text embeddings (5). The npz files stay on disk but are excluded from every analysis.
   No other pool dataset name matches a test-4 source (name scan of all 618 pool datasets, Dec 20).
4. Note: levine13_allcells shows the same 24 groups as the gated set (the unassigned cells of Levine_13dim carry a
   population label that finish() reads as one of the 24); it is a secondary analysis only.
5. **TabClustPFN in its own process (bug fix, written before any test result).** The smoke run on two DEV datasets
   crashed before touching test data: proto/model.py shadows TabClustPFN's `model` package when both are on the path.
   As in test 2 (baselines/run_baselines.py runs in its own process), TabClustPFN now runs in a separate process on
   exactly the same samples (run4.py tabclust); no method or setting changed.
