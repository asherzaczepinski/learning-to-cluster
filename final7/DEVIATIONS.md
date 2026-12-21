# Test 7: deviations from DATASETS.md (written before any model or baseline has run on test-7 data)

1. **turkish_music dropped (leak-check rule).** The leak check against the training pool flagged it: 15 of its 16
   precise columns match columns of pool table 734 (ailerons). This is most likely chance (both tables hold many
   short 3-decimal values), but the rule fixed in DATASETS.md is "a table the check flags is dropped", so it is
   dropped. Test 7 has **14 real datasets**: 5 image, 5 text, 4 tables.
2. **Synthetic shapes rebuilt (same code, same seeds).** On the data box the shape generator failed to import
   (zoom/multiscale.py was not uploaded; only synth7000 was written). All 40 sets (seeds 7000-7039) were rebuilt by
   the same `prep7.py synthetic` call on the Mac (plain NumPy sampling, no model involved).
3. **tweet_topic deduplicated.** "All splits" of cardiffnlp/tweet_topic_single overlap (e.g. train_all repeats the
   other training splits; loaded from the repository's Parquet conversion because its loading script is no longer
   supported), so the 20,000-row subset held only 6,908 distinct tweets, most of them 2-3 times. Repeated rows
   (identical embeddings) are removed, keeping the first copy, and the features are z-scored again
   (dedup_tweet_topic.py). No repeated row had conflicting labels. 6,908 points, 6 groups. The other datasets keep
   their natural duplicates (under 0.5% of rows: emotion 49, imdb 60, pubmed_rct 87, tf_flowers 3).

Everything else as DATASETS.md. Built sizes: kmnist 10,000 (10 groups), tf_flowers 3,670 (5), rock_paper_scissors
2,892 (3), horses_humans 1,283 (2), beans 1,295 (3), emotion 20,000 (6), imdb 20,000 (2), pubmed_rct 20,000 (5),
arxiv11 2,500 (11), tweet_topic 6,908 (6), land_mines 338 (5), room_occupancy 10,129 (4), forest_fires_dz 243 (2),
rt_iot 20,000 (12); 40 synthetic shape sets of 2,000 points.
