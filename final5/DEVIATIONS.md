# Test 5: deviations from DATASETS.md (written before any model or baseline has run on test-5 data)

1. **Code fixes in the data preparation (same sources, same rules).** The first prep run built newsgroups20, reddit,
   stackexchange, isolet, rice and synth5000-5008, and failed on: the five image sets (too many open image files: images
   are now opened one CLIP batch at a time), kumar2014 (an R package missing from the environment) and the synthetic
   set after 9 (a generator module not uploaded). The failed sets are rebuilt on a second box with the fixes; all 40
   synthetic sets are regenerated there from their fixed seeds, so they come from one run.
