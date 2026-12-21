# Test 6: deviations from DATASETS.md (written before any model or baseline has run on test-6 data)

1. **Two datasets dropped (unobtainable by the frozen route).** stoeckius: scRNAseq::StoeckiusHashingData(type="mixed")
   provides no cell-line label (its colData is empty), and the rule was to use the package's label only. wos: the
   Hugging Face dataset web_of_science is script-based (no longer supported) and its converted copy is refused under
   the old repository name. Test 6 has **12 real datasets** + 40 synthetic.
2. **Code fixes in preparation (same sources).** esc50: the newer transformers API (audio= instead of audios=; the
   audio features come back wrapped, pooled output used). trec: loaded from the same repository's automatic Parquet
   conversion (refs/convert/parquet) because loading scripts are no longer supported. A failing download decoder was
   fixed by upgrading compression libraries.
3. **Primary method: hybrid v1, not v2.** Hybrid v2 (proto/hybrid2.py: entropy features, varied switch training)
   scored 0.648 on the dev data against 0.656 for hybrid v1 (proto/hybrid.py, the method of test 5), so by the rule
   "the method with the higher dev score" the primary method is hybrid v1; v2 is reported as secondary. Both use the
   same GMM and OURS answers on the same samples; v1 was fixed before the test-6 data list was committed.
