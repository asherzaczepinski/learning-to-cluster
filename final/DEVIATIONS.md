# Deviations from PREREGISTRATION.md (bugs / crashes only; no change to models, data, settings or tests)

1. **Genie on 1-feature datasets** (g2mg/h2mg have D = 1): genieclust's MST code raises "X is ill-shaped" for a single
   column. Fix: append a constant zero column (all pairwise distances unchanged, so Genie's result is the same).
2. **Cluster-PFN on 1-feature datasets**: its smallest checkpoint is 2-D. Same fix (constant zero column);
   a constant column after min-max scaling is set to 0 instead of NaN.
3. **Competitors were first launched with the project's main Python environment** instead of their own
   (`baselines/TabClustPFN/.venv`, `baselines/Cluster-PFN/.venv`, as in every earlier comparison): TabClustPFN
   failed (missing `einops`); Cluster-PFN ran on three groups. All competitor runs are redone in their own environments
   (same versions as the earlier table); the first Cluster-PFN files are overwritten.
