# Deviations from final2/PREREGISTRATION.md (crashes / bugs only; no change to models, data, settings or tests)

1. **HDBSCAN oracle on a 30-point dataset** (barton insect): the oracle grid's settings with min_cluster_size or
   min_samples above the number of points (40, 60) make sklearn raise "min_samples (40) must be at most the number of
   samples". The run stopped at that dataset (no results were saved; nothing had been reported). Fix: skip settings
   that are impossible for the dataset size (`final/run.py`, `hdbscan_oracle`). Only the oracle, a secondary upper
   bound, is affected; the run was restarted from `run2.py ours` with everything else unchanged.
