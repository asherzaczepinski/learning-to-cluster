# Size test: deviations from final3/PREREGISTRATION.md (written before any result exists)

1. **Runs on Asher's Mac (Apple M-series, 10 cores, 16 GB, MPS), not a rented GPU.** Dec 19: four rented boxes
   could not receive the 260 MB of model files over the travel connection (about 0.05-0.07 MB/s), and Asher asked
   for the run to move to the Mac. Consequences, all fixed now:
   - The 60-minute grid training runs on MPS, so it gets fewer steps than a 4090 would. The dev rule still decides
     between ckpt_grid2.pt and ckpt_grid.pt, so this can only lose the extra training, not bias the test.
     If batch 3 with up to 1,024 cubes runs out of memory, training restarts at batch 2 (same 60 minutes).
   - HDBSCAN and nearest neighbour use 6 CPU cores (NJOBS=6), at low priority, so the laptop does not overheat.
     The 900-second HDBSCAN limit is unchanged, so more runs may be DNF than on a 25-core box. Speeds are those of a
     6-core laptop for every method (our models on the Mac GPU).
   - HDBSCAN runs in a spawned (not forked) child on macOS; its time is now measured inside the child, so the
     child's start-up is not counted against HDBSCAN.

2. **The extra grid training failed on the Mac's memory** (written while the test runs, before looking at any test
   result). Batch 3 with up to 1,024 cubes ran out of MPS memory after 100 steps (1.4 min); the batch-2 restart ran
   out at once. ckpt_grid2.pt is therefore the step-100 checkpoint. The committed dev rule compared it with
   ckpt_grid.pt (dev full-data score 0.573 vs 0.5748) and chose **ckpt_grid.pt**, the grid model from the second
   test. So the size test measures the existing grid model; "train it longer" remains untested.

3. **The grid model cannot run on large high-dimensional data** (found when the run was killed for memory on
   worms_64; no test result looked at beyond the first item, worms_2). In 16 features even 2 slices per axis give up
   to 65,536 cubes, and 105,000 points fill 32,157 of them, so the "largest b with at most 1,024 cubes" rule bottoms
   out at b = 2 with far more than 1,024 tokens (attention would need ~30 GB; a 24 GB GPU fails too). This is a limit of
   the design (cubes in all dimensions), not of the Mac. Rule, fixed now: when the occupied cubes exceed the model's
   max_cells at the coarsest grid, the grid model is recorded as **cannot run** (like a DNF). The pre-registered
   comparisons drop those items (as planned for DNFs); because dropping them flatters the grid model, every grid
   comparison is also reported with those items scored as ARI 0. A resume step was added so the finished item is
   kept after the crash (worms_2 is not re-run).

4. **The last 2 items run on a rented GPU** (written Dec 19 evening, before either result exists). The Mac run stopped
   after 29 of 31 items (after gmix 2-D, n = 1,000,000). The remaining two (gmix 8-D and shapes 2-D at n = 1,000,000)
   run on a rented Vast box via `cloud/finish_scale.sh`: resumed from raw_scale.json (the 29 finished items are kept as
   they are, unchanged; a copy of the Mac file is in raw_scale_mac29.json, whose `_meta` describes the Mac run), grid
   checkpoint fixed at ckpt_grid.pt (deviation 2), HDBSCAN and nearest neighbour on 6 cores (NJOBS=6) like the Mac run,
   same 900-second HDBSCAN limit. Our models run on the box's GPU instead of the Mac's, so their times for these
   2 items are not comparable with the other 29; ARI is unaffected. The `_meta` line in raw_scale.json / RESULTS.md
   now describes the rented box.
