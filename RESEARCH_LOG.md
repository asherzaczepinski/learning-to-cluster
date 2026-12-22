# Research log (while Asher is away, Dec 17, 2026)

Rules: never rent the Vast GPU or spend money; never play audio in tests; report failures honestly; update the
localhost:4317 site after each milestone.

## Plan (in order)

1. [x] **Fragment calibration for zoom-in** (the selection-bias risk): measure the "any clusters?" test's false alarms
   on the actual pieces the clusterer cuts out, recalibrate the "sure" threshold on them, re-run the zoom benchmark.
2. [x] **Ablation: swap the learned test for classic ones inside the same zoom loop** (dip test on the main direction,
   dip on distances, G-means' Anderson-Darling test). Shows whether the learned test is what makes zoom-in work.
3. [x] **Real benchmark datasets**: Gagolewski's clustering benchmark battery (2-D sets with reference labels, many
   multi-scale). Score zoom-in, one pass, HDBSCAN, DipMeans-style, k-means.
3b. [ ] **Clusterer v2 (many clusters + overlap)**: RUNNING, then re-run realdata/eval_real.py with ckpt2 (also zoom with merge off).
4. [ ] **Context-aware zoom** (Asher's "knowing the density / surrounding groups"): zoom in but keep nearby points as
   context tokens with a focus flag; short retraining.
5. [x] **Router v2**: smoothness penalty so neighbors trust the same algorithm; harder mixed scenes (touching blobs
   next to moons); retrain and re-score.
6. [x] **Paper draft outline** (`PAPER_DRAFT.md`) with every result so far, honest limitations, must-cite list.
7. [ ] Later / needs GPU or Asher's OK: error-bar repeats + leave-one-family-out on Vast; higher dimensions (v3 prior).

## Done

- Clustering transformer (`proto/`): avg ARI 0.97 vs HDBSCAN 0.80 (in-distribution).
- Clusterability test v1 -> v2 (`clusterability/`): v2 25% false alarms on never-seen shapes vs 32-37% classic.
- Router (`router/`, Asher's idea): local 0.84 > global 0.80; LWCA 0.74.
- Zoom-in (`zoom/`, Asher's idea): multi-scale 0.61 -> 0.96; avg 0.92 -> 0.96; DipMeans-style 0.54; HDBSCAN 0.83.
  Novelty check: the combination (learned clusterer + calibrated learned test in a zoom loop) appears new.

## Entries

### 18:00 Fragment calibration + classic-test ablation (plan items 1-2) DONE
- Selection bias is real: on 2,328 true single-cluster pieces cut out by the clusterer, the "sure" threshold (1% on
  clean clusters) false-alarmed 5.6%; the 5% threshold 13.2%. Recalibrated on pieces (99th pct -> 0.997).
- Zoom ablation (`zoom/results/zoom2.md`, 40 datasets/suite): piece-calibrated learned test multi-scale 0.92, avg 0.95,
  right K 84%; classic tests in the same loop: dip 0.88/0.95/81%, dip-dist 0.88/0.94/79%, G-means 0.90/0.93/73%;
  one pass 0.57/0.91/76%. **The zoom loop does most of the work; the learned test adds a smaller gain.** Seed-to-seed
  noise is ~0.05 on multi-scale, so running a paired test with 200 datasets + bootstrap CIs (`zoom/paired.py`).
- Bug fixed: macOS segfault when scipy/sklearn load before torch (OpenMP clash). Import torch first.

### 18:10 Real benchmark (plan item 3) RUNNING
- Downloaded 60 sets from Gagolewski's battery (github.com/gagolews/clustering-data-v1), 2-D only, 3 x 400-pt subsamples.

### 18:35 Real benchmark (plan item 3) DONE: humbling
- 56 two-dimensional Gagolewski sets, 3 x 400-pt subsamples (`realdata/results.md`). Mean ARI: HDBSCAN 0.589, zoom-in
  0.517, one pass 0.508, DipMeans-style 0.330 (spectral / k-means given true K: 0.690 / 0.540).
- Wins: isolation 0.86 (HDBSCAN 0.13), z1 0.59 (0.01), windows, x2, jain, pathbased; zoom fixes zigzag 0.41->1.00,
  unbalance 0.75->1.00, r15 0.30->0.69.
- Failures: (a) many clusters (a1-a3, d31, s1-s4: trained on K<=8); (b) overlapping Gaussians labeled as separate
  clusters (s3, s4, engytime): our "one cluster = one lump" definition disagrees with the benchmark's convention;
  (c) merge step hurts on overlap (fuzzyx 0.77 -> 0.12).
- Fix started: clusterer v2 (`proto/ckpt2.pt`), fine-tuned 35 min on a wider mix (`train2`: + 8-30 clusters,
  + overlapping Gaussians labeled by component, n up to 560). Then re-run real + synthetic benchmarks, with and
  without the merge step.

### 18:45 Paired significance test DONE (`zoom/results/paired.md`): the learned test does matter
- 200 multi-scale datasets, same data for every method, bootstrap 95% CIs. Learned (piece-calibrated) 0.929 vs dip
  0.897 (+0.032 [+0.025, +0.039]), dip-dist 0.898 (+0.032), G-means 0.903 (+0.026): **significantly better than every
  classic test**. Zoom vs no zoom: +0.349 [+0.336, +0.361].
- Never-seen shapes (100): learned 0.986; beats dip-dist (+0.037) and G-means (+0.163), ties dip. Scenes / noisy:
  ties everywhere, never significantly worse.

### 19:00 Paper outline + site update DONE; overnight queue RUNNING
- `PAPER_DRAFT.md`: title, abstract, contributions, method, must-cite list, results table, limitations, TODOs.
- Site: "While you were away" summary at the top; zoom section now has the paired test and the real benchmark.
- `run_queue.sh` (progress in `QUEUE_STATUS.txt`): clusterer v2 training -> real benchmark v2 -> router v2 data ->
  router v2 (smooth=0.05) + global v2 training -> router v2 eval on harder scenes.

### 18:55 Clusterer v2 on the real benchmark DONE: now beats HDBSCAN
- `realdata/results_v2.md`: one pass v2 **0.646**, zoom v2 split-only 0.641, split+merge 0.631; HDBSCAN 0.589;
  k-means given K 0.540; spectral given K 0.690. Zoom v2 beats HDBSCAN on 34/56 datasets.
- Gains: r15 0.30->0.97, d31 0.01->0.84, engytime 0.00->0.82, a3 0.03->0.75, s3 0.02->0.64, wingnut 0->0.73.
- Losses (over-splitting from the overlap training): windows 0.82->0.10, twodiamonds 0.99->0.73, lsun 0.93->0.66,
  pathbased 0.82->0.61, z3 0.95->0.66.
- Zoom adds nothing on this real benchmark (few multi-scale sets); its win stays on multi-scale data.
- Caveat for the paper: the new "many blobs on a grid" generator resembles the SIPU A-sets in spirit (never trained on
  benchmark data itself). Also v2's val loss on the ORIGINAL synthetic mix improved (0.092 -> 0.075).
- Next idea: the zoom test (trained on "one lump = one cluster") and clusterer v2 (trained "overlapping Gaussians =
  separate") disagree on overlap; retrain the test with the same convention, or make the convention a switch.

### 19:15 Router v2 (plan item 5) DONE: beats the oracle on hard mixed scenes
- `router/results/router_v2.md` (test_v2.npz, 60/suite): hard mixed scenes: router v2 **0.93** vs oracle best single
  algorithm 0.80, global router v2 0.79, LWCA 0.76, end-to-end transformer 0.83. Average over 8 suites: router v2 0.83 =
  oracle 0.83 > global 0.78 > LWCA 0.73 (end-to-end 0.93).
- Trust map on hard scenes (`router/results/router_map_hard.png`): touching blobs -> k-means, moons/cores -> HDBSCAN,
  rings -> spectral. Smoothness penalty 0.05 made whole blobs agree; moons still slightly mixed.
- Caveat: hard scenes are in the router's training mix (in-distribution); the oracle and LWCA are training-free.

### 19:25 Context-aware zoom (plan item 4) RUNNING
- `proto/model.py`: optional focus channel (1 = cluster me, 0 = context). `proto/train_ctx.py`: focus = 1-3 neighboring
  true clusters (20% of the time half a cluster, like a bad coarse cut) + nearest outside points as context; normalized
  by the focus points (the zoom); graded only on focus pairs. Warm start from clusterer v2; 30 min.
- `zoom/zoom.py`: `context=` option; refining a group shows the model its nearest outside points.
- `zoom/eval_ctx.py`: paired with/without context on synthetic suites + the 56 real sets. Runs after training.

### 19:40 Notes + site + GitHub
- `NEXT_STEPS.md`: must-dos (higher dimensions, seeds/LOFO on GPU, router on unseen scene types, over-splitting fix,
  related-work reading), nice-to-haves, paper plan, how to run.
- Site: new "How the whole system works" section (4 parts, flows, what's new, glossary).
- Pushed to a PRIVATE GitHub repo `learning-to-cluster` (commit 6743f6f). Big regenerable data (*.npz, realdata/data)
  is gitignored; `realdata/download.sh` re-downloads the benchmark.

### 19:55 Higher dimensions (Asher asked) QUEUED
- `proto/hd.py`: puzzles in 2-16 dims, zero-padded to 16 + random rotation: blobs with random covariances; 2-D shapes
  tilted into a random plane of D-dim space and warped there ("bend/warp in higher dimensions"); hidden clusters
  (separated along 3-5 directions, overlapping in 2-D views); many blobs.
- `proto/model.py`: `in_dim` option. `proto/train_hd.py`: body warm-started from clusterer v2, new 16-wide input, 40 min.
- `proto/eval_hd.py`: all-dimensions model vs "squash to 2-D with PCA first" vs HDBSCAN / GMM / k-means / spectral, on
  synthetic D = 3, 5, 10, 16 and 12 real datasets (8 UCI, 4 FCPS 3-D) downloaded from Gagolewski's battery.
- Order: context training -> (context eval + HD training) -> HD eval.

### 20:10 Context-aware zoom (plan item 4) DONE: negative result
- `zoom/results/ctx.md` (paired, bootstrap CIs): multi-scale WITH context 0.705 vs WITHOUT 0.921 (-0.216
  [-0.243, -0.188]); scenes / unseen / noisy +0.001-0.002; real 56 sets 0.648 vs 0.641 (+0.008 [+0.003, +0.014]).
- Limiting context to nearby points (radius 1.5-4 group spreads, `zoom/results/ctx_radius.md`) barely helps (-0.17 to
  -0.19), so far-away context is not the main cause.
- Likely cause: training focus groups held 1-3 clusters and 20% were HALF a cluster (answer: don't split), so the
  model learned to be reluctant to split; multi-scale needs splitting a bundle of ~4 tight groups. Fix for later:
  train on zoom situations sampled from the real coarse pass (focus = actual coarse groups). Default zoom stays
  WITHOUT context.

### 20:35 Higher dimensions DONE (Asher's idea): looking at all dimensions wins
- `proto/results/hd.md`. Synthetic (12 suites, D = 3-16, 30 datasets each): all-dimensions transformer **0.93** vs
  squashed-to-2-D 0.91, spectral given K 0.86, k-means given K 0.83, HDBSCAN 0.66, GMM 0.64.
  Real (12 datasets, 3-60 features, 3 x 400 subsamples): all-dimensions **0.52** vs squashed 0.41, GMM 0.45,
  k-means given K 0.44, HDBSCAN 0.38, spectral given K 0.56.
- Wins: shapes warped in high-D 0.92-0.97 (HDBSCAN 0.68-0.73, GMM 0.10-0.52); hidden clusters 0.85-0.95 (HDBSCAN
  0.14-0.49); real chainlink 0.29 -> 0.74, tetra 0.54 -> 1.00, ionosphere 0.08 -> 0.24 vs squashing.
- Losses: plain blobs at D = 10-16: 0.87-0.90 vs 1.00 for classics (squashing even better, 0.96-0.98).
  "Hidden" clusters not hidden enough (PCA-2 keeps the separating directions: 0.84-0.89). Make them separate along
  LOW-variance directions next time. No CIs yet on the real 12; sonar/yeast ~0 for everyone.

### 20:50 Router on never-practiced mixed scenes (NEXT_STEPS #3) DONE: the oracle win does NOT transfer
- `router/results/router_unseen.md` (100 scenes: stretched touching blobs + interlocking spirals + uniform square).
  Router v2 0.764 < oracle best single algorithm 0.801 (-0.037 [-0.053, -0.023]); ties best fixed algorithm k-means
  K=5 0.757 and global router 0.747; beats LWCA 0.742 (+0.022, CI > 0) and end-to-end transformer 0.733 (+0.031).
- So "router beats the oracle" holds only on scene types in its training mix (0.93 vs 0.80). Same lesson as the
  clusterability test: needs a much more varied mixed-scene prior. State it as a limitation.

### 20:55 Router v3 (varied mixed-scene training) RUNNING
- `router/make_data.py mixed_varied`: 2-4 regions, each a random kind from touching round blobs / moons / ring+core /
  many small blobs / nested arcs / wave pairs / big blob, random scale + spacing. Held-out test pieces (stretched
  touching blobs, spiral pairs, uniform squares) are NOT in the menu, so `test_unseen.npz` stays unseen.
- Chain: data (24k) -> router v3 (smooth 0.05, 25 min) -> `eval_unseen.py` (log: router/eval_unseen_v3_log.txt).

### 21:25 Router v3 (varied training) DONE: negative
- On never-practiced scenes: router v3 0.734 < router v2 0.764 (v2 minus v3 +0.030 [+0.011, +0.049]) < oracle 0.801.
  More variety in mixed scenes did not fix generalization; it hurt.
- Diagnosis: experts run on the WHOLE scene (k-means must pick one K, HDBSCAN one density for everything), so the
  router can only pick among globally-tuned answers. Next idea: **zoom + router**: coarse pass, then run the classic
  experts LOCALLY inside each zoomed region and let the router choose per region.

### 21:30 Error bars on the Mac (free) RUNNING (~4.5 h)
- `cloud/mac_runs.sh`: 5 seeds x 20 min of the v2 clusterability test + 11 leave-one-family-out runs x 12 min, then
  `eval_runs.py` -> `clusterability/results/runs.md`. Progress in QUEUE_STATUS.txt. No money spent.

### 21:45 Vast run (Asher approved) + site story section
- Rented RTX 4090 (Colorado, $0.306/h, instance 66554951) for the error-bar batch: ~6,155 puzzles/s (Mac: 164).
  Seeds 0 and 2 crashed ("Too many open files" from DataLoader workers); fixed with
  `torch.multiprocessing.set_sharing_strategy("file_system")` in train_fast.py; `/root/retry.sh` re-runs failures,
  then evaluates. A local watcher pulls results and deletes the box (verified). Vast credit: $11.90 (Asher added).
- Site: new "The story behind the ideas" section (timeline of how each idea came up, what it is, how it differs,
  what happened), the research process, and a side-by-side table of Asher's ideas vs closest prior work.

### 22:50 Vast error-bar batch DONE (cost $0.25; instance deleted, verified on the v1 list)
- 16 models (5 seeds + 11 leave-one-family-out), RTX 4090, ~6,000 puzzles/s, 4 min per seed (batch 256, lr 6e-4).
  `clusterability/results/runs_cloud.md`.
- Seeds: never-seen false alarms **34.3% +- 2.7%**, v1 held-out 20.4% +- 1.4%; detection at d=3 87.7% +- 5.0%,
  moons/rings/never-seen multi 100% / 100% / 99.8%.
- Same protocol on the original Mac-trained v2 (batch 32, lr 2e-4, 20 min): never-seen 23.3%, v1 held-out 15.6%,
  d=3 detection 70%. => The recipe sets a POWER vs OUT-OF-DISTRIBUTION FALSE-ALARM trade-off; "best on never-seen
  shapes" (25%) is recipe-dependent, NOT robust. Need seeds with the original recipe for honest error bars.
- Leave-one-family-out: false alarms on the held-out family avg 14.1%; 9/11 families 0-6.5%; failures: curve 85%,
  star_hollow 53.5% (thin / hollow shapes = consistent weak spot).
- Bugs fixed: DataLoader "Too many open files" (file_system sharing strategy); launcher deleted the box before the
  retry finished (now waits for DONE2); the v0 instance list can look empty while a box is alive (verify on v1).

### 22:55 UNIVERSAL model on Vast (Asher: "use vast", "30x more training", "I want it great") RUNNING
- `proto/universal.py`: one training mix with every puzzle type: scenes, classic hard layouts, 8-30 clusters,
  overlapping Gaussians, multi-scale, very different densities, unbalanced sizes, nested clusters, chains, single
  clusters (11 families + warps), noise/outliers; all optionally lifted into 3-16 dims and bent there; plus high-D
  blobs and hidden clusters separated along LOW-variance directions (fixes "not hidden enough").
- `proto/train_universal.py`: 6.5M-parameter model (256 wide, 8 layers, 8 heads), from scratch, bf16, batch 64,
  n 128-512, 70 min on an RTX 4090 (~1,600 puzzles/s => ~6-7M puzzles), checkpoint + per-type validation every 5 min.
- Instance 66565677 ($0.306/h). Launcher fixed: generic EXP/PULL, setsid so it no longer hangs, waits for DONE2.
- Then `proto/eval_universal.py` (full eval: 2-D classics, multi-scale, new types, single-cluster rate, D = 3-16, 68
  real datasets; universal vs zoom-in vs specialists vs HDBSCAN/GMM/k-means/spectral; paired CIs). Then the paper.

### 23:10 Zoom-in for multi-dimensional data (Mac, while the universal model trains) RUNNING
- `clusterability/prior_hd.py` + `train_test_hd.py`: shape-neutral clusterability test for 2-16 dims (single clusters
  lifted/bent into D dims or native D-dim; multi = the same pieces pulled apart with a gap, or separated Gaussians);
  encoder warm-started from the 16-wide clusterer; 25 min on the Mac.
- `zoom/zoom.py`: pluggable test + thresholds, pads to the test's width. `zoom/calibrate_hd.py`: merge threshold on
  clean singles, "sure" threshold on fragments from the universal clusterer's coarse pass (selection-bias fix).
- `zoom/eval_zoom_hd.py`: multi-scale and nested data in 3/5/10 dims + ordinary high-D data; paired CIs.

### 23:30 Asher: "keep working well till 7 am, don't kill my CPU"
- Replaced parallel waiters with `night_queue.sh`: one job at a time, `nice -n 15`, max 4 threads per job, nothing
  new after 7 AM. Order: wait for the universal model + 16-D test -> eval_universal -> calibrate_hd -> eval_zoom_hd.
- Heartbeat updated with the same rules. Then: fill the paper's [TBD]s, site, push.

### 00:15 Universal run #1 LOST (my bug) -> re-run
- Run #1 trained fine (70 min, val loss falling to ~0.09) but the download failed mid-transfer (3.6 MB of ~26 MB) and
  the launcher deleted the box anyway; the model is unrecoverable. Cost $0.48 (credit $11.65 -> $11.17).
- Fix: launcher now pulls with rsync --partial + retries and VERIFIES sha256 against the box; it refuses to delete the
  box if any file fails (the 2 h self-delete still caps cost). Night queue now checks the checkpoint loads.
- Re-run (same job Asher approved; extra ~$0.45): instance 66576245, RTX 4090, $0.356/h, training since 00:05,
  ~1,300 puzzles/s (16-core box). Ends ~01:15, then verified pull, delete, and the night queue.

### 01:25 Universal re-run DONE + home safely
- 90,785 steps, 5,810,240 puzzles in 70 min; final training pair loss 0.081; val mean ~0.09. All 3 files pulled +
  sha256-verified; instance 66576245 deleted (verified on v1). Re-run cost $0.51; credit $10.66.
- `paper/figs/universal_training.png`: every problem type keeps improving; hardest: hidden clusters, overlap, chains
  (esp. lifted to 10-D); easiest: many clusters, single clusters, density.
- Night queue: eval_universal running (nice, 4 threads), then calibrate_hd, then eval_zoom_hd.

### 01:50 Universal evaluation DONE + paper complete (no TBDs)
- `proto/results/eval_ckpt_universal.md`. Synthetic: universal best everywhere: 2-D classics 0.972, multi-scale 0.965
  in ONE pass (2-D specialist 0.572), new types 0.958, 3-16 dims 0.925 (HDBSCAN 0.624, high-D specialist 0.687);
  says "one cluster" on 100% of single clusters (HDBSCAN 10%).
- Real: WORSE than the narrower 2-D specialist: 2-D 0.511 vs 0.637 (-0.126 [-0.195, -0.064]); vs HDBSCAN 0.603 n.s.
  (-0.092 [-0.196, +0.010]); 15 high-D sets 0.463 (ties HDBSCAN 0.437 and high-D specialist 0.541). Cause: it predicts
  ONE cluster on touching/overlapping/tiny-cluster sets (mean P up to 0.99); decode threshold doesn't help (0.40-0.50,
  `proto/results/universal_threshold_sensitivity.txt`). Its gap-based definition of a cluster disagrees with benchmark
  labels.
- Zoom on top of universal adds nothing (2-D 0.964 vs 0.965; 3/5/10-D all CIs contain 0, `zoom/results/zoom_hd.md`):
  universal already solves multi-scale in one pass. Zoom = fix WITHOUT retraining; multi-scale training = fix WITH.
- 16-D clusterability test: calibrated on 1,530 fragments (sure 0.985, merge 0.011).
- `paper/paper.pdf`: all TBDs filled; abstract and conclusion state the real-data shortfall honestly.

### 02:10 Definition switch (Mac, gentle) RUNNING
- Idea: the universal model's real-data shortfall comes from its definition of a cluster (gap-separated). Add an input
  switch: 0 = gap convention, 1 = component convention (touching/overlapping regions that look different are separate;
  how real benchmarks label). `proto/convention.py`: new "touching" puzzles (2-4 uniform shapes that touch, one cluster
  under c=0, several under c=1) + "tiny_many" (20-50 tiny clusters); rest = the universal mix (conventions agree).
- `proto/train_convention.py`: fine-tune universal (switch weights start at 0), 100 min on the Mac GPU, nice, 2 workers.
- `proto/eval_convention.py`: same datasets/subsamples as eval_universal (paired); switch FIXED IN ADVANCE to 1 for real
  benchmarks; synthetic checked at both settings. Runs after training (~03:50).

### 03:15 Definition switch DONE: closes most of the real-data gap
- `proto/results/eval_convention.md` (paired, same subsamples). Switch fixed in advance to "component" for real data.
  Real 2-D (56): 0.511 -> **0.588** (+0.077 [+0.022, +0.142]); now tied with HDBSCAN 0.603 (-0.015 [-0.103, +0.071])
  and the 2-D specialist 0.637 (-0.049 [-0.114, +0.016]). Real high-D (15): 0.434 vs 0.463 (n.s., no help).
- Ablation (`proto/results/convention_switch_ablation.txt`): SAME model, switch=gap 0.458 vs switch=component 0.588
  (+0.129 [+0.056, +0.215]) -> the switch itself does the work, not just extra training.
- Synthetic unchanged at both settings (0.92-0.98), single-cluster answers still 100%.
- Paper updated (abstract, new "definition switch" paragraph, conclusion) and rebuilt.

### 03:55 Real higher-D breakdown + count fix
- Count fix: the higher-D real group has 15 datasets (12 downloaded + wut mk3/mk4/trapped_lovers from the first batch;
  hepta duplicated -> counted once), so 71 real datasets total. Fixed in paper, site, scripts, log.
- Per dataset (universal / switch / high-D specialist / HDBSCAN): failures: chainlink 0.00/0.00/0.63/1.00 (two
  interlocked rings in 3-D), tetra 0.27/0.25/1.00/0.43 (four touching blobs), wdbc 0.22/0.00/0.61/0.00. Wins:
  mk3 0.84 and mk4 0.88 (specialist 0.57/0.42), ecoli 0.69, trapped_lovers 0.76 with the switch. 3-D interlocked
  rings (chainlink) are a clear gap in the universal prior: add interlocked 3-D shapes next time.
- Paper: switch-examples figure added (twodiamonds fixed 0.00->0.94; a1 hurt 0.75->0.34).

### 03:20 (real clock) Switch v2: add the higher-D shapes the real data exposed RUNNING
- `proto/convention.py`: + "interlocked" (2-3 rings linked like a chain in 3-D, like FCPS chainlink) and
  "touching_hd" (2-4 balls touching in D dims, like FCPS tetra; one cluster under gap, several under component).
- Continue from ckpt_conv.pt, 95 min on the Mac (nice, 2 workers) -> ckpt_conv2.pt; then eval_convention with
  CONV_CKPT=ckpt_conv2.pt (paired, same subsamples). Done ~05:00, well before 7 AM.

### 04:55 Switch v2 DONE: targeted fixes work, general high-D gain does not
- `proto/results/eval_convention_conv2.md`. Real high-D (15): 0.562 (universal 0.463, HDBSCAN 0.437, high-D specialist
  0.541). chainlink 0.00 -> 0.77, tetra 0.27 -> 0.98, ecoli 0.69 -> 0.73, statlog 0.36 -> 0.42, mk4 0.88 -> 0.70.
- CAVEAT: the new shapes were designed AFTER seeing chainlink/tetra fail -> biased. Excluding them (13 sets): v2 0.480
  vs universal 0.472 (+0.008 [-0.036, +0.056]); vs HDBSCAN 0.351 (+0.129 [-0.003, +0.241]); vs specialist 0.463.
- Real 2-D 0.586 and synthetic 0.92-0.98 unchanged; single-cluster answers 100%. Paper: "Targeted additions" paragraph.

### 05:05 Paper proofread
- Read all pages; numbers consistent with result files. Fixed float placement (figures had drifted past the
  references): placeins [section] + [htbp] + FloatBarrier; 10 pages, figures inside their sections.

### 04:52 (real clock) Repeat of the definition-switch training RUNNING
- Independent run: from the universal model, --seed 1, the FINAL training mix (incl. interlocked rings / touching
  balls), 90 min on the Mac (nice) -> ckpt_conv_s1.pt; then eval_convention (paired). Purpose: is the +0.077 real-2-D
  gain from the switch robust across runs? Done ~06:30.

### 06:20 Repeat switch run DONE: the gain is robust
- `proto/results/eval_convention_conv_s1.md`: independent run (seed 1, final mix, 90 min): real 2-D 0.599 (+0.088
  [+0.031, +0.155] vs universal; vs HDBSCAN -0.004 [-0.097, +0.088]); real high-D 0.565 (+0.102 [+0.005, +0.222]);
  synthetic 0.92-0.97; single-cluster answers 100%. Run 1 was 0.588 (+0.077). Added to the paper.

### Dec 18 morning: published baselines + a counting fix
- `baselines/` (run_baselines.py, results_baselines.md): TabClustPFN (commit 5f81dae, released 34M-param weights,
  CC BY-NC) and Cluster-PFN (commit b4a3433, released 2-D/5-D weights) on exactly the same subsamples. Real 2-D:
  switch run 2 0.599 vs TabClustPFN 0.436 auto-K (+0.152 [+0.067, +0.236]) / 0.496 given K (+0.092 [+0.003, +0.179]);
  Cluster-PFN 0.411 auto (+0.176 [+0.077, +0.277]) / 0.469 given K (+0.119 [+0.029, +0.213]). Still wins without the 9
  sets with >10 clusters (0.586 vs 0.44-0.51). Higher-D: no significant differences.
- BUG FIXED: higher-D group means double-counted fcps/hepta (downloaded twice). Corrected over 15 unique sets:
  universal 0.427, HDBSCAN 0.400, GMM 0.474, k-means* 0.446, spectral* 0.619, high-D specialist 0.510, switch run 1
  0.396, switch v2 0.533, switch run 2 0.536 (+0.109 [+0.003, +0.242] vs universal). eval scripts now dedupe. Paper,
  site corrected.
- Started: merge judge (Asher's idea: the transformer decides whether two pieces combine, by shape) on the Mac.

### Dec 18 ~07:50 Real-data training: RUNNING on instance 66636941 (Asher turning the Mac off soon)
- 202 real OpenML datasets downloaded (172 train / 30 held out; every test-benchmark dataset excluded by name):
  `realpool/fetch.py`, `realpool/puzzles.py`. Trainer: `train_convention.py --real-frac 0.35` (+ held-out real val).
- Cloud: first 3 attempts failed to upload (one host at 38.34.175.110 kept dropping connections; the launcher was
  also uploading 815 MB incl. baseline models). Fixed: exclude baselines/unneeded checkpoints (upload ~75 MB),
  retries, avoid that IP, abort+delete if upload fails. 4th attempt uploaded fine and is training; my attempt to cancel it (the Mac
  is needed to pull results) was blocked by the permission system, so it is still running. If the Mac is off, the box self-deletes after 2 h and the model is lost.
- TO RESTART (Mac must stay on ~80 min): `EXP=cloud/realmix.sh MAX_HOURS=2 PULL="proto/ckpt_real.pt proto/realmix_log.txt" bash cloud/run_on_vast.sh --go`
- Merge judge (Asher's idea) was training on the Mac; checkpoint saves every 250 steps (proto/merge_judge.pt).
  Evaluate with `cd proto && OMP_NUM_THREADS=4 nice -n 15 ../.venv/bin/python eval_merge.py`.

### Dec 18 ~08:50 Cloud run unstuck + detached mode
- The real-data cloud run trained nothing for ~40 min: 14 data workers x 16 BLAS threads each = load ~60 on 16 cores.
  Restarted on the same box with OMP_NUM_THREADS=1 (cloud/realmix2.sh, 45 min): 96% GPU, ~1,200 puzzles/s.
  First held-out REAL validation loss 0.71 (synthetic 0.10): real data is much harder.
- Mac-free runs: a GitHub deploy key (box pushes results itself) was blocked by the permission system; Asher can
  set that up himself if he wants it. Built a no-new-credential alternative instead: `DETACH=1` (launcher starts the job
  and exits; the Mac can turn off) + `cloud/collect.sh` (later: pull + sha256-verify + delete every finished box).
  Cost of waiting: the box bills ~$0.35/h until collected (it self-deletes at MAX_HOURS).
- Evaluating the merge judge (eval_merge.py) on the Mac meanwhile.

### Dec 18 ~09:00 Merge judge v1: NEGATIVE result, diagnosed; v2 training
- `proto/results/eval_merge_v1.md`: judge worse than probability averaging nearly everywhere: touching shapes -0.126,
  10-D hidden -0.279, never-seen -0.055, real 2-D -0.023 (n.s.), real high-D -0.084 (all CIs below 0 except real 2-D).
- Diagnosis: it UNDER-merges (touching: true K 2.6, fragments 14.6, averaging 2.8, judge 5.1). Trained "merge"
  examples were clusters cut once into two clean halves; real fragments are 15-20 small irregular scraps, which it
  never saw as "same cluster".
- v2: practice pairs from 2-8 irregular k-means scraps per cluster (neighbors within vs across clusters); continue
  from v1, 60 min on the Mac (OMP 1, nice) -> merge_judge2.pt, then eval_merge again (results/eval_merge_v2.md).

### Dec 18 ~09:00 Results wait ON VAST (Asher can't keep the Mac on)
- Box 66636941: removed the 2-h self-DELETE timer; added /root/finish_stop.sh: after training (DONE2) wait 10 min,
  then STOP the box (disk kept, GPU billing stops; only small storage cost). Safety: stops after 3 h regardless.
- To collect later: `PULL="proto/ckpt_real.pt proto/realmix_log.txt" bash cloud/collect.sh` (restarts a stopped box,
  pulls + sha256-verifies, then deletes it). If the GPU is busy when restarting, try again later; the disk persists.

### Dec 18 ~09:35-09:50 Two launcher bugs (my fault)
1. Editing run_on_vast.sh while it was running scrambled the running launcher: it deleted box 66636941 at 09:33
   WITHOUT pulling the trained real-data model (lost, ~$0.50). Fix: the launcher now runs from a private copy.
2. That fix itself had a bug: a text replacement hit the wrong line, so the copied launcher took its "project folder"
   from the temp-file location and started uploading the Mac's temp/cache folder (/var/folders/...) to box 66651471.
   Caught within minutes: killed the upload, deleted the box (verified gone). Fix: HERE set correctly + a hard check
   (refuse to run unless HERE contains cloud/run_on_vast.sh and proto/). Verified with dry runs from two directories.
- Credit after all of this: see cloud/vast-run.log. No instances running.

### Dec 18 ~11:55 Real-data run collected
- Box 66656265 (Korea) trained 60 min (81,442 steps): held-out REAL val loss 0.71 -> 0.60, synthetic 0.089.
  Pulled ckpt_real.pt + log (sha256 verified), box deleted. Credit $9.13.
- Bug: the box's self-STOP failed ("Not found"): $CONTAINER_ID is not set in ssh-started shells, so the request
  went to /instances//. The box billed ~35 extra minutes. Fix: the launcher writes the instance id into the script.
  collect.sh: ssh -n (don't eat the loop's input) + says "can't ssh" instead of a misleading "not finished".

### Dec 18 ~12:10 Real-data training: NEGATIVE on the benchmark
- ckpt_real.pt (switch model s1 + 60 min with 35% OpenML puzzles, class = cluster) vs its starting point s1:
  real 2-D 0.552 vs 0.599, real high-D 0.514 vs 0.536. Synthetic suites unchanged (no regressions).
- It DID get better at its own task (held-out OpenML val loss 0.71 -> 0.60), but OpenML classes are not clusters:
  classes often overlap or split into several blobs, so "group by class" teaches a different notion of a cluster than
  the clustering benchmark uses. Keep s1 as the main model. Paper: report as a negative result (labels != clusters).
- Results: proto/results/eval_real.md.

### Dec 18 ~12:30-13:30 Adaptive training data (goal: beat HDBSCAN on the real benchmark)
- Labels -> clusters: `realpool/puzzles.py` `repair()` splits a class that falls apart into separate pieces
  (component convention), stray bits -> noise; `repaired_puzzle()` keeps puzzles whose neighbors agree (>= 85%).
  Only 7% of raw OpenML puzzles had cluster-like labels; with repair 10%.
- Bigger pool: fetched the rest of the 645 OpenML candidates -> 630 datasets after purging. `quality.py` scores
  each (share of its puzzles that pass): 347 of 522 train datasets pass at least once; training samples datasets
  in proportion, resampled copies (`_seed_N`) counted once.
- LEAKS FOUND AND REMOVED: TabClustPFN's uploads (incl. uci-iono = benchmark ionosphere, uci-segment = benchmark
  statlog) and `segment` + 5 `segment_seed_*` copies (= benchmark statlog). The `segment` family WAS in the pool
  for the earlier ckpt_real run (it scored worse anyway, so no claim was inflated; noted for the paper).
  New `realpool/leak_check.py` (identical rows + precise-value column matching), validated on the banned copies
  (catches all 8 known copies, 0 false alarms), 0 hits in the pool. The cloud job refuses to train if it finds any.
- Curriculum (`proto/curriculum.py`): 17 puzzle kinds (12 synthetic families, 4 convention kinds, repaired real);
  sampling = half base mix + half LEARNING PROGRESS (|fast - slow loss average|; Graves et al. 2017). Model
  selection by held-out synthetic + held-out clean-real loss only; the benchmark is run once at the end.
- Smoke test (Mac, 4 min): works; mix moves on its own (touching_hd, single, real up).

### Dec 18 ~14:15 Adaptive run finished; model waiting on a stopped box
- Box 66673192 trained 60 min and STOPPED itself (self-stop fix works). Restart -> Vast "resources_unavailable":
  someone else rented that GPU meanwhile; our restart is queued, the disk (with ckpt_adapt*.pt) is kept,
  only storage is billed. A watcher polls every 2 min and runs collect.sh once the box is running.
- Lesson: stop-and-keep can strand results for a while. Next time: keep the box running ~30 min after DONE2
  (costs ~$0.17) before stopping, or set up the deploy key so the box pushes results itself.

### Dec 18 ~16:05 Adaptive-data model on the real benchmark (run once, model chosen by held-out loss)
- ckpt_adapt_best.pt (step 67,250 of 77,921; held-out clean-real loss 0.60 -> 0.50):
  real 2-D 0.599 (HDBSCAN 0.603; diff -0.004 [-0.098, +0.086]); real higher-D 0.533 (HDBSCAN 0.400;
  +0.133 [-0.002, +0.272], CI just touches 0). Synthetic suites unchanged.
- vs the old switch model s1 (0.599 / 0.536): same averages, but 54 of 71 datasets changed (big swings both ways,
  e.g. atom +0.32, wine +0.25, a1 +0.23; parabolic -0.55, z2 -0.27, wdbc -0.22). Repaired, quality-weighted real data
  no longer HURTS (raw labels gave 0.552), but it does not help on average either.
- Did NOT beat HDBSCAN: tie on 2-D, ahead on higher-D but not significant (15 datasets).
- Next (to avoid tuning on the test set): build a separate DEV benchmark of clustering datasets not in the 71
  and tune on that; test-time augmentation (average pair probabilities over rotations/reflections) is a generic
  candidate decided before any test-set look.

### Dec 18 evening: PRE-REGISTERED FINAL TEST (final/RESULTS.md; plan committed in 16b1dfb before any run)
Model s1 + TTA (8 views), chosen on dev by the committed rules. 193 untouched datasets; pooled real = 47.
- H1 vs HDBSCAN (pooled real 47): +0.084 [+0.010, +0.162] -> BETTER (0.416 vs 0.331).
  Higher-D part (32): +0.107 [+0.014, +0.209] better; 2-D part (15): +0.036 n.s.
- H3 vs Cluster-PFN auto (pooled real): +0.101 [+0.011, +0.188] -> BETTER.
- H2 vs TabClustPFN auto on ITS OWN clean benchmark (24): -0.113 [-0.225, +0.010] -> n.s., leaning worse.
  Pooled real: TabClustPFN auto 0.415 vs ours 0.416 (tie). TabClustPFN much better on g2mg (0.568 vs 0.305), the
  Gaussian-mixture battery that matches its MixSim prior; ours better on 2-D shape data. Complementary priors.
- H4 given K vs Spectral -0.025 n.s., vs Genie -0.046 n.s. k-means given the true K is best on pooled real (0.576).
- h2mg: worse than HDBSCAN (-0.056 [-0.104, -0.000]). g2mg: better than HDBSCAN (+0.105).
- One-cluster test: single synthetic 92% (HDBSCAN/GMM 48%), single real 32% (HDBSCAN 33%), multi -> >=2 100% all;
  balanced 81% vs 70% / 66%. TabClustPFN etc. cannot answer "one".
- Asher's density inputs: not adopted on dev (0.560 vs 0.569); on the final data density+TTA auto 0.400 vs s1+TTA 0.416.
- Deviations (bugs only): final/DEVIATIONS.md.

### Dec 18 ~20:00 onward: EXPLORATION after the final test (not pre-registered; dev + fresh synthetic only)
Asher: "just try a bunch of shit till u get something worth doing". Code in `explore/`. Dev score as before; `gmix` =
60 fresh synthetic Gaussian mixtures (2-6 clusters, 2-16-D, varying overlap). Final test groups NOT used.
- Diagnosis from the final results: on g2mg, k-means GIVEN K 0.667 vs ours given K 0.382 vs TabClustPFN 0.568 ->
  our pair probabilities are weak on overlapping Gaussians (not a decoding problem).
- Decoders on cached TTA probabilities (`decoders.py`): P-judge over many candidates 0.597, local-move refine 0.596,
  avg-linkage 0.5 (current) 0.591, t=0.4 0.592; others worse. Decoding is not the bottleneck (<= +0.006).
- Hybrids (`hybrid.py`: our K + k-means/GMM): worse on dev (0.43-0.56).
- `tab` group (92 held-out OpenML pool datasets): every method ~0 (k-means given K 0.075) -> classes aren't clusters;
  useless as a dev proxy, dropped.
- Overlapping-Gaussian training (`convention.gauss_mix`, `--gauss-frac 0.3`, s1 + 40 min Mac): dev 0.592 (2-D 0.602,
  hi-D 0.582), gmix 0.864, single 90% vs s1 0.590 / 0.615 / 0.564 / 0.839 / 85% and extra-training control
  (ab_control) 0.593 / 0.622 / 0.563 / 0.843 / 82%. Small trade: +hi-D, +blobs, +singles, -2-D.
- Asher's direct-assignment idea (`proto/slots.py`: 64 slot queries, Hungarian-matched cross-entropy, argmax decode, no
  merging step), joint fine-tune s1 + 40 min: direct 0.479 (2-D 0.527, hi-D 0.431), gmix 0.801, single 52%; and the
  shared encoder got worse (pair TTA 0.578). Slot loss still falling. Running: slot head only, encoder frozen.
- Direct naming, encoder frozen (slot head only, 20k steps, 40 min): direct 0.520 (2-D 0.545, hi-D 0.495), gmix 0.801,
  single 68% vs pairs 1-view 0.567 (-0.047). Slot val loss plateaued ~0.25. Negative: pairs-then-merge stays.

### Dec 19 ~00:40 Asher's grid model (Vast box 66749061, deleted) -- works, competitive, not yet better overall
Asher: "chop the space into squares, color by density, transformer on the squares"; "more than 100"; "just group
blobs"; "cubes / hypercubes, no PCA". `proto/grid.py`: occupied hypercubes in all D features as tokens (finest grid
with <= 1,024 occupied cubes: 32 slices/axis in 2-D, fewer in high D), token = mean of its points + log count; pair
loss weighted by sqrt(count_i count_j); points inherit their cube's group. Fine-tuned from s1: 1,700 steps (batch 6,
CUDA OOM at step ~1,750) + 2,435 steps (batch 3) = ~30 min of training. All model runs now on Vast (Asher: never on the Mac).
`proto/results/eval_grid.md` (dev):
- 400-point protocol: grid 0.569 (2-D 0.633, hi-D 0.505) vs s1 one view 0.567 (0.599 / 0.536), s1 + TTA 0.590.
- Full datasets (<= 50k points): grid 0.575 (2-D 0.655, hi-D 0.495); s1 + TTA on 400 points + nearest neighbour 0.573
  (0.602 / 0.543); HDBSCAN on all points 0.580 (0.703 / 0.457).
- Better than the point model on 2-D, worse on hi-D (coarse cubes). Dev sets max ~10k points, so scale is untested.
Next: TTA for the grid (rotate before gridding), longer training, grid for 2-D + points for hi-D.

### Dec 19 ~01:30 Scale-up results + second-test model chosen by the committed rules (final2/dev_decisions.md)
Vast box 66743545 (deleted, verified). Big model (21.6M, from scratch, 150 min, 15% Gaussians): dev 0.612 (2-D 0.621,
hi-D 0.603), one-cluster 98%, real hi-D 0.575 (+0.176 vs HDBSCAN on dev), but higher-D synthetic 0.893 vs s1 0.920 ->
EXCLUDED by the rule. New ensemble members alone: 0.575; all six s1-family models: 0.596. **Winner: big + ens-all
0.608 (2-D 0.611, hi-D 0.605), no synthetic regression.** Pre-registration of the second test committed (cd384a0)
before any run on testsets2 (99 datasets, 66 families; H1 HDBSCAN, H2 GMM+BIC, H3 TabClustPFN, H4 s1). Running on Vast.

### Dec 19 ~01:45 SECOND PRE-REGISTERED TEST (final2/RESULTS.md; plan cd384a0, deviation 23a5963)
99 untouched datasets, 66 families, family-weighted, paired bootstrap over families. Winner = big + ens-all + TTA.
- H1 vs HDBSCAN: +0.125 [+0.067, +0.185] BETTER (0.713 vs 0.587).
- H2 vs GMM + BIC: +0.092 [+0.033, +0.153] BETTER (0.621).
- H3 vs TabClustPFN auto K: +0.172 [+0.102, +0.242] BETTER (0.541).
- H4 vs s1 + TTA: +0.019 [-0.005, +0.045] n.s. (0.693).
Secondary: real-world only (10): vs HDBSCAN +0.373 better; vs GMM +0.089 n.s.; vs TabClustPFN +0.046 n.s.; vs s1 +0.112
better. 3+ features (28): vs HDBSCAN +0.190 better, vs GMM / TabClustPFN n.s., vs s1 +0.077 better. 2-D (71): better
than HDBSCAN, GMM, TabClustPFN; tie with s1. Given K: winner best of all (0.801). ELKI (3 families, 100 clusters in
400 points): GMM best. Asher's grid model: 0.654 (above HDBSCAN 0.587, GMM 0.621, TabClustPFN 0.541; below s1).
Caveat: 72 of 99 sets are Barton artificial benchmarks (shapes), which suit our prior.

### Dec 19 ~06:10 Paper updated with the second pre-registered test (paper/paper.tex, arxiv_source.zip, arxiv_abstract.txt)
Title now "Two Pre-Registered Evaluations". New sections: "Between the tests: a new model" (exploration, big model,
committed selection rules, Table 6; grid tokens) and "Second pre-registered test" (protocol, deviation, H1-H4 table,
per-group table incl. given K and grid). Honest framing: H4 n.s.; 72/99 Barton (48/66 families); real-only ties GMM
and TabClustPFN. One analysis NOT pre-registered, labelled as such in the paper: dropping all Barton sets (27 datasets,
18 families, analysis on saved results only, no model run): vs HDBSCAN +0.311 [+0.180, +0.448], vs TabClustPFN +0.170
[+0.050, +0.306], vs GMM +0.033 [-0.086, +0.156] (tie). Secondary bootstrap CIs also added for given K (vs spectral
+0.065 [+0.023, +0.109]; k-means, Genie, TabClustPFN given K all above 0) and the grid model (vs HDBSCAN +0.067
[+0.011, +0.124], vs TabClustPFN +0.113 [+0.038, +0.186], vs GMM +0.033 [-0.028, +0.095]). Abstract 1,713 characters
(arXiv limit 1,920). arxiv_source.zip compiles standalone (tectonic).

### Dec 19 ~22:45 SIZE TEST (third pre-registered test) results (final3/RESULTS.md; plan 49d60dd, deviations 1-4)
31 full datasets (4,000 to 1,000,000 points), 12 families. 29 items ran on the Mac (deviation 1), the last 2 (8-D
mixture and shapes at 1M) on rented 4090 66888878 (deviation 4, committed f910e80 before either result). Grid
checkpoint ckpt_grid.pt (deviation 2). Verdicts (paired bootstrap over families):
- S1 grid vs HDBSCAN default: -0.121 [-0.325, +0.065] inconclusive. S2 grid vs HDBSCAN scaled: -0.125 inconclusive.
- S3 winner + NN vs HDBSCAN default: -0.005 [-0.155, +0.140] inconclusive. S4 vs scaled: -0.014 inconclusive.
- S5 grid vs winner + NN: -0.141 [-0.287, -0.026] WORSE.
No pre-registered claim holds ("beats HDBSCAN at scale" / "as accurate and faster" both fail). Mean ARI: grid 0.384
(7 cannot-run, all 16-feature), winner + NN 0.500, HDBSCAN 0.505 / scaled 0.513. Speed at 1M: winner 0.5-2.2 s, grid
0.3-1.8 s, HDBSCAN 22-125 s, scaled 55-279 s or DNF (900 s). HDBSCAN wins birch2 (100 clusters) and the disk family
(ours 0 on all five); ours win dry bean, anuran, Fashion-MNIST and overlapping 2-D Gaussians (HDBSCAN 0.054 at 1M).
Paper: new Section 8, title now "Three Pre-Registered Evaluations", abstract 1,899 chars.
Launcher note: on slow connections upload only what the job needs (this job: 8 checkpoints + code, not explore/,
realpool/, testsets/); grid.py's eval helpers need zoom/multiscale.py.

### Dec 19-20 overnight: Asher's VIEWS idea (5th idea)
Idea (Asher): squash high-D data into several low-D angles (PCA pairs, random projections), blur each into a heat map
built from every point so big groups stand out, let attention run all around (within each view, points <-> views,
points <-> points) and decide the groups, instead of high-D boxes.
- Test 1, no training (proto/views.py, results/eval_views.md; 15 dev sets with 3+ features): existing grid model on
  2-D views + a hand-written rule to combine them. One PCA view 0.289; several views 0.39-0.40 (best: 6 PCA pairs,
  "split if a quarter of views split", blurrier 16 slices 0.398); all below grid on all dims 0.495 and s1 + NN 0.543.
  More angles help (+0.10 over one view) and blur sometimes helps; the fixed combining rule is the weak part, which is
  what the trained version learns.
- Trained version (proto/views_model.py, train_views.py): 16 views (8 PCA pairs of the top-8 axes + 8 random angles),
  32x32 heat maps at 3 blur levels, 4 meeting points in the 12-layer big model; gates start at 0 (equal to big at
  init, checked: max diff 0.0). Views on box 66888878, CONTROL (big, same puzzles, no views) on box 66899082, both
  RTX 4090, 8 h, batch 12, 800 labelled of 800-8,000 points, high-D-tilted mix + 15% overlapping Gaussians.
  Checkpoints at 2/4/6/8 h scored on dev (eval_views_model.py, merged by merge_views.py). Budget cap $15 (Asher).
- Ops: box 66888878 was restarted by its host at ~00:20 (job + auto-stop lost, relaunched); box 2's first control run
  crashed on a missing clusterability/prior2.py (slim upload), fixed and relaunched.

### Dec 20 ~05:50 Asher's 6th idea: cluster each dimension, combine across dimensions (proto/perfeature.py)
Quick test, no training, all 71 dev sets, all points: transform (raw / PCA whitened / ICA), cut each axis's smoothed
histogram at deep valleys, a point's code = its bump on every axis, codes with >= 1% of points are clusters.
Best: ICA, valley 0.75, smooth 6: 0.359 (2-D 0.471, higher-D 0.247) vs HDBSCAN 0.580, grid 0.575, s1 + NN 0.573.
ICA beats raw features in 2-D (0.471 vs 0.387 at the best settings), so the transform helps; but shapes without a
valley on any single axis (rings, curves, touching groups) are lost, and in high-D the codes fragment (2 bumps on 16
axes = up to 65,536 codes). Negative as a hand-made algorithm. Possible learned version: one token per feature
(its histogram), attention across features = covariance; close to TabPFN-style feature attention, check prior work.

### Dec 20 ~06:10 Asher's 7th idea: cluster in EVERY 2-D feature pair, focus, combine (proto/pairs2d.py)
Quick test, no training, 15 dev sets with 3+ features, 3 samples of 400 points: s1 in every feature pair (3-120
planes), plane "clearness" = spread of its pair probabilities; 4 hand-made combining rules fixed before running.
Mean ARI: s1 on all features at once 0.525; all pairs 0.419; top-k 0.504; weighted 0.510; **top-k + s1 0.571**.
top-k + s1 vs s1: +0.046 [-0.011, +0.112] (bootstrap over datasets, not significant, best of 4 rules); all of it from
the 3-D sets (+0.106: atom 0.66 -> 1.00, chainlink 0.56 -> 0.89, mk4 0.82 -> 0.99; mk3 -0.08), none on 7-16-D
(-0.006). Averaging every pair fails (ecoli 0.74 -> 0.04): focus is essential. Next if pursued: a transformer that
learns which planes to trust (plane tokens) and tests on more high-D data.

### Dec 20 ~10:50 Asher's every-pair idea, TRAINED (planes_model.py, planes2_model.py; results/eval_planes*.md)
s1 frozen; a focus transformer reads one token per plane (feature pair, all-features plane) and sets trust; trusted
planes vote. Full version adds 4 blur levels per plane (one mean-shift step), variance shape per plane and a final
point transformer (gated). Two design fixes needed: a near-one-hot start froze the trust; then a dial shut the pairs
out before the picker learned -> mix dial + even softmax + the picker's own loss. 4 h each on a 4090.
Validation pair loss: full 0.130 vs s1 0.142 (-8%); simple 0.143 (worse). DEV clustering accuracy (15 sets, 3+ feat.):
- s1 0.531; hand rule top-k + s1 0.571 (+0.040, n.s.); FULL 1/2/3/4 h: 0.545 / 0.533 / 0.505 / 0.557 (+0.027
  [-0.017, +0.071], n.s.; 7-16-D 0.286 vs 0.273); SIMPLE 4 h: 0.529 (+0.000).
Lesson: an 8% better validation loss on synthetic puzzles did not become a reliable dev gain; checkpoint scores swing.
Full > simple (blur + variance + final transformer help) but neither beats s1 or the hand rule clearly.

### Dec 20 ~13:00 Asher's PIPELINE (combo: graphs -> per-dimension blur + weight -> pick technique -> cluster)
pipeline_model.py (Planner: plain transformer over one histogram token per dimension -> blur width + weight per
dimension; trained 2 h through frozen s1), picker.py (5 techniques on the transformed sample; HistGradientBoosting
predicts each one's ARI from planner summary + s1 stats; trained on 6,000 synthetic puzzles only).
Training: the planner switched itself almost off (mean blur 0.000-0.002, weight spread ~0.02): changing the data did
not help s1 on synthetic puzzles. Synthetic held-out: always s1 0.885, picker 0.879, oracle 0.899.
DEV (all 71 sets, 3 x 400 + NN): s1 0.558 | pipeline + s1 0.569 (+0.010 [-0.002, +0.030]; higher-D +0.021) |
**PIPELINE + PICKER 0.583 (+0.024 [-0.002, +0.057]; higher-D +0.041)** | oracle best technique 0.720.
Picker on dev: s1 163, spectral 18, k-means 17, HDBSCAN 10, GMM 5 (of 213). Best dev result of the day; the
headroom is in choosing the technique (oracle +0.16), not in new architectures -> next: a better picker.
Ops: box 6 restart/kill bugs (pkill/pgrep matching its own ssh command line; scale bug in the transform caught by the
smoke test: s1 inputs are a sample of a dataset scaled as a whole, keep the sample's own centre and spread).

### Dec 20 ~13:20 Asher's "blur -> heat map -> hills" idea: perfect-blur ceiling (proto/blur_oracle.py, no training)
Mean shift (points climb to the top of their hill of the blurred density) on all 71 dev sets, 3 x 400 + NN.
Rule-of-thumb blur 0.339; best fixed blur 0.409; **perfect blur per dataset (oracle of 6) 0.518** (2-D 0.588,
higher-D 0.449) vs s1 0.573, HDBSCAN 0.580. Choosing the blur is worth +0.18 over the rule, but one global blur +
hill-climbing tops out below s1: mixed densities and long/curved shapes. The learned part must also READ the heat map
(merge hills, handle density changes), i.e. the graphs / views models, not only choose the blur.

### Dec 20 ~13:40 Transformer start + classical polish (proto/refine_test.py, no training)
Gaussian mixtures (full / diag / spherical / tied) started from s1's groups, EM, best by BIC: dev 0.509-0.516 vs
s1 alone 0.571 (-0.06, significant); GMM from scratch 0.519; best of s1 and polished per dataset 0.619. The blob fits
wreck s1's rings and curves: negative. Site: new "Idea lab" section listing every Dec 19-20 idea and result.

### Dec 20 ~14:00 Ensemble experiments on the cached answers (box 1; pool: s1, big, gauss, ab_control, ens1-3, views_8h)
Dev split by family: half A (train/evolve) / half B (held out). 400 points, 8 views.
- **Transformer first guess (Asher; gate_test.py):** a 2-layer transformer over one token per model -> vote shares,
  trained by gradient descent on half A's pair labels. Half B: **0.615 vs fixed 50/50 split 0.575** (+0.039
  [-0.012, +0.103], 20 wins / 11 losses of 38, not significant); best single model per dataset 0.658. Shares on B:
  views_8h 49%, ens3 27%, ab_control 10%, big 7%, gauss 5%.
- Vote search by stability (no labels; weights_test.py), all 71 sets: 0.627 vs fixed 0.606, **+0.021 [+0.004,
  +0.042], significant**; oracle descent 0.655.
- Evolving pipelines (evolve.py): champion = gauss + ab_control, 1 view, cut 0.446: half A 0.668, **half B 0.596 vs
  the second test's winner 0.576 (cost 2 vs 56)** and s1 + 8 views 0.566.
- Graphs model dev (800 pts): 1/2/3/4 h 0.612 / 0.552 / 0.601 / 0.579 (higher-D 0.564 at 1 h); views 0.566 / 0.591 /
  0.601 / 0.592. Fair control (big trained 8 h without views) stuck on box 66899082 (GPU rented by someone else).
- Blur + method picker (box 66998721): synthetic held-out: picker 0.848 < always-s1 0.864; dev results on that box,
  also waiting for its GPU.

### Dec 20 ~14:20 Views and graphs vs their FAIR control (box 66899082 came back; results verified, box deleted)
Control = big model, same puzzles + time, no views/graphs (800 pts). Control dev: 2/4/6/8 h 0.584 / **0.618** / 0.593 /
0.584 (big untrained at 800 pts 0.587; s1 at 400 pts 0.556). Views minus control: 2 h -0.017 [-0.069, +0.032], 4 h
-0.026 [-0.090, +0.023], 6 h +0.009 [-0.026, +0.046], 8 h +0.007 [-0.020, +0.037]. Graphs minus control: 2 h -0.032
[-0.118, +0.039], 4 h -0.039 [-0.092, +0.010]. **Neither idea helps; the apparent gains were the extra training.**
The control itself (extra training on the high-D-tilted mix + 800 sampled points) is the useful finding.

### Dec 20 ~14:45 Blur + method picker and evolving data (boxes 66998721 and 66992509 came back; verified, deleted)
- **Blur + method picker (blur_picker.py): dev 0.602 vs s1 0.563, +0.038 [+0.007, +0.077] -- SIGNIFICANT** (2-D
  +0.047, higher-D +0.030). Method-only picker +0.003. Oracle best method 0.722, best blur + method 0.770. Picks are
  mostly s1 with a per-dataset blur (no blur 37, 0.2: 34, 0.05: 25, 0.1: 23, 0.35: 21 of 213), some k-means / GMM.
  Picker trained only on 3,000 synthetic puzzles (on which it was slightly below always-s1: 0.848 vs 0.864).
  Strongest idea of Dec 19-20; candidate for the next pre-registered test (blur choice per dataset).
- Evolving data (evolve_data.py): champion recipe = s1's own mix; held-out half B after 60-min fine-tunes: 0.540 vs
  control recipe 0.556. No gain.

### Dec 20 ~17:45 FOURTH PRE-REGISTERED TEST (final4/; plan cbe5dfd pushed before the run, deviation 5 3beaf09)
19 real datasets (cytometry 3, scRNA-seq 5, CLIP image embeddings 6, mpnet text embeddings 5), 17 families, 3 x 800
points + NN, ARI on all points. OURS = blur + method picker on ckpt_vbig_control_q2 (dev 0.647).
- H1 vs GMM + BIC: -0.086 [-0.180, -0.005] **WORSE** (0.418 vs 0.504).
- H2 vs TabClustPFN: +0.034 [-0.119, +0.198] n.s. (0.385). H3 vs HDBSCAN: +0.130 [+0.049, +0.219] BETTER (0.288).
- H4 vs test-2 ensemble: +0.190 [+0.061, +0.317] BETTER (0.228). Claim rule (H1 and H2) NOT MET.
By field: cytometry TabClustPFN 0.677 best; scRNA GMM 0.698; images HDBSCAN 0.540 / ours 0.529 (TabClustPFN 0.203);
text GMM 0.358. Main model alone 0.256 -> with picker 0.418. Biggest losses: BBC News 0.017 (GMM 0.574), EuroSAT
0.028 (0.242). Paper: new Section 7, title "Four Pre-Registered Evaluations", conclusion rewritten.

### Dec 20 ~18:45 FIFTH PRE-REGISTERED TEST: GMM-first hybrid (final5/; data list 2b4836c, plan 3f11f6f, data 2f2060b)
Hybrid = GMM + BIC and the test-4 method on the same sample; a gradient-boosted switch (trained on the training pool +
fresh synthetic, 240 problems) keeps ours only if it predicts ours is better. Dev: 0.656 vs ours 0.645 vs GMM 0.499.
Test 5 (11 real + 40 fresh synthetic shapes): H1 not worse than GMM on real: -0.049 [-0.178, +0.031] NOT SHOWN;
H2 better than GMM on shapes: +0.235 [+0.147, +0.323] BETTER (0.855 vs 0.619); H3 n.s. Claim (H1 and H2) not met.
Switch kept GMM on 9/11 real sets (ties); chose ours on rice (0.423 vs 0.309) and kumar2014 (0.143 vs 0.797: the one
bad call that decides the average). Hybrid vs ours alone on real: 0.163 vs 0.077; vs TabClustPFN 0.149, HDBSCAN 0.117.
All methods low on real (most sets have 43-102 groups). Paper: Section 8, title "Five Pre-Registered Evaluations".

### Dec 20 ~19:35 SIXTH PRE-REGISTERED TEST: hybrid replication (final6/; list 894d3a4, plan 21faa95)
12 real datasets with 2-20 groups (stoeckius and wos dropped before the run) + 40 fresh shapes. Primary = hybrid v1
(dev 0.656 > v2 0.648). H1 not shown, H3 WORSE: -0.043 [-0.099, -0.004] on real (0.163 vs GMM 0.206); H2 better
+0.291 [+0.198, +0.380] on shapes (0.827 vs 0.536). v2: real 0.168, shapes 0.830. Costly switches to ours on
forest_type (0.095 vs 0.391), sdss (0.000 vs 0.147), raisin, avila. Conclusion over tests 5-6: on real data always
use GMM; our models for shape-like data. Paper: replication paragraph in Section 8; title "Six".

### Dec 21 ~08:30 Overlap fine-tune and Asher's five-experts model (boxes 67051276, 67064178; pulled + verified, deleted)
Dev check only (proto/overlap_check.py, gate written in that file before the runs): 36 spent real sets of tests 4-6
with at most 20 groups, 20 spent test-6 shapes, the dev sets; one 800-point sample; model alone, no blur or picker.
- **Overlap fine-tune** (train_overlap.py, 4 h on overlapping many-group blobs + shapes + pool tables): real 0.183 ->
  best 0.364 (q1 0.354), shapes 0.785 -> 0.789-0.818, groups found / true 0.32 -> about 1 (the collapse is fixed).
  Gate **FAIL**: real stays below GMM + BIC (0.404).
- **Five experts (Asher)**: shape transformer + GPU Gaussian mixture + sphere mixture + shared neighbours + graph
  communities, each rescaled by a learned stretch and shift (restart after the first 30 min showed the gate could not
  read the graph expert's raw numbers; run1_uncalibrated/ kept), mixed per pair by an attention gate, 4 h on a balanced
  six-family mix. Best checkpoint by the gate rule, ckpt_full_q1.pt: **real 0.448 vs GMM 0.404, shapes 0.800 vs old
  model 0.785 -> gate PASS.** Other checkpoints real 0.349-0.422. Experts alone (real / shapes): graph 0.419 / 0.315,
  sphere 0.314 / 0.362, bells 0.198 / 0.143, neighbours 0.019 / 0.017 (finds hundreds of groups; only useful as a
  signal). Biggest wins over GMM: cifar10 0.80 vs 0.37, dbpedia 0.62 vs 0.30, optdigits 0.73 vs 0.50, koh2016, reddit.
  Still bad: kumar2014, rice, raisin, sdss, mice_protein.
- Not a claim: the checkpoint was chosen on these same (spent) sets, one sample, no interval; and the graph expert
  alone is nearly as good on real data. -> **Test 7** (final7/): fresh data, plan committed before any data, with the
  graph expert alone as a control (H3).
- Ops: neither box's stop timer fired (both billed idle for hours, about $4); neither box had proto/results/ (the
  check would have crashed on save; made by hand). Vast's /api/v0/instances/ list is deprecated (use v1).

### Dec 21 ~09:30 SEVENTH PRE-REGISTERED TEST: Asher's five-experts model (final7/; plan c0d8d2c, data cd2a15e)
14 fresh real datasets (5 image CLIP, 5 text mpnet, 4 tables; turkish_music dropped by the leak check, tweet_topic
deduplicated) + 40 fresh shapes. FULL = ckpt_full_q1.pt alone. 3 x 800 points + NN, paired bootstrap.
- H1 better than GMM + BIC on real: **+0.000 [-0.075, +0.082], not significant** (0.256 vs 0.256). H4 (not worse,
  margin 0.05) not shown.
- H2 better than GMM on fresh shapes: **+0.220 [+0.137, +0.304] BETTER** (0.871 vs 0.651).
- H3 better than its own graph expert alone on real: **+0.098 [+0.026, +0.200] BETTER** (0.256 vs 0.158): the gate
  adds real value over its best part (the dev check's near-tie with the graph expert did not hold on new data).
- Claim rule: main claim NOT met; "the gate adds more than its best expert" MET.
Secondary: TabClustPFN 0.223 / 0.590, HDBSCAN 0.161 / 0.680, old model 0.151 / 0.901 (best on shapes), sphere expert
0.217. The dev win over GMM (0.448 vs 0.404) did not replicate: it shrank to a tie, as expected when the checkpoint is
picked on the same data. Three text sets (emotion, imdb, pubmed_rct) are near 0 for every method (sentiment / sentence
role is not cluster structure in mpnet space). Ours wins arxiv11 (0.46 vs 0.31), room_occupancy (0.71 vs 0.30),
forest_fires_dz, land_mines; GMM wins rt_iot (0.60 vs 0.31), tweet_topic (0.35 vs 0.19), horses_humans,
rock_paper_scissors. First pre-registered test where a learned model is level with GMM on real data (tests 5-6:
-0.049, -0.043) while far better on shapes.

## Dec 21 ~12:00 Bells check (why the GMM expert is weak alone; dev only, spent sets of tests 4-7)
proto/bells_check.py, one 800-point sample per set, real sets of tests 4-7 (<= 20 groups). Real ARI:
GMM + BIC (sklearn) 0.368 | bells as used in ckpt_full_q1.pt 0.150 | bells raw (before the learned rescaling) 0.315 |
bells fixed (experts_full.gmm_best: k 1..10, 2 starts, reg 1e-4, best k only) 0.314 | FULL 0.388.
- The learned rescaling broke the expert: 22 of 50 real sets collapse to one group after it (0.315 -> 0.150).
- The GPU mixture itself is still below sklearn's (0.315 vs 0.368); copying the recipe (gmm_best) did not close it,
  so the gap is in the fit (k-means++ seeds + 30 EM steps vs sklearn's full k-means start + up to 100 EM steps).
- So the gate never had a GMM as good as the baseline to choose. Next: a GPU mixture that matches sklearn, no
  per-dataset rescaling on it, and a whole-dataset "hand it to GMM" option.
Ops: run_on_vast.sh uploads all of proto/ (6.5 GB: old checkpoints + evolve cache) at ~2 MB/s; took the box over by
hand and uploaded only the two checkpoints the check needs (3 min). Cost ~$0.27; box 67165267 deleted, verified.

## Dec 21 ~12:15 Asher's HARD PICKER (pick one method per dataset, argmax, no mixing): CV gate PASS
picker/PLAN.md (plan + pre-mortem + gate committed 59f2c40 before the run), picker/pick.py, results/cv.md.
Options: real sklearn GMM + BIC, the same on directions (SPHERE), HDBSCAN, the shape transformer (ckpt_vbig_control_q2),
kNN-graph communities. Clues (no labels): per method groups / largest share / noise / silhouette / stability on a
500-point resample; agreement between all pairs; data shape. One gradient-boosted regressor per method predicts its
ARI relative to the mean; argmax. 2,908 practice problems (spent real sets of tests 4-7 whole + group subsets, dev
sets, 617 pool tables, 569 synthetic); leave-FAMILY-out 5-fold CV.
- **Whole real sets (50, one vote each): picker 0.401 vs GMM 0.357, +0.045 [+0.011, +0.078] -> gate PASS.** Perfect
  pick 0.455. Synthetic 0.914 vs GMM 0.610 (shapes model alone 0.917).
- Big wins: cifar10 0.817 vs 0.527 (graph), rice 0.673 vs 0.309 (shapes), room_occupancy 0.747 vs 0.303, dbpedia
  0.434 vs 0.262, kumar2014 0.962 vs 0.797. Big misses: rt_iot 0.210 vs 0.603 (picked shapes), forest_fires_dz 0.175 vs
  0.383 (picked graph), sdss / horses_humans / coil20 (left 0.3+ on the table).
- Run took 2 min (sklearn GMM on 800 points is fast); total box cost ~$0.06. Box 67169832 deleted, verified.
- Deviation: 31 synthetic problems skipped (clusterability/prior2.py not uploaded).
- Not new as an idea (clustering algorithm selection by meta-learning: De Souto 2008, Ferrari & de Castro, ML2DAC,
  AutoML4Clust, ClustRecNet 2025). Possible contribution: a fresh-data pre-registered win over GMM on embeddings.
Next: test 8, pre-registered, fresh real sets not in picker/results/practice_sources.json nor their relatives.

## Dec 21 ~13:05 Picker v2 (closer look at each method's output): adopted
picker/results/cv_v2.md. Same problems and folds as v1. Whole real sets: **v2 0.410 vs GMM 0.357, +0.053 [+0.020,
+0.086]**; v1 0.398; v2 - v1 +0.012 [+0.002, +0.023] -> v2 adopted by the pre-written rule. Biggest v2 fixes:
forest_fires_dz 0.175 -> 0.380, raisin 0.134 -> 0.235, pendigits, stl10, imagenette. Still wrong: rt_iot (picks
shapes, 0.21 vs GMM 0.60), horses_humans, coil20 (graph 0.87 available, gets 0.59).
Ops: two bad boxes (67171688: 50 KB/s upload; 67173934: direct SSH port blocked, proxy then timed out), both deleted,
IPs avoided (~$0.25 lost). Launcher fixes: SSH falls back to Vast's proxy, else gives up and deletes; PULL globs no
longer expand on the Mac (set -f). Box 67176872 deleted, verified. Credit $13.07.
Test 8 data list frozen before any download: final8/DATASETS.md (8aed393), 32 fresh real sets + reserves.

## Dec 21 ~14:00 Leak check fixed (for test 9 on; tests 7-8 keep the old frozen rule)
realpool/leak_check.py check_table(): the old column test, run with a big NEW table on one side (tests 7-8), let a
dense continuous column (e.g. 58,509 rows) "contain" almost any small pool column by chance. Fix: ignore columns
holding > 2% of all 4-decimal values in their range; need >= 2 matching columns (or one with >= 100 values); identical
rows only for >= 3 columns. Validation: known copies (realpool/cache_banned) caught 8 of 26 by both old and new rule,
none lost (the other 18 were banned by name, not detectable numerically). Random tables shaped like the ones tests 7-8
dropped: old rule 36 false hits (58,509 x 48 vs 200 pool tables), new rule 0 of 618. Test 8 lost dry_bean,
sensorless_drive, codon_usage, anuran_species, crop_mapping, daily_sports to the old rule (likely all false).

## Dec 21 ~15:00 EIGHTH PRE-REGISTERED TEST: Asher's hard picker -- CLAIM MET (H1 borderline)
final8/ (data list 8aed393, plan 4c0738f, data frozen 777df02; all before any model run). 29 fresh real sets (14 image,
10 text, 5 table) + 40 fresh shapes; 3 x 800 points + NN; ARI on all points.
- **H1 picker vs GMM + BIC, real: 0.418 vs 0.376, +0.042 [+0.0003, +0.088] -> better (borderline).**
- **H2 shapes: 0.865 vs 0.595, +0.270 [+0.178, +0.371] -> better.**
- **H3 vs ClustRecNet (published picker, its own recipe): 0.418 vs 0.214, +0.203 [+0.144, +0.263] -> better.**
- Secondary: TabClustPFN 0.263 real / 0.556 shapes; HDBSCAN 0.238; graph 0.313; sphere 0.365; shapes model 0.145;
  perfect pick 0.457. Wins 15 / loses 11 / ties 3 vs GMM. Biggest wins: whu_rs19 0.789 vs 0.431, language_id 0.836
  vs 0.464, hcv 0.577 vs 0.313, mtop_domain 0.663 vs 0.427, scene15 0.562 vs 0.360. Biggest losses: fashion_master
  0.364 vs 0.466, kather2016, brain_tumor_mri, libras, galaxy10.
- First pre-registered test in eight where a learned method beats GMM on fresh real data. Deviations: 6 tables lost
  to the (since fixed) leak check, 2 MedMNIST sets unobtainable (Zenodo 403), all in final8/DEVIATIONS.md.
Cost of test 8 incl. prep and failed boxes ~$1.40; credit $12.37; no boxes running.

## Dec 21 ~21:25: picker v4 passes its gate (picker4/results/cv4.md)
Leave-family-out CV, 106 held-out whole real sets: v4 (11 options, ~6,900 practice problems incl. 27 new sets x 3
embeddings) 0.419 vs GMM 0.347 (+0.072 [+0.044, +0.100]) vs v2 recipe 0.379 (v4 - A +0.040 [+0.022, +0.056]).
The gain comes from the six new options (Leiden, spectral, k-means, Ward, UMAP+HDBSCAN, UMAP+GMM); more data alone
+0.009 (n.s.). Learning curve flat after 50% of families. Next: pre-registered test 9 on the frozen test-9 half.

## Dec 22 ~03:30: TEST 9 (pre-registered, fresh data): picker v4 beats GMM clearly, beats v2 and ClustRecNet
32 fresh real datasets (14 image, 12 text, 6 table; from a random family split made before any download) + 40 shapes.
H1 v4 vs GMM real 0.300 vs 0.244, +0.056 [+0.019, +0.094] **better** (test 8 was borderline: lower end +0.0003).
H2 shapes 0.890 vs 0.566 +0.325. H3 vs ClustRecNet 0.141, +0.158 [+0.111, +0.213]. H5 v4 vs v2 0.250, +0.050
[+0.017, +0.085] **better**. TabClustPFN 0.219 / 0.547 (run afterwards, DEVIATIONS 9). Perfect pick 0.369.
Caveat: Leiden alone 0.299 on real (ties the picker there) but 0.406 on shapes; in test 8 the best single method was
GMM. The picker = the best single method on real data without knowing which in advance, and far better on shapes.
Prep problems (all in DEVIATIONS.md, none touched labels/scores): HF rate limit (429) -> direct file downloads; loader
bugs rebuilt in place (gas, ccmt, cretan, rvl_cdip, cnmc); bdd100k unobtainable (images missing in repo). Cost: box 1
$1.31, box 2 $0.43, box 3 $3.93 (download trouble; ran 5.5 h).

## Dec 22 ~09:20: picker v5 gate (picker5/results/cv5.md) and test 10 set up
Goal: beat Leiden alone, which tied v4 on test 9. v5 = v4's options, clues and practice file, with pairwise models
(ARI_i - ARI_j for every pair) and ONE vote over a dataset's 3 samples. Leave-family-out CV, v4's folds (V0
reproduced cv4's 0.419): V3 pairwise + vote 0.428, +0.009 [+0.001, +0.018] over v4, +0.041 [+0.016, +0.071] over
Leiden alone (0.387). Adopted by the fixed rule. Small gain; v4's pick flipped between samples on 75% of sets, the
vote fixes that but adds only +0.004. v4 also beat Leiden in CV (+0.032) and tied it on fresh data, so CV is weak
evidence here. Box $0.11 (a first box never started, $0). Test 10: 54 new candidates + 7 never-run test-9 reserves,
random order seed 10 (b2086a5), 16 image / 16 text / 8 table + 21 reserves; pre-registration e86ed56 (H3: v5 beats
Leiden alone). 40 shapes, seeds 10000-10041.

## Dec 22 ~12:10: TEST 10 (pre-registered, 40 fresh real sets + 40 shapes): v5 ties both GMM and Leiden on real data
H1 v5 vs GMM real 0.308 vs 0.285, +0.022 [-0.004, +0.051] not shown (first miss since test 7); H2 shapes 0.898 vs
0.641 +0.257 better; H3 vs Leiden alone 0.286, +0.021 [-0.013, +0.060] not shown; H4 not worse holds; H5 vs v4
+0.003 n.s. v5 has the highest real-data mean of every method but no significant lead. Amendment 1 (secondary): v5
beats choosing by silhouette (+0.156 [+0.111, +0.202]), Calinski-Harabasz (+0.071), Davies-Bouldin (+0.186),
stability (+0.057 [+0.020, +0.091]); agreement +0.022 n.s. on real but +0.244 on shapes. AMI: v5 vs GMM +0.038
[+0.019, +0.056]; vs Leiden 0.000. ClustRecNet 0.126, TabClustPFN 0.219, perfect pick 0.379. Deviations: pucrio
(offline), cic_ids2017 (leak check, likely false positive), mic21 (>20 GB) replaced by reserves by rule. Box ~$1.2.
Next (Asher): picker v11 = cautious picks + attention picker with a goes-bad head per method, practice incl. test 10.

## Dec 22 ~13:25: picker v11 (Asher's ideas: punish wrong guesses, attention with goes-bad heads) fails its gate
picker11/results/cv11.md: none of cautious pairwise (-0.003 vs v5), Leiden-anchored (-0.017, worse), attention +
bad heads (-0.010) beat v5; v5 stays. Practice now includes test 10's 40 sets (1,044 problems).

## Dec 22 evening: ML2DAC (exploratory), clue ablations finished, paper rewritten around the picker
- ML2DAC (pinned main commit 1e12f84, shipped meta-knowledge, README "paper" preset, 100 trials / 300 s per sample) on
  test 10's exact 240 samples, run after test 10's results: real 0.144 vs v5 0.308 (-0.164 [-0.221, -0.110], 6 won /
  33 lost), shapes 0.382 vs 0.898. Chose silhouette on 91/120 real samples; median 18 groups. final10/ML2DAC_EXPLORATORY.md.
- extras5 (dev CV): index pickers silhouette 0.266, CH 0.377, DB 0.237, stability 0.363, agreement 0.399 vs v5 0.428.
  Clue ablations: no group matters alone (all |change| <= 0.005, none significant) -> clues are redundant.
- Box: 16-core Alberta, about 1 h, $0.12 incl. bandwidth (credit $4.89). The first cheap offer vanished ("rent failed").
- Paper: new title "Picking One Clustering Method per Dataset: Ten Pre-Registered Tests on Data Its Designers Never
  Saw"; 8-page main text on the picker (4 claims), tests 1-7 + the clusterer in appendices; old version kept as
  paper/paper_v3_nine_tests.tex. Corrected claim: on shapes the picker MATCHES the shape clusterer alone (0.898 vs
  0.884); the honest claim is near the top on both real and shapes (mean 0.60 vs best single 0.49).
