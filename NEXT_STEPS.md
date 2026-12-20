# Next steps (written Dec 17, 2026; updated Dec 19, late evening)

## Update after the size test (Dec 19)
- DONE: third pre-registered test (final3/): 31 full datasets up to 1M points. No claim holds. Ensemble on 400 points +
  nearest neighbour ties HDBSCAN (0.500 vs 0.505, CI [-0.155, +0.140]) at 0.4-2.2 s vs 22-279 s; the grid model is
  significantly worse than that (-0.141) and cannot run on large 16-feature data. Paper Section 8; title "Three ...".
- Weak spots it exposed: many small clusters (birch2 100 clusters: 0.036 vs HDBSCAN 0.995; 400 sampled points = ~4 per
  cluster) and the disk family (ours 0 on all five sets).

## Best next steps now
1. Let the sample grow with the data: e.g. cluster several 400-point samples (or a larger sample with the grid model in
   2-D only) and merge, so small clusters survive. Test on DEV data first (birch-like many-cluster synthetic sets).
2. Look at why the disk family scores 0 (one cluster? wrong split?) on dev copies, not the test sets.
3. More real datasets for the next pre-registered test (the weak point of tests 2 and 3).
4. Teacher/mentor read of paper/paper.pdf; arXiv endorser; pick a workshop deadline.

## Update after the overnight run (Dec 18)
- DONE: universal model (6.5M params, 5.8M puzzles, 2-16 dims) on a rented 4090. Best on every synthetic suite;
  real 2-D 0.511 (below the narrower model 0.637).
- DONE: definition switch (gap vs component). Real 2-D 0.588, tied with HDBSCAN and the specialist; the switch itself is
  worth +0.129. Trade-off: fixes touching regions, can merge small neighboring clusters (a1).
- DONE: zoom-in for 2-16-D data (16-D clusterability test, calibrated on 1,530 fragments). Adds nothing on top of the
  universal model (it already solves multi-scale in one pass); useful for clusterers not trained on multi-scale data.
- DONE: error bars for the clusterability test (5 seeds + 11 leave-one-family-out on Vast, $0.25).
- Paper: complete draft, `paper/paper.pdf` (no placeholders). Vast credit left: $10.66.

## Best next steps now
1. Real high-D data is the weak spot (universal 0.46, switch 0.43, high-D specialist 0.54). Look at which of the 12
   sets fail and why (PCA to 16 features? class labels that aren't clusters?).
2. Make the switch learnable from a few labeled examples (or predict the convention from the data) instead of fixed.
3. Repeat the universal + switch training with 2-3 seeds (about $1.50 on Vast) for error bars on the main model.
4. Get a teacher/mentor to read `paper/paper.pdf`; find an arXiv endorser; pick a workshop deadline.


Where the project stands: zoom-in (Asher's idea) + the learned clusterability test + Asher's router are working,
with significance tests on synthetic data and a real-data win over HDBSCAN (0.646 vs 0.589). Honest verdict: worth
publishing at workshop / student level after the steps below; not main-conference level.

## Must do before submitting anything (in order)

1. **Higher dimensions** (FIRST VERSION DONE Dec 17: see proto/results/hd.md; next: zoom + test in high-D, harder hidden clusters, error bars) (biggest gap; also Asher's *Why Machines Learn* idea, see `IDEAS_HIGHER_DIMENSIONS.md`).
   - Make the model accept any number of features: random projection to a fixed width, or one token per feature.
   - Build the training generators in 3-20 dimensions (warp shapes in high-D).
   - Add "hidden clusters": overlap in 2-D, separate in 5-D.
   - Test on a few real tabular datasets (e.g. scikit-learn's digits/wine embeddings).
2. **Repeat runs for error bars** (3-5 training seeds per model) + **leave-one-family-out** for the test.
   - Ready to go: `bash cloud/run_on_vast.sh` (dry run) / `--go` (about $0.44 on a 4090; Asher must OK spending).
3. **Router on scenes it never practiced on.** (DONE Dec 17: it does NOT beat the oracle on new scene types, 0.764 vs 0.801; needs a more varied mixed-scene training mix.) Its hard mixed scenes are in its own training mix. Build a held-out
   kind of mixed scene (different shapes, densities, spacing) and check it still beats the oracle.
4. **Fix the new clusterer's over-splitting** on real data (windows 0.82 -> 0.10, twodiamonds 0.99 -> 0.73).
   - Likely cause: trained to split overlapping Gaussians. Try a "convention" switch input (one lump vs one component),
     or calibrate the cut threshold on held-out synthetic data.
5. **Read closely and cite:** TabClustPFN, Cluster-PFN, TabK, Attention-Based Clustering, Dip-means, UniForCE,
   Gao-Bien-Witten (selective inference), Adolfsson 2019, Reunanen 2022, ACTGNN, LWCA, Gonen & Margolin 2014, MetaWCE.
   Write 1-2 sentences on how this work differs from each (most already in `PAPER_DRAFT.md`).

## Nice to have

- Context-aware zoom: result pending (`zoom/results/ctx.md`). If it helps, it becomes a paper section.
- Router + its own opinion as an extra expert (lets it beat its tools' ceiling on rings).
- Speed: zoom-in is ~6x slower than one pass; batch the zoomed groups.
- Bigger model / longer training on the rented GPU once the design is frozen.
- Figures for the paper: zoom examples, trust map, false-alarm bars, power curves, paired-difference plot.

## Paper plan

- Lead with zoom-in (biggest, clearest effect + significance), then the clusterability test (pitfall + fix +
  fragment calibration), then the router as a second contribution or a separate short paper.
- Venues: ISEF / Regeneron STS / JSHS now; Journal of Emerging Investigators after error bars; NeurIPS/ICML/ICLR
  workshop + arXiv after higher dimensions (~2-4 weeks of work). First-time arXiv cs.LG needs an endorser.

## How to run things

```bash
cd ~/Desktop/"Learning to Cluster"
.venv/bin/python site/server.py                 # the site: http://localhost:4317
cd zoom && ../.venv/bin/python paired.py        # zoom-in significance test (~15 min)
cd realdata && ../.venv/bin/python eval_real.py --v2   # 56 real datasets (needs realdata/download.sh first)
cd router && TEST=test_v2.npz ../.venv/bin/python eval_router.py
```
