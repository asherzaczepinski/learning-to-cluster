# Next steps (written Dec 17, 2026)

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
