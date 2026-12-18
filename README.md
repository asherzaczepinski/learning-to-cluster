# Learning to Cluster

**Paper draft:** [`paper/paper.pdf`](paper/paper.pdf), *Zoom In, Then Decide: Multi-Scale Amortized Clustering with a Calibrated Learned Clusterability Test* (Asher Zaczepinski, 2026). **Start here:** [`MORNING_SUMMARY.md`](MORNING_SUMMARY.md) for the latest results, [`RESEARCH_LOG.md`](RESEARCH_LOG.md) for everything. Code is MIT-licensed. Real benchmark data comes from [Gagolewski's clustering benchmarks](https://clustering-benchmarks.gagolewski.com) (`realdata/download.sh`).

Exploring the idea from the ChatGPT chat (Dec 17, 2026): **train a transformer on millions of random clustering
puzzles so it learns what a cluster is, then cluster brand-new data in one forward pass**, possibly beating k-means,
DBSCAN and friends without being told which one to act like.

| File | What's in it |
|---|---|
| `README.md` | The verdict: is it feasible, is it new, what to try (this file) |
| `HOW_IT_WORKS.md` | The tech, step by step, from a Calc BC + "built a GPT" level |
| `PRIOR_WORK.md` | Who has done what, checked against the actual papers |
| `proto/` | A working prototype you can run on this Mac (results below) |

## Verdict

**Feasible? Yes, very.** A small version trains on this MacBook in under half an hour and already competes with the
classic algorithms on 2-D data (see results). The real papers used roughly 40 to 90 GPU-hours on gaming or
data-center GPUs, which is about $50 to $200 of cloud time, not a supercomputer.

**New? The core idea is not.** Learned "amortized" clustering has a line of papers going back to 2019, and the
strongest (TabClustPFN, 2026) already trains on about 5 million synthetic datasets and does well on real data. The
specific "pairwise same-cluster matrix" design was published in 2020 (Attention-Based Clustering). The ChatGPT chat
was right that this is a live research area, but it undersold how crowded the obvious version is.

**Where there's still room** (as far as a careful search could find):
1. **Hierarchy in one pass.** Output the whole tree (big groups that split into smaller ones), not one flat answer.
   Nobody seems to have trained a prior-fitted network on synthetic data to do this.
2. **"There are no clusters."** TabClustPFN can't even answer K=1. A learned model that reliably says "this is one blob,
   stop" and is benchmarked against the statistical clusterability tests would be a clean, publishable-sized result.
3. **Honest out-of-distribution tests.** Everyone reports accuracy on data that looks like their training generator.
   Systematically measuring what happens on shapes the generator never makes (the prototype's "never-seen shapes" test)
   is useful and underdone.
4. **Scale.** Getting to 100k+ points (attention is N²) with inducing points or local neighborhoods.

For a high-school research project, (2) or (3) is the sweet spot: small enough to finish on a laptop or a few cloud
GPU-hours, and the comparison baselines are clear.

## Prototype results

25 minutes on the M4 GPU: 12,900 steps, about 413,000 random puzzles, 1.2M parameters. Scored on 50 fresh datasets
per column (250 points each), mean Adjusted Rand Index (1.00 = perfect). Full table: `proto/results/scores.md`;
pictures: `proto/results/gallery.png`.

| Method | Mixed shapes | + 10% noise | Two moons | Rings | Spirals | Never-seen shapes | Avg |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Transformer (ours)** | **0.95** | **0.89** | **1.00** | **0.99** | **1.00** | 0.96 | **0.97** |
| HDBSCAN | 0.79 | 0.83 | 0.77 | 0.46 | 0.94 | **0.99** | 0.80 |
| Spectral (given true K) | 0.83 | 0.70 | 0.46 | 0.45 | 0.79 | 0.95 | 0.69 |
| k-means (given true K) | 0.84 | 0.88 | 0.18 | 0.00 | 0.57 | **0.99** | 0.58 |

It also gets the number of clusters right far more often (e.g. 96% on rings vs 12% for HDBSCAN) and says "one
cluster" on 100% of single-blob datasets. **Read this with care:** apart from the last column, the test data comes from
the same generator it trained on, and HDBSCAN used its default setting. On never-seen shapes, HDBSCAN and k-means edge
it out. That gap is the honest weakness, and it's exactly what the published work worries about too.

## Run it yourself

```bash
cd ~/Desktop/"Learning to Cluster"/proto
../.venv/bin/python train.py --minutes 25     # trains, saves ckpt.pt (uses the M4 GPU)
../.venv/bin/python evaluate.py               # scores vs classics -> results/scores.md, results/gallery.png
```

The environment (`.venv`, Python 3.12, PyTorch, scikit-learn, matplotlib) is already set up in this folder.

## Research directions (Dec 17, 2026)

| Folder | Direction | Result so far |
|---|---|---|
| `clusterability/` | Learned "are there any clusters?" test, calibrated to 5% false alarms | v1 overfit its 7 training shapes (85% false alarms on new shapes). v2 (rich, shape-neutral prior, `prior2.py`) gets 25% on never-seen shapes vs 32-37% for classic tests, and 100% detection on moons/rings/spirals. Tables: `results/bench.md`, `results/bench2.md`. |
| `router/` | Asher's idea: transformer picks which classic algorithm to trust in each region | Local routing 0.84 vs global 0.80 (same net, same budget); matches the cheating single-algorithm oracle (0.86); beats LWCA 2018 (0.74). Table: `results/router.md`, map: `results/router_map.png`. |
| `zoom/` | Asher's zoom-in idea: rough groups, zoom into each, split only if the test is sure, merge neighbors | Multi-scale data 0.61 -> 0.96 ARI; average over 7 suites 0.92 -> 0.96; beats DipMeans-style splitting (0.54) and HDBSCAN (0.83). `zoom/results/zoom.md`. |
| `IDEAS_HIGHER_DIMENSIONS.md` | Lift into higher dimensions (kernel trick, Why Machines Learn) | Planned experiments. |
| `cloud/` | Run the paper's heavy experiments on a rented Vast GPU | `bash cloud/run_on_vast.sh` = dry run (prices only); `--go` rents (~$0.44 on a 4090). |

The localhost page (`.venv/bin/python site/server.py`, http://localhost:4317) shows all of this plus the live demo.
