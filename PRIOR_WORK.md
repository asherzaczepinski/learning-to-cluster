# What's already been done

Checked Dec 17, 2026 against the arXiv pages themselves. The ChatGPT chat named real papers (good sign), with one
mix-up: arXiv 2410.24050 is a different paper; "Leaner Transformers Can Easily Learn to Cluster" is arXiv 2610.09760.

## Short version

| Sub-idea | Status |
|---|---|
| Train a network on synthetic datasets so it clusters new data in one pass, with unknown K | **Done, several times** (DAC 2019, NCP 2020, Cluster-PFN 2025, TabClustPFN 2026) |
| Predict a pairwise "same cluster" matrix S_ij with attention, then cut it into clusters | **Done** (Attention-Based Clustering, 2020). TabClustPFN's loss is also pairwise. |
| Prove transformers can *run* k-means internally | **Done** (ICML 2026 + NeurIPS 2026, IBM group) |
| Learned clustering that outputs a whole **hierarchy**, trained PFN-style on synthetic data | **Open as far as we could find.** Related: learned linkage rules (Yadav 2019, Hi-LANDER 2021, NN-linkage 2026) |
| Learned clustering that reliably says **"there are no clusters"** (K=1), benchmarked against statistical clusterability tests | **Open as far as we could find.** TabClustPFN excludes K=1 entirely; others include it but never report it separately. |
| Scaling to huge N (100k+ points) | Partly addressed (inducing points, kNN subgraphs); still a real limit |

## The closest papers

### TabClustPFN (Zhao, Wang, Tan, Zhang; arXiv 2601.21656, 2026) — the current state of the art
- Trains on about 5.1M fresh synthetic datasets: 500 to 1000 points, 2 to 64 dimensions, 2 to 10 clusters.
  Prior: overlapping Gaussian mixtures, and Gaussians warped through random invertible networks (curvy clusters).
- Encoder starts from TabICL (a pretrained tabular transformer, width 512). Learnable cluster **prototypes**
  cross-attend with the points; points are assigned by cosine similarity to prototypes. A second network looks at the
  result for every K from 2 to 10 and picks K.
- Loss: **SoftARI**, a differentiable Adjusted Rand Index built from pairwise co-assignments, so cluster names don't matter.
- Compute: 4x RTX 5090, about **92 GPU-hours**, 10,000 steps of 512 datasets.
- Results: best median rank across 44 real tabular datasets vs 31 methods, but **not statistically significantly
  better** than well-tuned agglomerative clustering or k-means. Clearly beats the older learned clusterers (DAC, NCP).
- Stated limits: N up to 1000, D up to 64, K up to 10; accuracy drops out of distribution; no noise handling; K=1 excluded.
- Code: https://github.com/Tianqi-Zhao/TabClustPFN

### Cluster-PFN, "Transformers can do Bayesian Clustering" (Bhaskaran, Viering, TU Delft; arXiv 2510.24318)
- Trains only on Gaussian mixtures (K from 1 to 10, 100 to 500 points, 2 to 5 dimensions), one L40 GPU, about 40 GPU-hours.
- Outputs per-point probabilities and a probability for each K. Picks the right K far more often than BIC
  (e.g. 64% vs 42% on easy 2-D data), and is about 50x faster than variational inference.
- Weakness: only Gaussian blobs, so it inherits Gaussian-mixture blind spots.
- Code: https://github.com/pbhaskaran/Cluster-PFN

### Attention-Based Clustering, ABC (Coward et al.; arXiv 2010.01040, 2020) — closest to the pairwise idea
- A transformer outputs an n x n similarity matrix, trained with binary cross-entropy against the true same-cluster
  matrix, then spectral clustering cuts it (K from the eigengap). This is essentially the S_ij design in this folder's
  prototype. On Omniglot it beat DAC (NMI 0.874 vs 0.829).

### Older amortized clustering
- **Set Transformer** (Lee et al., ICML 2019, arXiv 1810.00825): attention over sets; clustering demo with K fixed at 4.
  Introduced inducing points (ISAB) to make attention O(n·m) instead of O(n²).
- **Deep Amortized Clustering, DAC** (Lee, Lee, Teh; arXiv 1909.13433): finds one cluster per pass, removes it,
  repeats. Unknown K, trained on 2-D Gaussian mixtures. ARI 0.971 on 3000 points / 12 clusters, 20x faster than the
  Bayesian baseline.
- **Neural Clustering Processes** (Pakman et al., ICML 2020, arXiv 1901.00409): assigns points one at a time; unbounded
  K; samples from the full posterior. Used for neuroscience spike sorting.
- **Learning to cluster with pairwise labels**: Hsu & Kira 2016 (arXiv 1511.06321), KCL 2018 (arXiv 1711.10125), MCL
  2019 (arXiv 1901.00544); face clustering with GNN link prediction (Wang et al. CVPR 2019, arXiv 1903.11306; Yang et al.
  CVPR 2019/2020, arXiv 1904.02749, 2004.00445), which scales to millions of points by only looking at local neighborhoods.

### "Can transformers run clustering algorithms?"
- **Transformer Circuits Can Realize Clustering Algorithms** (Clarkson, Horesh, Ito, Park, Ram; ICML 2026, arXiv
  2506.19125): a hand-built transformer whose layers *exactly* perform k-means steps; small tweaks give soft, spherical
  and trimmed k-means; a trained one-layer version beat plain k-means on unseen tasks.
- **Leaner Transformers Can Easily Learn to Cluster** (same group; NeurIPS 2026, arXiv 2610.09760): does it with a much
  smaller embedding and proves when training converges. Each model is tied to a fixed dimension and K.

### Benchmark reality check
- **CLUBench** (arXiv 2605.29933, May 2026): 24 algorithms, 131 real datasets (tabular, text, image). Tuned deep
  clustering methods showed no significant average advantage over the best classic methods (spectral, k-means).

### Hierarchy and "no clusters" (the open corners)
- Learned hierarchical: supervised exponential linkage (Yadav et al., ICML 2019, arXiv 1906.07859), Hi-LANDER (Xing et
  al. 2021, arXiv 2107.01319), NN-linkage (Nerem et al. 2026, arXiv 2610.07271). None is a PFN trained on random
  synthetic data that outputs the whole tree in one pass.
- Clusterability tests (is there any cluster structure at all?): Adolfsson, Ackerman & Brownstein, Pattern Recognition
  2019 (arXiv 1808.08317). We found no learned clusterer compared head to head against these.

Caveat: a literature search like this can miss things. Before calling anything "new", search again, read the related
work sections of TabClustPFN and ABC, and check the newest arXiv listings.
