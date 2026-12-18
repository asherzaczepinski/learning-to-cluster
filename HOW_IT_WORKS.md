# How "learning to cluster" works

## The one-sentence idea

Instead of hand-designing a clustering algorithm (k-means, DBSCAN, ...), generate millions of fake datasets where you
*know* the right grouping, and train a transformer to look at the points and output the grouping. After training, it
clusters a brand-new dataset in a single forward pass, with no per-dataset fitting.

It's the same trick as GPT: GPT never gets told the rules of grammar, it just sees enough text that it learns them.
Here the model never gets told "clusters are dense blobs" or "follow the curve"; it sees enough examples that it learns
what people mean by a cluster.

People call this **amortized clustering** (you pay the cost once, during training, and then every new dataset is
cheap) or a **prior-fitted network (PFN)** (the "prior" is the random generator of fake datasets; the network fits it).

## The pipeline

```
random puzzle generator  ->  points (x, y)  ->  transformer  ->  N x N matrix of P(same cluster)  ->  clusters
   (knows the answer)                          (no positions)                                     (graph cut)
```

### 1. The puzzle generator (the "prior")

This is the most important part, and it's where your taste goes. Whatever you generate is what the model believes a
cluster is. `proto/data.py` makes scenes out of blobs, stretched blobs, arcs, rings, lines, spiral arms and waves, plus
the famous hard layouts (concentric rings, two moons, interlocking spirals), plus random background noise. Every point
is tagged with the shape that made it, so the right answer is known.

If the generator never makes a certain kind of cluster, the model has no reason to find it. That's why
`evaluate.py` includes a "never-seen shapes" test (filled squares, triangle outlines, crosses).

### 2. The transformer, with no positional encoding

Each point is a token. Its "embedding" is its coordinates (plus sine/cosine features of them, so attention can see fine
local detail). There is **no positional encoding**, because the order of the points means nothing: shuffle the input and
the output just shuffles the same way. (A transformer without positions is a *set* function. The Set Transformer paper
in 2019 made this idea famous.)

Self-attention is the reason a transformer suits clustering: in every layer, every point looks at every other point and
decides how much to listen to it. Early layers can learn "my neighbors"; later layers can chain that into "everyone
connected to me through a path of neighbors", which is exactly how you'd trace a spiral arm.

### 3. Predict pairs, not labels

The obvious output would be "point 7 is in cluster 2". That breaks immediately: cluster names are arbitrary. If the truth
says {A, B} = cluster 1 and the model says {A, B} = cluster 2, it's right, but cross-entropy says it's wrong. This is
called **label switching**.

The fix used here: for every *pair* of points, predict the probability they belong together.

    S_ij = P(point i and point j are in the same cluster)

Pairs have no naming problem, and nothing fixes the number of clusters in advance. The model makes a vector u_i for each
point, and S_ij is the cosine similarity of u_i and u_j, scaled and squashed by a sigmoid. Training loss is plain
binary cross-entropy over all pairs. A second tiny head predicts "is this point noise?".

(TabClustPFN, the closest paper, handles label switching differently: it outputs per-point labels and trains with
a differentiable version of the Adjusted Rand Index, which doesn't care about names.)

### 4. Turn the matrix into clusters

`S` is a weighted graph: strong edges between points that belong together. To read off clusters, the prototype merges
groups (average linkage) as long as the average "same cluster" probability between them stays above 1/2. The number of
clusters falls out on its own, including "just one cluster".

### 5. Train on an endless stream

Every training batch is freshly generated, so the model can't memorize a dataset. It has to learn the general skill.
On an M4 MacBook, the 1.2M-parameter prototype runs about 10 steps per second (32 puzzles of 64 to 320 points each).

## Why it might beat the classics

- **k-means** assumes round blobs, and you have to tell it K.
- **DBSCAN/HDBSCAN** follow density, so they handle any shape, but need a density setting and struggle when clusters
  have very different densities or touch.
- **A learned clusterer** can, in principle, learn *when* to act like k-means and when to act like DBSCAN, from the
  context of the whole dataset. That "pick the right strategy automatically" ability is the real prize.

## Why it might not

- **It only knows what the generator taught it.** Real data (customer records, gene expression, text embeddings) looks
  nothing like 2-D blobs and spirals. The hardest research problem here is designing a prior rich enough to cover real data.
- **Attention is N^2.** Every point attends to every other point, so 1,000 points means 1,000,000 attention scores per
  head per layer, and the pair matrix is N^2 too. Clustering 1 million points this way is out of reach without tricks
  (inducing points, linear attention, chunking).
- **"Correct" is fuzzy.** Two touching blobs: one cluster or two? Your generator's answer becomes the model's opinion.
- **The classics are strong.** A large 2026 benchmark (CLUBench) found that tuned deep-learning clustering methods
  were, on average, not significantly better than plain k-means and spectral clustering.
