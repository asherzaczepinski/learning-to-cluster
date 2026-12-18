# Idea for later: lift the data into higher dimensions

Asher's note (Dec 17, 2026): for the warps and for the transformer itself, project points into higher dimensions to
find structure that's hidden in the original space, like *Why Machines Learn* (Anil Ananthaswamy, 2024) describes.

## The idea in one picture

Two concentric rings can't be split by a straight line in 2-D. Add a third coordinate z = x² + y² (distance from the
center, squared) and the inner ring sits low while the outer ring sits high: now a flat sheet separates them. That's
the **kernel trick** from the SVM story: a problem that's tangled in low dimensions often becomes simple after a
nonlinear lift into more dimensions. **Cover's theorem (1965)** makes this precise: patterns mapped nonlinearly into a
higher-dimensional space are more likely to become linearly separable.

## It's already hiding inside our transformer

1. **The input layer is a random lift.** Each point (x, y) enters as [x, y, sin(Bx), cos(Bx)] with a random 2x32
   matrix B: 66 dimensions instead of 2. These are **random Fourier features** (Rahimi & Recht, NeurIPS 2007), which
   approximate a Gaussian (RBF) kernel. So the model already starts by lifting every point into a higher dimension.
2. **Attention is a learned kernel.** Attention compares points by dot products of learned 128-dimensional vectors:
   a similarity measure in a space the network invents. (The 2020 paper closest to our pairwise design is literally
   titled "Attention-Based Clustering: Learning a Kernel from Context".)
3. **The router is kernel mixing.** Each classic algorithm's "same cluster" matrix is itself a kernel, and the router
   blends them point by point, the same structure as localized multiple kernel learning (Gonen and Margolin 2014).

So the "higher dimensions" view is a good way to explain *why* the model works in the paper's intro.

## Experiments to try

| # | Experiment | Question it answers |
|---|---|---|
| 1 | Turn the Fourier lift off, or use 16 / 64 / 256 features, and vary its scale sigma | How much does the lift matter, and how big should it be? |
| 2 | Replace the random matrix B with a learned one | Does learning *which* directions to lift into beat random ones? |
| 3 | Add explicit kernel features (x² + y², radius, angle) | Do hand-made lifts help rings and spirals? |
| 4 | **Warps in higher dimensions:** build shapes in 3-10 dimensions, bend/warp them there, then show the model the full data | Can it find clusters that only separate in high dimensions? |
| 5 | **Hidden clusters:** clusters that overlap when squashed to 2-D but are clearly apart in 5-D | Does a lift-then-cluster model beat clustering the 2-D view? (Classic tests and k-means should fail here.) |
| 6 | Any number of input dimensions: random projection to a fixed width (Johnson-Lindenstrauss) or one token per feature (TabPFN style) | One model for real data of any dimension. This is the biggest gap for a paper. |

## Watch out

More dimensions is not automatically better. In very high dimensions, distances between random points all become
about the same ("distance concentration", part of the curse of dimensionality), and irrelevant features can bury the
clusters. The lift has to be **selective**: lift in directions that reveal structure, ignore the rest. That's an
argument for experiment 2 (learned lift) over simply adding more random dimensions.

## Where it fits

- The clusterability test: a v3 prior with shapes warped in 3-10-D (experiments 4-6) is the natural next step, and it
  answers the reviewer question "does this only work in 2-D?".
- The router: experiment 5 is a great showcase, since a global algorithm choice fails when different regions hide
  their structure in different directions.
