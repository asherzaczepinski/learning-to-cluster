# Picker v11 (Dec 22, written before any v11 run): punish wrong guesses more; attention with a "goes bad" head per method

Asher's two ideas after test 10. Background (final10/RESULTS.md): v5 0.308 vs Leiden alone 0.286 on 40 fresh real sets
(+0.021 [-0.013, +0.060], not shown), vs GMM +0.022 [-0.004, +0.051] (not shown); shapes +0.257 (shown). Its lead over
Leiden was eaten by a few costly switches away from Leiden (phytoplankton 0.41 vs 0.58, osdg_sdg 0.10 vs 0.33): a
wrong switch costs more than a right one gains. Same 11 options, same clues, same hard pick (no mixing).

## 1. Practice data
v4's practice file (6,908 problems) plus test 10's 40 real sets, now spent (final10/data, checksums verified on the Mac
against final10/FROZEN_SHA256.txt): 3 whole samples + 24 subsets each (6 if 2-3 groups), all 11 options, the same
clues (pick11.py gen, which calls pick4.gen unchanged). Test 9's sets are gone (deleted with box 3).

## 2. Arms (all fixed now)
- **R0 = v5** (pairwise + vote), retrained on the same data and folds: the control.
- **A1 cautious pairwise:** for every pair, the 25th percentile (not the mean) of ARI_i - ARI_j, by quantile
  gradient boosting (v4's settings otherwise); an option's score is its mean pessimistic margin. A switch has to be
  likely to pay off, not just pay off on average.
- **A2 Leiden unless surely better:** stay with LEIDEN (the best single option in every CV so far) unless some
  option's pessimistic margin over LEIDEN is above 0; then take the largest.
- **B attention picker:** one token per method (its clues, agreement row) plus one data token; a 2-layer transformer
  (width 64, 4 heads, dropout 0.1) lets every method's token look at the others. Loss = **expected regret** (softmax
  probability on each method x how much worse it is than the best: a big miss costs a lot, a near tie almost
  nothing) + a **"goes bad" head per method** (probability that the method lands more than 0.10 ARI below the best;
  binary cross-entropy, weight 0.5). Pick = highest log p(pick) + log p(not bad), averaged over 5 seeds. AdamW 1e-3,
  weight decay 1e-4, 60 epochs, batch 256; inputs standardised on the training folds.
- B- (descriptive only, never chosen): B without the bad heads, to see whether the heads help.
All with the vote over a dataset's 3 samples (as v5).

## 3. Gate (stricter than v5's: CV flattered the picker against Leiden twice)
Leave-family-out GroupKFold(5) on the combined file, whole real sets one vote each (now 146: 106 + test 10's 40),
paired bootstrap 4,000. The best of A1, A2, B by mean is adopted for a test 11 only if **its interval vs R0 is above
0 AND its interval vs LEIDEN alone is above 0**, and shapes are not more than 0.01 below R0. Otherwise v5 stays and
the result is reported as is. Reported, never used to choose: test-10 sets alone, worst loss to Leiden, how often each
arm picks Leiden.

## 4. Pre-mortem
1. *The transformer memorises ~250 real families.* -> small model, dropout, 5-seed average, leave-family-out; B is
   adopted only through the same gate.
2. *Cautious = always Leiden = a tie, never a win.* -> the gate needs an interval above 0 vs Leiden; a tie fails.
3. *Test 10's sets dominate the comparison.* -> one vote per set; their own mean reported separately.
4. *Cost.* -> one GPU box: gen (~15 min) + train (~30 min); quoted before renting.

## Result (Dec 22 ~13:25, results/cv11.md): GATE FAIL, v5 stays
7,952 problems (1,044 from test 10's sets), 146 whole real sets held out by family. R0 (v5) 0.393, +0.034
[+0.013, +0.056] over Leiden alone (0.359). A1 cautious 0.390 (-0.003 [-0.009, +0.003]); A2 Leiden unless surely
better 0.376 (-0.017 [-0.035, -0.001], worse; picks Leiden 85%); B attention + bad heads 0.383 (-0.010
[-0.024, +0.001]); B- without heads 0.389. The bad heads made the worst loss to Leiden larger (-0.443 vs -0.342).
Shapes unchanged (0.91). Reading: punishing wrong guesses moves picks toward Leiden but gives up as much on good
switches as it saves on bad ones; the attention picker has too few real families to beat gradient boosting. On test
10's sets held out, v5 0.303 vs Leiden 0.286. Box $0.45 incl. a slow box cancelled ($0.2).
