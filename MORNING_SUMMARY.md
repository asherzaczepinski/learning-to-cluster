# Good morning: what happened overnight (Dec 17-18, 2026)

Site: http://localhost:4317 (start it with `.venv/bin/python site/server.py` if it's not running) ·
Paper: `paper/paper.pdf` (10 pages) · Full detail: `RESEARCH_LOG.md` · Next: `NEXT_STEPS.md` ·
GitHub (private): https://github.com/asherzaczepinski/learning-to-cluster

## The big results

1. **Universal model** (6.5M parameters, 5.8M practice puzzles of every type, 2-16 dimensions, trained on a rented
   RTX 4090): best on EVERY synthetic test. 2-D 0.97, multi-scale 0.97 in one pass, 3-16 dimensions 0.93
   (HDBSCAN 0.62), and it says "one cluster" correctly 100% of the time (HDBSCAN 10%).
2. **But on real benchmarks it was worse** than the narrower model (0.51 vs 0.64). Why: it learned "a cluster =
   a region separated by a gap", while real benchmarks often call touching regions separate clusters.
3. **Fix: a "definition switch"** (one input: gap vs component). Real 2-D: 0.51 -> **0.59-0.60** in two independent
   runs (+0.08 to +0.09, significant), now tied with HDBSCAN, no loss on synthetic data. The switch itself is worth
   +0.13 (same model, other setting).
4. **Zoom-in works on multi-dimensional data** (new 16-D "any clusters?" test). On top of the universal model it adds
   nothing, because that model already solves multi-scale data in one pass. Zoom-in = fix a model WITHOUT
   retraining it.
5. **Targeted 3-D fixes** (interlocked rings, touching balls): chainlink 0.00 -> 0.77, tetra 0.27 -> 0.98. Honest
   caveat: those shapes were added after seeing those datasets fail, so that gain is biased; on the other 13
   higher-D datasets there's no real change.

## Problems I hit (and fixed)
- The first universal model was lost: the download broke and my launcher deleted the rented machine anyway ($0.48).
  The launcher now checksum-verifies every file and refuses to delete if anything is wrong. The re-run worked.
- Miscounted the real datasets (said 12 higher-D / 68 total; it's 15 / 71). Fixed everywhere.
- Paper figures had drifted past the references. Fixed.

## Money
Vast: $10.66 left (spent tonight: $0.25 error bars + $0.48 lost run + $0.51 universal re-run).
Everything else ran free on your Mac at low priority (nice, 4 threads, one job at a time).

## Is it paper-worthy now?
Yes for a workshop + arXiv, with an honest story: zoom-in (significant, no retraining), the learned-test pitfalls and
fixes, and the universal model + definition switch. Next steps in `NEXT_STEPS.md`; biggest open item: real
higher-dimensional data, and getting a mentor to read the PDF.
