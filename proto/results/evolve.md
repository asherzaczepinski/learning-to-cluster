# Asher's evolving clustering pipeline, version 1 (no training per candidate): DEV data

Population 24, 30 generations; best third survives; mutation + crossover. Fitness = dev score on half A
minus 0.01 x log2(cost). Half B (other families) never used by evolution.

| Pipeline | dev half A (evolved on) | dev half B (held out) | cost |
|---|---:|---:|---:|
| winner of the second test | 0.665 | 0.576 | 56 |
| s1 + 8 views | 0.646 | 0.566 | 8 |
| **evolved champion** | 0.668 | 0.596 | 2 |

Champion genome: {"n": 400, "tta": 1, "cut": 0.4460502070949076, "noise": 0.5996254589319703, "spread": 1}  models: gauss 1.00, ab_control 0.85
