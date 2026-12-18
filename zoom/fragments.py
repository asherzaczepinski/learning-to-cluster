"""Selection-bias check: does the "any clusters?" test still keep false alarms
low on the PIECES the clusterer cuts out (not just on clean single clusters)?

We run the first pass on multi-cluster data, keep every produced group that is
>= 95% made of ONE true cluster (a true single-cluster fragment), and measure
how often the test says "split me". Then we set a fragment-calibrated "sure"
threshold (99th percentile of those scores).

    ../.venv/bin/python fragments.py
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "proto"))
sys.path.insert(0, os.path.join(HERE, "..", "clusterability"))
from data import task  # noqa: E402
from multiscale import multiscale  # noqa: E402
from prior2 import multi  # noqa: E402
from zoom import MIN_POINTS, Zoomer  # noqa: E402

Z = Zoomer()
r = np.random.default_rng(2024)
scores, sources = [], []
for i in range(900):
    kind = i % 3
    if kind == 0:
        x, y = multi(300, r)
    elif kind == 1:
        x, y = task(300, r, "scenes")
    else:
        x, y = multiscale(300, r)
    lab = Z.flat(x)
    for c in np.unique(lab[lab >= 0]):
        idx = lab == c
        if idx.sum() < MIN_POINTS:
            continue
        t = y[idx]
        t = t[t >= 0]
        if len(t) == 0:
            continue
        top = np.bincount(t).max() / len(t)
        if top >= 0.95:
            scores.append(Z.p_struct(x[idx]))
            sources.append(int(kind))
s = np.array(scores)
res = {
    "fragments": len(s),
    "false_alarm_at_current_sure_threshold": float(np.mean(s > Z.tau_sure)),
    "false_alarm_at_5pct_threshold": float(np.mean(s > Z.tau_merge)),
    "current_sure_threshold": Z.tau_sure,
    "fragment_calibrated_sure_threshold": float(np.quantile(s, 0.99)),
    "fragment_calibrated_5pct_threshold": float(np.quantile(s, 0.95)),
}
json.dump(res, open(os.path.join(HERE, "results", "fragments.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
