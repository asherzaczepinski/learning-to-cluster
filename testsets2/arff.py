"""Minimal ARFF reader for the Barton benchmark files (numeric attributes + one nominal/numeric class)."""

import re

import numpy as np


def read_arff(path):
    attrs, rows, in_data = [], [], False
    for line in open(path, encoding="latin1"):
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        low = s.lower()
        if not in_data:
            if low.startswith("@attribute"):
                m = re.match(r"@attribute\s+('[^']*'|\"[^\"]*\"|\S+)\s+(.*)$", s, re.I)
                attrs.append((m.group(1).strip("'\""), m.group(2).strip()))
            elif low.startswith("@data"):
                in_data = True
            continue
        if s.startswith("{"):
            raise ValueError("sparse ARFF not supported")
        rows.append([t.strip().strip("'\"") for t in s.split(",")])
    return attrs, rows
