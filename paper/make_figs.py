"""Figures for the paper that come from result files (cheap to run).

    ../.venv/bin/python make_figs.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
COL = ["#2F6FEB", "#E5407A", "#10A374", "#E89A0C", "#7B5CFA", "#0B9BBE", "#F2661F", "#5B6683", "#B8860B", "#8E44AD", "#16A085", "#C0392B"]


def training_curves():
    p = os.path.join(ROOT, "proto", "ckpt_universal_hist.json")
    if not os.path.exists(p):
        print("no universal history yet")
        return
    hist = json.load(open(p))
    kinds = [k for k in hist[-1]["val"] if "@" not in k]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for panel, suffix, title in ((0, "", "2-D (or native high-D) puzzles"), (1, "@10d", "the same puzzles lifted into 10 dimensions")):
        for i, k in enumerate(kinds):
            key = k + suffix
            if key not in hist[-1]["val"]:
                continue
            xs = [h["puzzles"] / 1e6 for h in hist]
            ys = [h["val"][key] for h in hist]
            ax[panel].plot(xs, ys, color=COL[i % len(COL)], lw=1.8, label=k)
        ax[panel].set_title(title, fontsize=10)
        ax[panel].set_xlabel("training puzzles (millions)")
        ax[panel].set_yscale("log")
        ax[panel].spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("validation pair loss (log scale)")
    names = {"hd_blobs": "high-D blobs", "hidden": "hidden clusters (high-D)"}
    handles = [plt.Line2D([], [], color=COL[i % len(COL)], lw=2) for i in range(len(kinds))]
    fig.legend(handles, [names.get(k, k) for k in kinds], fontsize=8, frameon=False, ncol=6, loc="lower center")
    plt.tight_layout(rect=(0, 0.1, 1, 1))
    plt.savefig(os.path.join(HERE, "figs", "universal_training.png"), dpi=150)
    print("saved figs/universal_training.png")


def zoom_bars():
    p = os.path.join(ROOT, "zoom", "results", "paired.json")
    if not os.path.exists(p):
        return
    d = json.load(open(p))["multiscale"]
    names = list(d)
    vals = [d[n]["mean"] for n in names]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    cols = ["#7B5CFA" if "Learned" in n else "#8A93AD" if "One pass" in n else "#2F6FEB" for n in names]
    ax.barh(range(len(names)), vals, color=cols)
    ax.set_yticks(range(len(names)), [n.replace(" (piece-calibrated)", ",\nfragment-calibrated") for n in names], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("mean ARI on 200 multi-scale datasets")
    for i, v in enumerate(vals):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8.5)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "figs", "zoom_split_rules.png"), dpi=150)
    print("saved figs/zoom_split_rules.png")


if __name__ == "__main__":
    training_curves()
    zoom_bars()
