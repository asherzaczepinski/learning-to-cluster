"""Local site for the Learning to Cluster project.

    ../.venv/bin/python server.py          # then open http://localhost:4317

Serves index.html plus a tiny JSON API that runs the trained transformer (and
classic baselines) on points sent from the browser. It reloads proto/ckpt.pt
whenever the file changes, so you can watch the model improve while it trains.
"""

import json
import os
import re
import sys
import threading
import warnings
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROTO = os.path.join(HERE, "..", "proto")
sys.path.insert(0, PROTO)
from data import normalize, task  # noqa: E402
from model import PairClusterer, decode  # noqa: E402

from sklearn.cluster import HDBSCAN, KMeans, SpectralClustering  # noqa: E402
from sklearn.metrics import adjusted_rand_score  # noqa: E402

warnings.filterwarnings("ignore")
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
CKPT = os.path.join(PROTO, "ckpt.pt")
LOCK = threading.Lock()
STATE = {"model": None, "mtime": 0.0, "step": 0}
CLUS = os.path.join(HERE, "..", "clusterability")
sys.path.insert(0, CLUS)
TEST = {"model": None, "mtime": 0.0}


def struct_test():
    """The learned clusterability test (clusterability/struct.pt), reloaded when it changes."""
    p = os.path.join(CLUS, "struct.pt")
    try:
        mt = os.path.getmtime(p)
    except OSError:
        return None, None
    if mt != TEST["mtime"]:
        try:
            from train_test import load as load_struct

            TEST.update(model=load_struct(p, DEV), mtime=mt)
        except Exception:
            pass
    tau = 0.5
    bj = os.path.join(CLUS, "results", "bench.json")
    if os.path.exists(bj):
        try:
            tau = json.load(open(bj))["tau_max"]
        except Exception:
            pass
    return TEST["model"], tau


def model():
    """The latest checkpoint, reloaded if training has saved a newer one."""
    try:
        mt = os.path.getmtime(CKPT)
    except OSError:
        return None
    if mt != STATE["mtime"]:
        try:
            ck = torch.load(CKPT, map_location="cpu")
            m = PairClusterer(d=ck["args"]["d"], layers=ck["args"]["layers"])
            m.load_state_dict(ck["model"])
            STATE.update(model=m.to(DEV).eval(), mtime=mt, step=ck["step"])
        except Exception:
            pass  # file mid-write; keep the previous model
    return STATE["model"]


def run(points, truth=None):
    x = normalize(np.asarray(points, dtype=np.float64)).astype(np.float32)
    n = len(x)
    out = {"n": n}
    with LOCK:
        m = model()
        if m is None:
            return {"error": "No checkpoint yet. Start training first."}
        with torch.no_grad():
            logits, nl = m(torch.from_numpy(x[None]).to(DEV))
        P = torch.sigmoid(logits[0]).cpu().numpy()
        noise = torch.sigmoid(nl[0]).cpu().numpy()
        out["step"] = STATE["step"]
        sm, tau = struct_test()
        if sm is not None:
            with torch.no_grad():
                sc = float(torch.sigmoid(sm(torch.from_numpy(x[None]).to(DEV))[0])[0])
            out["structure"] = {"p": round(sc, 4), "tau": round(tau, 4), "clusters": sc > tau, "calibrated": tau != 0.5}
    lab = decode(P, noise > 0.5)
    ids, cnt = np.unique(lab[lab >= 0], return_counts=True)
    k = int(max(1, len(ids)))
    big = int(max(1, (cnt >= max(3, 0.02 * n)).sum())) if len(ids) else 1
    res = {"ours": lab}
    res["kmeans"] = KMeans(big, n_init=4, random_state=0).fit_predict(x) if n >= big else np.zeros(n, int)
    res["hdbscan"] = HDBSCAN(min_cluster_size=max(5, n // 40)).fit_predict(x) if n >= 6 else np.zeros(n, int)
    try:
        res["spectral"] = (
            SpectralClustering(big, affinity="nearest_neighbors", n_neighbors=min(10, n - 1), random_state=0, assign_labels="cluster_qr").fit_predict(x)
            if big > 1 and n > 12
            else np.zeros(n, int)
        )
    except Exception:
        res["spectral"] = np.zeros(n, int)
    out["k"] = k
    out["kUsed"] = big
    out["labels"] = {name: [int(v) for v in L] for name, L in res.items()}
    if truth is not None:
        t = np.asarray(truth)
        keep = t >= 0
        out["ari"] = {name: round(float(adjusted_rand_score(t[keep], L[keep])), 3) for name, L in res.items()}
    out["P"] = np.round(P, 2).tolist()
    out["noise"] = np.round(noise, 2).tolist()
    return out


def training_status():
    path = os.path.join(PROTO, "train_log.txt")
    pts = []
    done = False
    try:
        for line in open(path):
            mm = re.match(r"step\s+(\d+)\s+([\d.]+) min\s+train ([\d.]+)\s+val ([\d.]+)", line)
            if mm:
                pts.append([int(mm[1]), float(mm[2]), float(mm[3]), float(mm[4])])
            if line.startswith("done"):
                done = True
    except OSError:
        pass
    scores = None
    sp = os.path.join(PROTO, "results", "scores.md")
    if os.path.exists(sp) and done:
        scores = open(sp).read()
    return {"points": pts, "done": done, "scores": scores, "gallery": done and os.path.exists(os.path.join(PROTO, "results", "gallery.png"))}


class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=HERE, **kw)

    def log_message(self, *a):
        pass

    def send_json(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/api/preset":
            q = parse_qs(u.query)
            kind = q.get("kind", ["scenes"])[0]
            seed = int(q.get("seed", ["0"])[0])
            n = int(q.get("n", ["260"])[0])
            x, y = task(n, np.random.default_rng(seed), kind)
            return self.send_json({"points": x.tolist(), "truth": y.tolist()})
        if u.path == "/api/status":
            return self.send_json(training_status())
        if u.path.startswith("/img/"):
            files = {
                "prior2_samples.png": os.path.join(CLUS, "results", "prior2_samples.png"),
                "router_map.png": os.path.join(HERE, "..", "router", "results", "router_map.png"),
                "router_map_hard.png": os.path.join(HERE, "..", "router", "results", "router_map_hard.png"),
                "switch_examples.png": os.path.join(HERE, "..", "paper", "figs", "switch_examples.png"),
                "universal_training.png": os.path.join(HERE, "..", "paper", "figs", "universal_training.png"),
                "zoom_examples.png": os.path.join(HERE, "..", "zoom", "results", "zoom_examples.png"),
            }
            p = files.get(u.path[5:])
            if p and os.path.exists(p):
                b = open(p, "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(b)
                return
            return self.send_json({"error": "not found"}, 404)
        if u.path == "/paper.pdf":
            pp = os.path.join(HERE, "..", "paper", "paper.pdf")
            if os.path.exists(pp):
                b = open(pp, "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "application/pdf")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(b)
                return
        if u.path == "/gallery.png":
            p = os.path.join(PROTO, "results", "gallery.png")
            if os.path.exists(p):
                b = open(p, "rb").read()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(b)
                return
            return self.send_json({"error": "not yet"}, 404)
        return super().do_GET()

    def do_POST(self):
        if urlparse(self.path).path != "/api/cluster":
            return self.send_json({"error": "not found"}, 404)
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        pts = body.get("points", [])[:600]
        if len(pts) < 3:
            return self.send_json({"error": "Add at least 3 points."}, 400)
        try:
            return self.send_json(run(pts, body.get("truth")))
        except Exception as e:  # keep the demo alive
            return self.send_json({"error": str(e)}, 500)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 4317))
    print(f"Learning to Cluster: http://localhost:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
