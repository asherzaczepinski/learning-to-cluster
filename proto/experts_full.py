"""Asher's full experts model (Dec 20): five experts each answer "same group?" for every pair of points, and an
attention gate decides, pair by pair, how much to trust each one.

  0 shapes     the pair transformer (learns)
  1 bells      Gaussian mixture, full covariances, BIC-weighted over k = 1..20 (fitted on the GPU)
  2 sphere     the same mixture on the DIRECTIONS of the points from their centre (cosine geometry of embeddings)
  3 neighbours shared nearest neighbours: share of their 15 nearest neighbours two points have in common
  4 graph      communities of the 15-nearest-neighbour graph: similarity of 8-step random-walk profiles

Gate (attention over experts): for pair (i, j) and expert e,
  score_e = <a_e(h_i), a_e(h_j)>  +  w_e * logit(P_e)  +  v_e * |logit(P_e)|  +  prior_e(whole dataset)
where h is what the transformer sees around each point; weights = softmax over the five experts; final P = sum_e
weight_e * P_e. Every expert starts with the same share (1/5).
Calibration (Dec 20, restart): each expert's answer is first rescaled, logit -> s_e * logit + t_e + c_e(dataset), so an
expert that says "probably together" for nearly every pair (the graph expert) can be read correctly; the gate mixes the
rescaled answers. s_e starts at 1, t_e and c_e at 0 (no change).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from experts_model import _fit, gmm_fits, gmm_pairs

NAMES = ["shapes", "bells", "sphere", "neighbours", "graph"]
KNN = 15


@torch.no_grad()
def gmm_best(x, ks=range(1, 11), n_init=2, reg=1e-4):
    """The GMM + BIC baseline (proto/hybrid.py gmm_fit) on the GPU: k = 1..10, the better of 2 starts per k, the single
    k with the lowest BIC (no blending over k) -> 'same bell' pair matrix R R^T [B, n, n]. Dec 21: the bells expert
    alone scored 0.03 on test 7's real data where the baseline scored 0.26 (proto/bells_check.py asks why)."""
    B, n, D = x.shape
    best = torch.full((B,), float("inf"), device=x.device)
    P = torch.ones(B, n, n, device=x.device)
    for k in ks:
        if k > n // 4:
            break
        p = k * D + k * D * (D + 1) / 2 + (k - 1)
        for _ in range(1 if k == 1 else n_init):
            R, ll = _fit(x, k, reg=reg)
            bic = -2 * ll + p * math.log(n)
            win = bic < best
            if win.any():
                P[win] = R[win] @ R[win].transpose(1, 2)
                best = torch.where(win, bic, best)
    return P.clamp(1e-4, 1 - 1e-4)


@torch.no_grad()
def fixed_experts(x, T):
    """x [B, n, DMAX] -> list of 4 pair matrices [B, n, n] (bells, sphere, neighbours, graph)."""
    x = x.float()
    used = (x.var(1) > 1e-8).any(0)
    xu = x[..., used] if used.any() else x[..., :1]
    B, n, D = xu.shape
    out = []
    Rs, bic = gmm_fits(xu)
    out.append(gmm_pairs(Rs, bic, T))
    xc = xu - xu.mean(1, keepdim=True)
    xd = xc / (xc.norm(dim=-1, keepdim=True) + 1e-6)
    if D > 1:
        Rs2, bic2 = gmm_fits(xd)
        out.append(gmm_pairs(Rs2, bic2, T))
    else:
        out.append(torch.full((B, n, n), 0.5, device=x.device))
    d = torch.cdist(xu, xu)
    d.diagonal(dim1=1, dim2=2).fill_(float("inf"))
    idx = d.topk(KNN, dim=-1, largest=False).indices
    A = torch.zeros(B, n, n, device=x.device).scatter_(2, idx, 1.0)
    out.append((A @ A.transpose(1, 2) / KNN).clamp(1e-4, 1 - 1e-4))
    W = torch.maximum(A, A.transpose(1, 2))
    Tm = W / W.sum(-1, keepdim=True)
    for _ in range(3):   # 8 steps
        Tm = Tm @ Tm
    Mn = Tm / (Tm.norm(dim=-1, keepdim=True) + 1e-9)
    out.append((Mn @ Mn.transpose(1, 2)).clamp(1e-4, 1 - 1e-4))
    return out


def logit(p):
    return torch.log(p) - torch.log1p(-p)


class FullExperts(nn.Module):
    def __init__(self, base, dk=8):
        super().__init__()
        self.base, self.dk = base, dk
        E = len(NAMES)
        d = base.pair.in_features
        self.a = nn.Linear(d, E * dk)
        nn.init.normal_(self.a.weight, std=0.01), nn.init.zeros_(self.a.bias)
        self.prior = nn.Linear(d, E)
        nn.init.zeros_(self.prior.weight), nn.init.zeros_(self.prior.bias)
        self.log_s = nn.Parameter(torch.zeros(E))    # calibration: scale (log), shift, dataset-dependent shift
        self.t = nn.Parameter(torch.zeros(E))
        self.cal = nn.Linear(d, E)
        nn.init.zeros_(self.cal.weight), nn.init.zeros_(self.cal.bias)
        self.w = nn.Parameter(torch.zeros(E))
        self.v = nn.Parameter(torch.zeros(E))
        self.logT = nn.Parameter(torch.zeros(()))

    def forward(self, x, f=None, parts=False):
        base = self.base
        h = base.encode(x, f)
        u = F.normalize(base.pair(h), dim=-1)
        lg_s = (base.temp.exp() * (u @ u.transpose(1, 2)) + base.bias).float()
        nl = base.noise(h).squeeze(-1)
        with torch.autocast("cuda", enabled=False):
            Ps = [torch.sigmoid(lg_s).clamp(1e-5, 1 - 1e-5)] + fixed_experts(x, self.logT.exp())
            hf = h.float()
            B, n, _ = hf.shape
            L = (logit(torch.stack(Ps, 1)) * self.log_s.exp()[:, None, None] + self.t[:, None, None]
                 + self.cal(hf.mean(1))[:, :, None, None])                 # [B, E, n, n], calibrated
            P = torch.sigmoid(L).clamp(1e-5, 1 - 1e-5)
            a = self.a(hf).view(B, n, len(NAMES), self.dk)
            score = (torch.einsum("bied,bjed->beij", a, a) / math.sqrt(self.dk) + self.w[:, None, None] * L
                     + self.v[:, None, None] * L.abs() + self.prior(hf.mean(1))[:, :, None, None])
            alpha = torch.softmax(score, 1)
            Pf = (alpha * P).sum(1).clamp(1e-5, 1 - 1e-5)
            logits = logit(Pf)
        if parts:
            return logits, nl, P, alpha
        return logits, nl


def load_full(path, dev):
    import os

    from train_convention import load_conv

    ck = torch.load(path, map_location="cpu")
    base = load_conv(os.path.join(os.path.dirname(os.path.abspath(path)), ck["init"]), dev)
    m = FullExperts(base)
    m.load_state_dict(ck["model"])
    return m.to(dev).eval()
