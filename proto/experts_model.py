"""Asher's two-experts model (Dec 20): a GAUSSIAN-MIXTURE expert and a SHAPE expert, blended for every pair of points
by a learned confidence gate.

  GMM expert   - a real Gaussian mixture fitted inside the network on the GPU (EM, full covariances, k = 1..20),
                 the fits for every k averaged with weights from their BIC scores (exp(-BIC / 2T), T learned);
                 output: for each pair, the probability that both points come from the same bell.
  shape expert - the pair transformer (PairClusterer), as trained so far.
  gate         - for each pair, from both answers, how sure the shape expert is, and what the transformer sees around
                 the two points: g in (0, 1). final = g * shape + (1 - g) * GMM. It starts out trusting GMM (g ~ 0.08)
                 so the shape expert has to earn its say.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

KS = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20)
ITERS = 30
REG = 1e-3


@torch.no_grad()
def _fit(x, k, iters=ITERS, reg=REG):
    """x [B, n, D] float32 -> responsibilities [B, n, k], log-likelihood [B]. k-means++ start, then EM."""
    B, n, D = x.shape
    if k == 1:
        R = torch.ones(B, n, 1, device=x.device)
    else:
        idx = torch.randint(n, (B, 1), device=x.device)
        mu = torch.gather(x, 1, idx[..., None].expand(B, 1, D))
        for _ in range(k - 1):
            d2 = torch.cdist(x, mu).pow(2).min(-1).values + 1e-9
            nxt = torch.multinomial(d2, 1)
            mu = torch.cat([mu, torch.gather(x, 1, nxt[..., None].expand(B, 1, D))], 1)
        R = F.one_hot(torch.cdist(x, mu).argmin(-1), k).float()
    eye = torch.eye(D, device=x.device)
    ll = None
    for it in range(iters + 1):
        Nk = R.sum(1) + 1e-6                                              # [B, k]
        mu = torch.einsum("bnk,bnd->bkd", R, x) / Nk[..., None]
        diff = x[:, None] - mu[:, :, None]                               # [B, k, n, D]
        cov = torch.einsum("bkn,bknd,bkne->bkde", R.transpose(1, 2), diff, diff) / Nk[..., None, None] + reg * eye
        L, info = torch.linalg.cholesky_ex(cov)
        if (info > 0).any():   # a nearly empty component: widen it
            L = torch.linalg.cholesky(cov + 0.1 * eye)
        z = torch.linalg.solve_triangular(L, diff.transpose(-1, -2), upper=False)   # [B, k, D, n]
        maha = z.pow(2).sum(-2)                                          # [B, k, n]
        logdet = 2 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)
        logp = torch.log(Nk / n)[..., None] - 0.5 * (maha + logdet[..., None] + D * math.log(2 * math.pi))
        lse = torch.logsumexp(logp, 1)                                   # [B, n]
        ll = lse.sum(-1)
        if it < iters:
            R = torch.exp(logp - lse[:, None]).transpose(1, 2)
    return torch.exp(logp - lse[:, None]).transpose(1, 2), ll


@torch.no_grad()
def gmm_fits(x):
    """x [B, n, DMAX] (padded with zero columns) -> list of responsibilities per k, BIC [B, len(KS)]."""
    x = x.float()
    used = (x.var(1) > 1e-8).any(0)
    x = x[..., used] if used.any() else x[..., :1]
    B, n, D = x.shape
    Rs, bic = [], []
    for k in KS:
        if k > n // 4:
            break
        R, ll = _fit(x, k)
        p = k * D + k * D * (D + 1) / 2 + (k - 1)
        Rs.append(R)
        bic.append(-2 * ll + p * math.log(n))
    return Rs, torch.stack(bic, 1)


def gmm_pairs(Rs, bic, T):
    """BIC-weighted average over k of 'same bell' probabilities: P = sum_k w_k R_k R_k^T. -> [B, n, n]."""
    w = torch.softmax(-(bic - bic.min(1, keepdim=True).values) / (2 * T), 1)      # [B, K]
    R = torch.cat([R * w[:, j, None, None].clamp_min(1e-12).sqrt() for j, R in enumerate(Rs)], -1)   # sqrt'(0) = inf -> NaN grads (Dec 20)
    return (R @ R.transpose(1, 2)).clamp(1e-4, 1 - 1e-4)


class ExpertsClusterer(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        d = base.pair.in_features
        self.q = nn.Linear(d, 16)
        self.a = nn.Linear(d, 1)
        nn.init.normal_(self.q.weight, std=0.01), nn.init.zeros_(self.q.bias)
        nn.init.zeros_(self.a.weight), nn.init.zeros_(self.a.bias)
        self.w = nn.Parameter(torch.zeros(3))          # weights on: shape logit, GMM logit, shape certainty
        self.b = nn.Parameter(torch.tensor(-2.5))     # gate starts at sigmoid(-2.5) = 0.08: trust GMM
        self.logT = nn.Parameter(torch.zeros(()))     # BIC temperature

    def forward(self, x, f=None, fits=None, parts=False):
        base = self.base
        h = base.encode(x, f)
        u = F.normalize(base.pair(h), dim=-1)
        lg_s = (base.temp.exp() * (u @ u.transpose(1, 2)) + base.bias).float()
        nl = base.noise(h).squeeze(-1)
        with torch.autocast("cuda", enabled=False):
            Rs, bic = fits if fits is not None else gmm_fits(x)
            Pg = gmm_pairs(Rs, bic, self.logT.exp())
            lg_g = torch.log(Pg) - torch.log1p(-Pg)
            hq = self.q(h.float())
            ha = self.a(h.float()).squeeze(-1)
            gate = (self.w[0] * lg_s + self.w[1] * lg_g + self.w[2] * lg_s.abs() + hq @ hq.transpose(1, 2) / 4
                    + ha[:, :, None] + ha[:, None, :] + self.b)
            g = torch.sigmoid(gate)
            P = (g * torch.sigmoid(lg_s) + (1 - g) * Pg).clamp(1e-5, 1 - 1e-5)
            logits = torch.log(P) - torch.log1p(-P)
        if parts:
            return logits, nl, Pg, g
        return logits, nl


def load_experts(path, dev):
    import os

    from train_convention import load_conv

    ck = torch.load(path, map_location="cpu")
    base = load_conv(os.path.join(os.path.dirname(os.path.abspath(path)), ck["init"]), dev)
    m = ExpertsClusterer(base)
    m.load_state_dict(ck["model"])
    return m.to(dev).eval()
