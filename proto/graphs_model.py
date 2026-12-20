"""Asher's "graphs" idea (Dec 20): give a plain transformer the GRAPH of every input dimension next to the points and
let attention decide what to pull in and what to ignore. No pair plots, no hand-made views.

  - one graph token per dimension: the histogram of ALL points on that dimension (NBIN bars, plus a blurred copy)
  - point tokens as in the big model, plus how tall each point's own bar is in every dimension's graph
  - points and graph tokens go through the big model's 12 standard transformer blocks together
Graph tokens start almost invisible (a learned attention bias starting at -8) and the point read-out starts at zero, so
before training the model is the big model. The control is the big model trained on the same puzzles without graphs.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

NBIN = 64
SPAN = 3.0           # each dimension standardized on its own; the graph covers [-3, 3]
BLUR = 1.5           # bars
DMAXG = 16


def _kernel(dev):
    r = int(math.ceil(3 * BLUR))
    t = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    g = torch.exp(-t ** 2 / (2 * BLUR * BLUR))
    return (g / g.sum()).view(1, 1, -1)


@torch.no_grad()
def graphs(xa, ma, xp):
    """xa [B, N, 16] all points (ma [B, N] real), xp [B, n, 16] sampled points.
    -> graph inputs [B, 16, 2 * NBIN], live dimensions [B, 16] (bool), each sampled point's bar heights [B, n, 32]."""
    w = ma.float().unsqueeze(-1)
    cnt = w.sum(1, keepdim=True).clamp(min=1)
    mu = (xa * w).sum(1, keepdim=True) / cnt
    sd = (((xa - mu) ** 2) * w).sum(1, keepdim=True).div(cnt).sqrt()          # [B, 1, 16]
    live = sd[:, 0] > 1e-6
    za = (xa - mu) / sd.clamp(min=1e-6)
    zp = (xp - mu) / sd.clamp(min=1e-6)
    bin_a = ((za.float() + SPAN) / (2 * SPAN) * NBIN).floor().clamp(0, NBIN - 1).long()  # [B, N, 16]
    B = xa.shape[0]
    h = torch.zeros(B, DMAXG, NBIN, device=xa.device).scatter_add_(2, bin_a.transpose(1, 2), w.transpose(1, 2).expand(B, DMAXG, -1).contiguous())
    h = h * NBIN / cnt.view(B, 1, 1)                                           # density relative to an even spread
    k = _kernel(xa.device)
    hb = F.conv1d(F.pad(h.view(B * DMAXG, 1, NBIN), (k.shape[-1] // 2,) * 2), k).view(B, DMAXG, NBIN)
    g = torch.log1p(torch.cat([h, hb], -1)) * live[..., None]                  # [B, 16, 2 * NBIN]
    bin_p = ((zp.float() + SPAN) / (2 * SPAN) * NBIN).floor().clamp(0, NBIN - 1).long()  # [B, n, 16]
    own = torch.stack([g[..., :NBIN].gather(2, bin_p.transpose(1, 2)), g[..., NBIN:].gather(2, bin_p.transpose(1, 2))], -1)
    return g, live, own.transpose(1, 2).reshape(B, xp.shape[1], 2 * DMAXG)


class GraphsClusterer(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        d = base.pair.in_features
        self.g_in = nn.Sequential(nn.Linear(2 * NBIN, d), nn.GELU(), nn.Linear(d, d))
        self.slot = nn.Parameter(torch.randn(DMAXG, d) * 0.02)                # which dimension a graph belongs to
        self.pt_in = nn.Linear(2 * DMAXG, d)                                   # each point's bar heights
        nn.init.zeros_(self.pt_in.weight), nn.init.zeros_(self.pt_in.bias)
        self.g_bias = nn.Parameter(torch.tensor(-8.0))                         # attention to graph tokens starts ~off

    def forward(self, xp, f, xa, ma):
        b = self.base
        g, live, own = graphs(xa, ma, xp)
        B, n = xp.shape[:2]
        z = xp @ b.B
        hp = b.inp(torch.cat([xp, torch.sin(z), torch.cos(z), f.unsqueeze(-1).to(xp.dtype)], -1)) + self.pt_in(own.to(xp.dtype))
        hg = self.g_in(g.to(hp.dtype)) + self.slot
        h = torch.cat([hp, hg], 1)                                             # [B, n + 16, d]
        L = n + DMAXG
        bias = torch.zeros(L, L, device=xp.device, dtype=h.dtype)
        bias = bias + torch.cat([torch.zeros(n, device=xp.device, dtype=h.dtype), self.g_bias.expand(DMAXG).to(h.dtype)])[None, :]
        pad = torch.cat([torch.zeros(B, n, device=xp.device, dtype=h.dtype),
                         torch.where(live, 0.0, float("-inf")).to(h.dtype)], 1)  # dead dimensions: never attended
        for layer in b.enc.layers:
            h = layer(h, src_mask=bias, src_key_padding_mask=pad)
        h = b.norm(h[:, :n])
        u = F.normalize(b.pair(h), dim=-1)
        return b.temp.exp() * (u @ u.transpose(1, 2)) + b.bias, b.noise(h).squeeze(-1)
