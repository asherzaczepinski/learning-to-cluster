"""Asher's every-pair idea (Dec 20), trained version: s1 clusters every 2-D pair of features ("planes") plus all features
at once; a small transformer reads one token per plane and decides how much to trust each, and the trusted planes vote.

s1 stays FROZEN (so s1 itself is the fair control); only the focus transformer learns. Its trust starts on the
all-features plane, so before training the model gives exactly s1's answer.
"""

from itertools import combinations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KEEP = 24  # planes per dataset: the KEEP clearest feature pairs (+ the all-features plane)


@torch.no_grad()
def plane_inputs(s1, x, f):
    """x [B, n, 16] (real features first, zero padding after; all B share the same feature count D), f [B, n] switch.
    -> pair logits [B, P, n, n], noise logits [B, P, n], plane tokens [B, P, 260]; plane 0 = all features."""
    B, n, _ = x.shape
    D = int((x.abs().sum((0, 1)) > 0).sum().item())
    pairs = list(combinations(range(D), 2)) if D > 2 else []
    views = [x]
    for i, j in pairs:
        v = torch.zeros_like(x)
        v[..., :2] = x[..., [i, j]]
        views.append(v)
    V = torch.stack(views, 1)                                              # [B, 1 + #pairs, n, 16]
    V = V - V.mean(2, keepdim=True)
    # rescale like every other input: overall standard deviation 1 over the REAL features of each plane
    # (D for plane 0, 2 for a feature pair; the zero padding must not count)
    real = torch.full((V.shape[1],), 2.0, device=x.device)
    real[0] = max(D, 1)
    sd = (V.pow(2).sum((2, 3)) / (n * real)).sqrt()                        # [B, P]
    V = V / (sd[..., None, None] + 1e-9)
    flat = V.flatten(0, 1)
    ff = f[:, None, :].expand(B, V.shape[1], n).flatten(0, 1)
    hs, lgs, nls = [], [], []
    for k in range(0, len(flat), 96):
        h = s1.encode(flat[k:k + 96], ff[k:k + 96])
        u = F.normalize(s1.pair(h), dim=-1)
        lgs.append(s1.temp.exp() * (u @ u.transpose(1, 2)) + s1.bias), nls.append(s1.noise(h).squeeze(-1)), hs.append(h.mean(1))
    lg = torch.cat(lgs).view(B, -1, n, n).float()
    nl = torch.cat(nls).view(B, -1, n).float()
    hm = torch.cat(hs).view(B, -1, h.shape[-1]).float()
    p = torch.sigmoid(lg)
    off = ~torch.eye(n, dtype=torch.bool, device=x.device)
    po = p[:, :, off]                                                      # [B, P, n(n-1)]
    clear = po.std(-1)
    stats = torch.stack([clear, po.mean(-1), (po > 0.5).float().mean(-1), torch.sigmoid(nl).mean(-1)], -1)
    if pairs and len(pairs) > KEEP:                                        # keep the clearest pairs (+ plane 0)
        top = clear[:, 1:].argsort(-1, descending=True)[:, :KEEP] + 1
        idx = torch.cat([torch.zeros(B, 1, dtype=torch.long, device=x.device), top], 1)
        lg = lg.gather(1, idx[..., None, None].expand(-1, -1, n, n))
        nl = nl.gather(1, idx[..., None].expand(-1, -1, n))
        hm = hm.gather(1, idx[..., None].expand(-1, -1, hm.shape[-1]))
        stats = stats.gather(1, idx[..., None].expand(-1, -1, stats.shape[-1]))
    return lg, nl, torch.cat([hm, stats], -1)


class PlaneFocus(nn.Module):
    """Trust = a mix dial (how much to trust the all-features plane vs the feature pairs, decided per dataset from the
    tokens) and a softmax over the pairs. The dial starts at about 92% all-features, and the softmax starts even, so
    every plane gets a usable learning signal (a near-one-hot start, used first on Dec 20, froze the trust)."""

    def __init__(self, tok_dim=260, d=128, layers=3, heads=4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(tok_dim, d), nn.GELU(), nn.Linear(d, d))
        self.is_full = nn.Parameter(torch.zeros(d))                        # marks plane 0 (all features)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.trust = nn.Linear(d, 1)
        nn.init.zeros_(self.trust.weight), nn.init.zeros_(self.trust.bias)
        self.dial = nn.Linear(d, 1)
        nn.init.zeros_(self.dial.weight), nn.init.constant_(self.dial.bias, -2.5)
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.shift = nn.Parameter(torch.tensor(0.0))

    def weights(self, tok):
        h = self.inp(tok)
        h = torch.cat([h[:, :1] + self.is_full, h[:, 1:]], 1)
        e = self.enc(h)
        if tok.shape[1] == 1:
            return torch.ones(tok.shape[0], 1, device=tok.device), e
        a = torch.sigmoid(self.dial(e[:, 0]))                              # [B, 1] share given to the pairs
        w = torch.softmax(self.trust(e[:, 1:]).squeeze(-1), -1)
        return torch.cat([1 - a, a * w], 1), e

    def forward(self, lg, nl, tok):
        """-> combined pair logits [B, n, n], noise logits [B, n], trust weights [B, P]. Also sets self.aux: the vote of
        the feature pairs alone (their own softmax), trained with its own loss so the picker learns which planes are
        good even while the dial still leans on the all-features plane."""
        w, _ = self.weights(tok)
        self.aux = None
        if lg.shape[1] > 1:
            wp = w[:, 1:] / w[:, 1:].sum(-1, keepdim=True).clamp(min=1e-9)
            self.aux = (self.scale * (wp[..., None, None] * lg[:, 1:]).sum(1) + self.shift, (wp[..., None] * nl[:, 1:]).sum(1))
        return self.scale * (w[..., None, None] * lg).sum(1) + self.shift, (w[..., None] * nl).sum(1), w
