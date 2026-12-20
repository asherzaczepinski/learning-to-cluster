"""Asher's every-pair idea, full version (Dec 20): for every pair of features, a transformer decides from the plane's
variance how much to BLUR it; s1 clusters every (plane, blur level); a final transformer on the points turns the
trusted planes into the final groups.

  1. planes: all features at once + every feature pair; keep the KEEP clearest pairs (clearness from s1, unblurred)
  2. blur levels: each kept plane at BLURS (one mean-shift step: every point moves to the Gaussian-weighted mean of
     its neighbours, bandwidth h in standard-deviation units; groups tighten, stragglers merge in)
  3. tokens: one per (plane, blur level): s1's features averaged over the points, how clear its groups are, and the
     plane's variance shape (correlation, stretch, typical neighbour distance), + which blur level
  4. focus transformer over the tokens -> trust weights -> weighted vote of the pair logits
  5. final transformer on the points: each point's s1 features mixed across the trusted tokens -> its own pair head,
     added to the vote through a gate that starts at 0
s1 stays frozen. At the start, about 92% of the trust sits on (all features, no blur) and the gate is closed: the model starts near s1.
"""

from itertools import combinations

import torch
import torch.nn as nn
import torch.nn.functional as F

KEEP = 16                        # clearest feature pairs kept (+ the all-features plane)
BLURS = (0.0, 0.15, 0.3, 0.6)    # mean-shift bandwidths (standard-deviation units of the plane)
NB = len(BLURS)


def _norm(V, real):
    V = V - V.mean(2, keepdim=True)
    sd = (V.pow(2).sum((2, 3)) / (V.shape[2] * real)).sqrt()
    return V / (sd[..., None, None] + 1e-9)


def _blur(V, h, real_dims):
    """One mean-shift step on [M, n, 16] (only the first real_dims[m] features are real)."""
    if h == 0:
        return V
    d2 = torch.cdist(V.float(), V.float()).pow(2)
    K = torch.exp(-d2 / (2 * h * h))
    return (K @ V.float()) / K.sum(-1, keepdim=True)


def _s1(s1, flat, ff):
    hs, lgs, nls = [], [], []
    for k in range(0, len(flat), 64):
        h = s1.encode(flat[k:k + 64], ff[k:k + 64])
        u = F.normalize(s1.pair(h), dim=-1)
        lgs.append(s1.temp.exp() * (u @ u.transpose(1, 2)) + s1.bias), nls.append(s1.noise(h).squeeze(-1)), hs.append(h)
    return torch.cat(lgs).float(), torch.cat(nls).float(), torch.cat(hs)


@torch.no_grad()
def plane_inputs2(s1, x, f):
    """x [B, n, 16] (same feature count D for the whole batch), f [B, n].
    -> logits [B, T, n, n], noise [B, T, n], tokens [B, T, d + 8], point features [B, T, n, d], T = (1 + kept) * NB;
    token 0 = all features, no blur."""
    B, n, _ = x.shape
    D = int((x.abs().sum((0, 1)) > 0).sum().item())
    pairs = list(combinations(range(D), 2)) if D > 2 else []
    views = [x]
    for i, j in pairs:
        v = torch.zeros_like(x)
        v[..., :2] = x[..., [i, j]]
        views.append(v)
    V = torch.stack(views, 1)
    real = torch.full((V.shape[1],), 2.0, device=x.device)
    real[0] = max(D, 1)
    V = _norm(V, real)
    P = V.shape[1]
    off = ~torch.eye(n, dtype=torch.bool, device=x.device)
    # pass 1 (no blur, every plane): clearness, to choose which pairs to keep
    ff = f[:, None, :].expand(B, P, n).flatten(0, 1)
    lg0, _, _ = _s1(s1, V.flatten(0, 1), ff)
    clear = torch.sigmoid(lg0.view(B, P, n, n))[:, :, off].std(-1)
    if P - 1 > KEEP:
        top = clear[:, 1:].argsort(-1, descending=True)[:, :KEEP] + 1
        idx = torch.cat([torch.zeros(B, 1, dtype=torch.long, device=x.device), top], 1)
        V = V.gather(1, idx[..., None, None].expand(-1, -1, n, 16))
        real = real[idx[0]]  # same pattern for every puzzle in the batch (plane 0 = D, pairs = 2)
    Pk = V.shape[1]
    # pass 2: every kept plane at every blur level
    Vb = torch.stack([_blur(V.flatten(0, 1), h, None).view(B, Pk, n, 16) for h in BLURS], 2)   # [B, Pk, NB, n, 16]
    Vb = _norm(Vb.flatten(1, 2), real.repeat_interleave(NB))                                  # [B, T, n, 16]
    T = Vb.shape[1]
    ff = f[:, None, :].expand(B, T, n).flatten(0, 1)
    lg, nl, hp = _s1(s1, Vb.flatten(0, 1), ff)
    lg, nl, hp = lg.view(B, T, n, n), nl.view(B, T, n), hp.view(B, T, n, -1)
    p = torch.sigmoid(lg)[:, :, off]
    # variance shape of each (unblurred) plane, on its first two coordinates (plane 0: its top-2 variance directions)
    Vu = V[:, :, :, :2] if D <= 2 else torch.cat([_top2(V[:, :1, :, :D]), V[:, 1:, :, :2]], 1)
    cov = Vu.transpose(2, 3) @ Vu / n                                                         # [B, Pk, 2, 2]
    ev = torch.linalg.eigvalsh(cov.float()).clamp(min=1e-9)
    corr = cov[..., 0, 1] / (cov[..., 0, 0] * cov[..., 1, 1]).clamp(min=1e-9).sqrt()
    knn = torch.cdist(Vu.flatten(0, 1).float(), Vu.flatten(0, 1).float()).topk(9, largest=False).values[..., 1:].mean((-1, -2))
    shape = torch.stack([corr, (ev[..., 0] / ev[..., 1]).log(), knn.view(B, Pk)], -1).repeat_interleave(NB, 1)
    stats = torch.stack([p.std(-1), p.mean(-1), (p > 0.5).float().mean(-1), torch.sigmoid(nl).mean(-1)], -1)
    blur_id = torch.tensor(BLURS, device=x.device).repeat(Pk)[None, :, None].expand(B, -1, 1)
    tok = torch.cat([hp.float().mean(2), stats, shape, blur_id], -1)                          # [B, T, d + 8]
    return lg, nl, tok, hp


def _top2(V):
    """[B, 1, n, D] -> its coordinates on the top-2 variance directions [B, 1, n, 2]."""
    c = V[:, 0].transpose(1, 2) @ V[:, 0] / V.shape[2]
    _, vec = torch.linalg.eigh(c.float())
    return (V[:, 0] @ vec[..., -2:].to(V.dtype)).unsqueeze(1)


class PlaneFocus2(nn.Module):
    def __init__(self, d_s1=256, d=128, layers=3, heads=4, final_layers=2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_s1 + 8, d), nn.GELU(), nn.Linear(d, d))
        self.is_first = nn.Parameter(torch.zeros(d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.trust = nn.Linear(d, 1)
        nn.init.zeros_(self.trust.weight), nn.init.zeros_(self.trust.bias)
        # mix dial: share of trust given to the (pair, blur) tokens vs token 0, decided per dataset; starts at ~8%.
        # (a near-one-hot start, tried first on Dec 20, froze the trust: the other tokens got almost no gradient)
        self.dial = nn.Linear(d, 1)
        nn.init.zeros_(self.dial.weight), nn.init.constant_(self.dial.bias, -2.5)
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.shift = nn.Parameter(torch.tensor(0.0))
        # final transformer on the points (Asher: "then use a transformer to get the final groupings")
        fl = nn.TransformerEncoderLayer(d_s1, 8, 4 * d_s1, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.final = nn.TransformerEncoder(fl, final_layers, enable_nested_tensor=False)
        self.fnorm = nn.LayerNorm(d_s1)
        self.fpair = nn.Linear(d_s1, d_s1)
        self.ftemp = nn.Parameter(torch.tensor(2.3))
        self.gate = nn.Parameter(torch.tensor(0.0))               # final transformer starts switched off

    def forward(self, lg, nl, tok, hp):
        h = self.inp(tok)
        h = torch.cat([h[:, :1] + self.is_first, h[:, 1:]], 1)
        e = self.enc(h)
        a = torch.sigmoid(self.dial(e[:, 0]))                                     # [B, 1]
        wp = torch.softmax(self.trust(e[:, 1:]).squeeze(-1), -1)
        w = torch.cat([1 - a, a * wp], 1)                                          # [B, T]
        vote = self.scale * (w[..., None, None] * lg).sum(1) + self.shift
        # the (pair, blur) tokens' own vote, trained with its own loss so the picker learns which tokens are good even
        # while the dial still leans on token 0 (Dec 20: without it the dial shut the pairs out within 250 steps)
        self.aux = (self.scale * (wp[..., None, None] * lg[:, 1:]).sum(1) + self.shift, (wp[..., None] * nl[:, 1:]).sum(1))
        z = self.fnorm(self.final((w[..., None, None] * hp.float()).sum(1)))      # points mixed across trusted tokens
        u = F.normalize(self.fpair(z), dim=-1)
        own = self.ftemp.exp() * (u @ u.transpose(1, 2))
        return vote + torch.tanh(self.gate) * own, (w[..., None] * nl).sum(1), w
