"""Asher's views idea (Dec 19), trained version.

Squash the data into several 2-D angles (pairs of its top-8 principal axes, plus random angles through all features), blur each angle into a heat map built from
EVERY point (dense groups become dark blobs, sparse noise fades), and let attention run all around:
  - inside each view, its heat-map cells attend to each other (one attention per view: "different things"),
  - the sampled points attend to the cells of every view, and the cells attend back to the points,
  - the points attend to each other in the full space (the s1 layers).
The points then give "same group?" probabilities as before.

Built on s1: the new parts enter through gates that start at zero, so before training this model IS s1. Training can
only move it away from s1 if the views help.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3), (4, 5), (6, 7)]  # principal-axis views (top-8 axes)
NAX = 8
NRAND = 8               # plus random 2-D angles through all features (new angles every step while training)
V = len(PAIRS) + NRAND  # 16 views
G = 32                  # heat-map resolution per view (fine grid)
POOL = 2                # cells per token side: 16 x 16 = 256 tokens per view
BLURS = (1.0, 2.5)      # blur widths in fine cells (plus the unblurred counts)
SPAN = 3.0              # each view axis is standardized, the map covers [-3, 3]
NCH = 1 + len(BLURS)


def _gauss_kernels(dev):
    ks = []
    for s in BLURS:
        r = int(math.ceil(3 * s))
        t = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
        g = torch.exp(-t ** 2 / (2 * s * s))
        ks.append(g / g.sum())
    return ks


def _blur(m, k):
    """Separable Gaussian blur of [B, 1, G, G]."""
    r = (len(k) - 1) // 2
    m = F.conv2d(F.pad(m, (r, r, 0, 0)), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(m, (0, 0, r, r)), k.view(1, 1, -1, 1))


@torch.no_grad()
def basis(xa, ma):
    """Per puzzle: mean, top-NAX principal axes and their standard deviations, from all points.
    xa [B, N, 16], ma [B, N] True = real point."""
    w = ma.float().unsqueeze(-1)
    n = w.sum(1, keepdim=True).clamp(min=1)
    mu = (xa * w).sum(1, keepdim=True) / n
    xc = (xa - mu) * w
    cov = xc.transpose(1, 2) @ xc / n                         # [B, 16, 16]
    ev, vec = torch.linalg.eigh(cov.float())                  # ascending
    vec = vec.flip(-1)[..., :NAX]                              # top axes [B, 16, NAX]
    sd = ev.flip(-1)[..., :NAX].clamp(min=0).sqrt()            # [B, NAX]
    return mu, vec, sd, cov


def random_axes(cov, gen):
    """NRAND random 2-D angles per puzzle: orthonormal pairs inside the span of the data's real features,
    with their standard deviations. -> axes [B, 16, 2 * NRAND], sd [B, 2 * NRAND]."""
    B, D, _ = cov.shape
    live = (cov.diagonal(dim1=1, dim2=2) > 1e-8).float()                 # padding features have no spread
    z = torch.randn(B, NRAND, D, 2, generator=gen, device=cov.device) * live[:, None, :, None]
    q, _ = torch.linalg.qr(z)                                            # [B, NRAND, D, 2]
    ax = q.permute(0, 2, 1, 3).reshape(B, D, 2 * NRAND)
    sd = (ax * (cov @ ax)).sum(1).clamp(min=0).sqrt()
    return ax, sd


def project(x, mu, vec, sd):
    """-> view coordinates [B, V, n, 2]; an axis with no spread (data with few features) is all zeros.
    vec / sd: the NAX principal axes followed by the 2 * NRAND random ones."""
    p = (x - mu) @ vec.to(x.dtype)                             # [B, n, NAX + 2 * NRAND]
    p = torch.where(sd[:, None, :] > 1e-6, p / sd[:, None, :].clamp(min=1e-6).to(x.dtype), torch.zeros_like(p))
    views = [p[..., list(ij)] for ij in PAIRS] + [p[..., NAX + 2 * k: NAX + 2 * k + 2] for k in range(NRAND)]
    return torch.stack(views, 1)


def cell_index(c):
    """[..., 2] view coordinates -> flat fine-cell index."""
    ij = ((c.float() + SPAN) / (2 * SPAN) * G).floor().clamp(0, G - 1).long()
    return ij[..., 0] * G + ij[..., 1]


@torch.no_grad()
def heat(ca, ma):
    """ca [B, V, N, 2] (all points), ma [B, N] -> heat maps [B, V, NCH, G, G]: log(1 + density / uniform density)
    unblurred and at each blur width. Density is relative to spreading the points evenly over the map."""
    B, Vv, N, _ = ca.shape
    idx = cell_index(ca)                                       # [B, V, N]
    w = ma.float().unsqueeze(1).expand(B, Vv, N)
    cnt = torch.zeros(B, Vv, G * G, device=ca.device).scatter_add_(2, idx, w)
    n = ma.float().sum(1).clamp(min=1).view(B, 1, 1)
    dens = (cnt * (G * G) / n).view(B * Vv, 1, G, G)
    maps = [dens] + [_blur(dens, k) for k in _gauss_kernels(ca.device)]
    return torch.log1p(torch.cat(maps, 1)).view(B, Vv, NCH, G, G)


class ViewsClusterer(nn.Module):
    def __init__(self, base, inject=None, heads=8):
        super().__init__()
        self.base = base                                       # an s1-style PairClusterer (focus input = switch)
        d = base.pair.in_features
        L = len(base.enc.layers)
        self.inject = tuple(inject) if inject else tuple(range(L // 4 - 1, L, L // 4))  # 4 meeting points (8 layers: 1,3,5,7)
        # each point also reads the heat at its own spot in every view, and where it sits in every view
        self.pt_in = nn.Linear(V * (NCH + 2), d)
        nn.init.zeros_(self.pt_in.weight), nn.init.zeros_(self.pt_in.bias)
        # view tokens: pooled heat-map cells (NCH values + cell centre) + which view they belong to
        self.cell_in = nn.Sequential(nn.Linear(NCH + 2, d), nn.GELU(), nn.Linear(d, d))
        self.view_emb = nn.Parameter(torch.randn(V, d) * 0.02)

        def enc_layer():
            return nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")

        self.view_self0 = enc_layer()                          # attention inside each view, before anything else
        self.view_self = nn.ModuleList([enc_layer() for _ in self.inject])
        self.p_norm = nn.ModuleList([nn.LayerNorm(d) for _ in self.inject])
        self.v_norm = nn.ModuleList([nn.LayerNorm(d) for _ in self.inject])
        self.p_from_v = nn.ModuleList([nn.MultiheadAttention(d, heads, batch_first=True) for _ in self.inject])
        self.v_from_p = nn.ModuleList([nn.MultiheadAttention(d, heads, batch_first=True) for _ in self.inject])
        self.gate = nn.Parameter(torch.zeros(len(self.inject)))     # points <- views, starts closed (= s1)

    def view_tokens(self, maps):
        B = maps.shape[0]
        pooled = F.avg_pool2d(maps.view(B * V, NCH, G, G), POOL)          # [B*V, NCH, g, g]
        g = G // POOL
        centre = (torch.arange(g, device=maps.device, dtype=torch.float32) + 0.5) / g * 2 * SPAN - SPAN
        cx, cy = torch.meshgrid(centre, centre, indexing="ij")
        feats = torch.cat([pooled.flatten(2).transpose(1, 2),
                           torch.stack([cx, cy], -1).view(1, g * g, 2).expand(B * V, -1, -1)], -1)
        t = self.cell_in(feats).view(B, V, g * g, -1) + self.view_emb[None, :, None, :]
        return t                                                            # [B, V, 144, d]

    def forward(self, xp, f, xa, ma):
        """xp [B, n, 16] sampled points (the ones that get labels), f [B, n] switch, xa [B, N, 16] ALL points,
        ma [B, N] True = real point (padding otherwise). -> (pair logits [B, n, n], noise logits [B, n])."""
        b = self.base
        mu, vec, sd, cov = basis(xa, ma)
        gen = None if self.training else torch.Generator(device=xa.device).manual_seed(0)  # fixed angles when evaluating
        rax, rsd = random_axes(cov.float(), gen)
        vec, sd = torch.cat([vec, rax], -1), torch.cat([sd, rsd], -1)
        maps = heat(project(xa, mu, vec, sd), ma)                           # [B, V, NCH, G, G]
        cp = project(xp, mu, vec, sd)                                       # [B, V, n, 2]
        B, n = xp.shape[:2]
        own = maps.flatten(3).gather(3, cell_index(cp).unsqueeze(2).expand(B, V, NCH, n))  # [B, V, NCH, n]
        pt_feat = torch.cat([own.permute(0, 3, 1, 2).reshape(B, n, V * NCH),
                             cp.permute(0, 2, 1, 3).reshape(B, n, V * 2).clamp(-SPAN, SPAN) / SPAN], -1)

        z = xp @ b.B
        h = b.inp(torch.cat([xp, torch.sin(z), torch.cos(z), f.unsqueeze(-1).to(xp.dtype)], -1))
        h = h + self.pt_in(pt_feat.to(h.dtype))
        vt = self.view_tokens(maps.to(h.dtype))
        T = vt.shape[2]
        vt = self.view_self0(vt.reshape(B * V, T, -1)).view(B, V * T, -1)
        k = 0
        for i, layer in enumerate(b.enc.layers):
            h = layer(h)
            if i in self.inject:
                q = self.p_norm[k](h)
                kv = self.v_norm[k](vt)
                h = h + torch.tanh(self.gate[k]) * self.p_from_v[k](q, kv, kv, need_weights=False)[0]
                vt = vt + self.v_from_p[k](kv, q, q, need_weights=False)[0]
                vt = self.view_self[k](vt.view(B * V, T, -1)).view(B, V * T, -1)
                k += 1
        h = b.norm(h)
        u = F.normalize(b.pair(h), dim=-1)
        return b.temp.exp() * (u @ u.transpose(1, 2)) + b.bias, b.noise(h).squeeze(-1)
