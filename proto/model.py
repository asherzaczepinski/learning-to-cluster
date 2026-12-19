"""A transformer that reads a whole point cloud and outputs, for every pair of
points, the probability that they belong to the same cluster.

No positional encodings: the points are a set, so shuffling the input just
shuffles the output (permutation equivariance), exactly what clustering needs.
Predicting pairs instead of labels sidesteps "label switching" (cluster 1 vs
cluster 2 are arbitrary names) and never fixes the number of clusters.
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import AgglomerativeClustering


class PairClusterer(nn.Module):
    DENSITY_K = (4, 12, 32)

    def __init__(self, d=128, layers=6, heads=4, fourier=32, sigma=2.0, seed=0, focus=False, in_dim=2, density=False, extra=0):
        super().__init__()
        self.focus = focus  # extra input channel: 1 = point to cluster, 0 = context only
        # Asher's density idea (Dec 18): give every point "how crowded is my neighborhood" at three scales.
        self.density = density
        self.extra = extra  # caller-supplied per-token features (grid.py: how many points a grid square holds)
        g = torch.Generator().manual_seed(seed)
        # Random Fourier features let attention see fine local structure from raw coordinates.
        self.register_buffer("B", torch.randn(in_dim, fourier, generator=g) * sigma)
        self.inp = nn.Sequential(nn.Linear(in_dim + 2 * fourier + int(focus) + len(self.DENSITY_K) * int(density) + extra, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.pair = nn.Linear(d, d)
        self.temp = nn.Parameter(torch.tensor(math.log(10.0)))
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.noise = nn.Linear(d, 1)

    def encode(self, x, f=None, e=None, pad=None):
        """x: [B, N, 2] (f: [B, N] focus flags if focus=True; e: [B, N, extra]; pad: [B, N] True = padding token)
        -> per-point features [B, N, d]."""
        z = x @ self.B
        parts = [x, torch.sin(z), torch.cos(z)]
        if self.focus:
            parts.append((torch.ones_like(x[..., :1]) if f is None else f.unsqueeze(-1)).to(x.dtype))
        if self.density:
            parts.append(self.local_density(x))
        if self.extra:
            parts.append(e.to(x.dtype))
        h = self.inp(torch.cat(parts, -1))
        return self.norm(self.enc(h, src_key_padding_mask=pad))

    def local_density(self, x):
        """-> [B, N, 3]: log distance to the 4th / 12th / 32nd nearest neighbor, minus its average over the
        puzzle (negative = more crowded than usual here). Small k sees fine detail, large k the broad shape."""
        n = x.shape[1]
        ks = [min(k, n - 1) for k in self.DENSITY_K]
        d = torch.cdist(x.float(), x.float())
        kth = d.topk(max(ks) + 1, dim=-1, largest=False).values  # column 0 is the point itself
        ld = torch.log(kth[..., ks] + 1e-6)
        return (ld - ld.mean(1, keepdim=True)).to(x.dtype)

    def forward(self, x, f=None):
        """x: [B, N, 2] -> (same-cluster logits [B, N, N], noise logits [B, N])."""
        h = self.encode(x, f)
        u = F.normalize(self.pair(h), dim=-1)
        logits = self.temp.exp() * (u @ u.transpose(1, 2)) + self.bias
        return logits, self.noise(h).squeeze(-1)


def loss_fn(logits, noise_logits, y):
    """BCE on every off-diagonal pair, plus BCE on 'is this point noise?'."""
    y = y.long()
    real = y >= 0
    same = (y[:, :, None] == y[:, None, :]) & real[:, :, None] & real[:, None, :]
    n = y.shape[1]
    off = ~torch.eye(n, dtype=torch.bool, device=y.device)
    pair = F.binary_cross_entropy_with_logits(logits[:, off], same[:, off].float())
    nz = F.binary_cross_entropy_with_logits(noise_logits, (~real).float())
    return pair + 0.5 * nz, pair.item(), nz.item()


@torch.no_grad()
def predict(model, x, device):
    """x: [N, 2] numpy -> (labels [N] with -1 for noise, pair probs [N, N])."""
    model.eval()
    t = torch.from_numpy(x[None]).to(device)
    logits, nl = model(t)
    P = torch.sigmoid(logits[0]).cpu().numpy()
    noise = torch.sigmoid(nl[0]).cpu().numpy() > 0.5
    return decode(P, noise), P


def decode(P, noise):
    """Turn the pair matrix into clusters: average-linkage merging while the
    average 'same cluster' probability between two groups stays above 1/2.
    The number of clusters falls out on its own (including just one)."""
    labels = np.full(len(P), -1)
    keep = np.where(~noise)[0]
    if len(keep) == 0:
        return labels
    if len(keep) == 1:
        labels[keep] = 0
        return labels
    D = 1 - (P[np.ix_(keep, keep)] + P[np.ix_(keep, keep)].T) / 2
    np.fill_diagonal(D, 0)
    ag = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average", distance_threshold=0.5)
    labels[keep] = ag.fit_predict(D)
    return labels
