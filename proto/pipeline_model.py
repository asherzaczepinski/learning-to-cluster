"""Asher's pipeline (Dec 20), "a combo of all our ideas":
  1. read every dimension (its histogram over ALL points: the graphs idea) and, knowing all the others, decide
  2. how much to BLUR that dimension (a 1-D mean-shift step with its own width) and
  3. how much to PRIORITIZE it (a weight), then
  4. pick the clustering technique (the router idea; picker.py) and
  5. cluster.
Steps 1-3 are the Planner below: a plain transformer over one token per dimension. It is trained through the frozen s1
(blur and weights are smooth, so the training signal reaches them). It starts with almost no blur and equal weights,
so before training the pipeline is s1 on the original data.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from graphs_model import NBIN, graphs

MAX_BLUR = 0.6     # widest blur, in standard deviations of the dimension
REF = 1024         # how many of all the points serve as neighbours for the blur


class Planner(nn.Module):
    def __init__(self, d=128, layers=4, heads=4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(2 * NBIN, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d, 2)          # per dimension: blur logit, weight logit
        nn.init.zeros_(self.head.weight)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor([-4.0, 0.0]))   # blur ~1% of MAX_BLUR, all weights equal

    def forward(self, xa, ma, xp):
        """-> blur widths [B, 16], weights [B, 16] (mean 1 over live dimensions), live [B, 16], pooled summary [B, d]."""
        g, live, _ = graphs(xa, ma, xp)
        e = self.enc(self.inp(g), src_key_padding_mask=~live)
        a, b = self.head(e).unbind(-1)
        blur = MAX_BLUR * torch.sigmoid(a) * live
        w = F.softplus(b + 0.5413) * live            # softplus(0.5413) = 1
        w = w / (w.sum(-1, keepdim=True) / live.sum(-1, keepdim=True).clamp(min=1)).clamp(min=1e-6)
        pooled = (e * live[..., None]).sum(1) / live.sum(-1, keepdim=True).clamp(min=1)
        return blur, w, live, pooled


def transform(xp, xa, ma, blur, w, live):
    """Blur each dimension of the sampled points by its own width (one mean-shift step along that dimension, with up to
    REF of all the points as neighbours), weight it, and rescale like any model input. -> [B, n, 16]."""
    B, n, D = xp.shape
    mu = (xa * ma[..., None]).sum(1, keepdim=True) / ma.sum(1, keepdim=True)[..., None].clamp(min=1)
    sd = (((xa - mu) ** 2) * ma[..., None]).sum(1, keepdim=True).div(ma.sum(1, keepdim=True)[..., None].clamp(min=1)).sqrt().clamp(min=1e-6)
    zp, za = (xp - mu) / sd, (xa - mu) / sd
    ref = za[:, :REF]                                                     # puzzles arrive shuffled: a random subset
    rm = ma[:, :REF].float()
    diff = zp[:, :, None, :] - ref[:, None, :, :]                         # [B, n, R, 16]
    s = blur.clamp(min=1e-3)[:, None, None, :]
    k = torch.exp(-0.5 * (diff / s) ** 2) * rm[:, None, :, None]
    zb = (k * ref[:, None, :, :]).sum(2) / k.sum(2).clamp(min=1e-12)
    zb = torch.where(blur[:, None, :] > 2e-3, zb, zp)                     # no blur: keep the point as it is
    # back to the original units before weighting: s1 was trained on data whose dimensions keep their own spreads
    # (Dec 20 smoke test: standardizing each dimension changed s1's answers by up to 9 logits at zero blur)
    xw = zb * sd * w[:, None, :] * live[:, None, :]                       # blurred + weighted, centred on all points
    # keep the sample's own centre and overall spread (s1's inputs are a sample of a dataset scaled as a whole), so no
    # blur + equal weights gives back exactly the input
    ref_sd = ((xp - mu) * live[:, None, :]).pow(2).sum((1, 2), keepdim=True).sqrt()
    new_sd = xw.pow(2).sum((1, 2), keepdim=True).sqrt().clamp(min=1e-9)
    return (mu + xw * ref_sd / new_sd) * live[:, None, :]
