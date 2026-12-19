"""Asher's idea (Dec 19): let the transformer name each point's cluster DIRECTLY -- no pair matrix, no merging step.

Q learned "slot" queries read the point features (a small transformer decoder, like DETR / Mask2Former); every
point then picks a slot (softmax over slots). Cluster names are arbitrary, so the loss first matches true clusters
to slots in the best order (Hungarian matching), then is plain cross-entropy "this point belongs to that slot".
Decoding = argmax: the clusters are simply the slots that received points. The number of clusters falls out.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


class SlotHead(nn.Module):
    def __init__(self, d=128, q=64, layers=3, heads=4):
        super().__init__()
        self.q = nn.Parameter(torch.randn(q, d) * 0.02)
        layer = nn.TransformerDecoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.dec = nn.TransformerDecoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.kq = nn.Linear(d, d)
        self.kp = nn.Linear(d, d)

    def forward(self, h):
        """h: point features [B, N, d] -> assignment logits [B, N, Q]."""
        q = self.norm(self.dec(self.q.expand(h.shape[0], -1, -1), h))
        return (self.kp(h) @ self.kq(q).transpose(1, 2)) / h.shape[-1] ** 0.5


def slot_loss(logits, y):
    """Hungarian-matched cross-entropy. logits [B, N, Q], y [B, N] (-1 = noise, ignored)."""
    lp = F.log_softmax(logits.float(), -1)
    tgt = torch.full(y.shape, -100, dtype=torch.long, device=y.device)
    lpc = lp.detach().cpu()
    yc = y.cpu()
    for b in range(y.shape[0]):
        cl = [c for c in torch.unique(yc[b]).tolist() if c >= 0]
        if not cl:
            continue
        cost = torch.stack([-lpc[b][yc[b] == c].mean(0) for c in cl])  # [C, Q]: mean -log p(point of c -> slot q)
        ri, ci = linear_sum_assignment(cost.numpy())
        for i, j in zip(ri, ci):
            tgt[b][y[b] == cl[i]] = int(j)
    return F.nll_loss(lp.reshape(-1, lp.shape[-1]), tgt.reshape(-1), ignore_index=-100)


@torch.no_grad()
def slot_labels(logits, noise_prob=None):
    """[N, Q] logits -> labels; points the noise head calls noise -> -1."""
    lab = logits.argmax(-1).cpu().numpy()
    lab = np.unique(lab, return_inverse=True)[1]
    if noise_prob is not None:
        lab = np.where(noise_prob > 0.5, -1, lab)
    return lab
