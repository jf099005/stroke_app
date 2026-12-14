"""Strands -> wisps (groups of similar strands), and a strand selection decided per wisp by majority.

The grouping is the one of Strands2Cards (Takayama et al., SIGGRAPH Asia 2025, sec. 3.1): strands resampled to 100
vertices, the hair's center of mass at the origin, feature = [root position (3), PCA of the other vertices (16)],
k-means with the L2 distance.

How many: the paper uses 100 - 500. For a circled region 300 makes the selection less scattered on the scalp at about the same IoU;
thin highlights are narrower than such wisps and get voted away, they need ~2000 (README).

    w = cluster(positions, k)          # (S,) wisp id of every strand
    lab2 = vote(lab, w)                # (S,) bool: each wisp as the majority of its strands
"""
from __future__ import annotations

import numpy as np
import torch

L, DIM = 100, 16
ITERS = 25


def _resample(P, n, dev, chunk=20000):
    """(S, K, 3) -> (S, n, 3) torch float32 on dev, uniform in arc length"""
    out = []
    t = torch.linspace(0, 1, n, device=dev)
    for i in range(0, len(P), chunk):
        X = torch.as_tensor(np.ascontiguousarray(P[i:i + chunk], np.float32), device=dev)
        u = torch.cumsum(torch.diff(X, dim=1).norm(dim=-1), 1)
        u = torch.cat([torch.zeros_like(u[:, :1]), u], 1)
        u = u / u[:, -1:].clamp(min=1e-9)
        j = torch.searchsorted(u.contiguous(), t.expand(len(X), n).contiguous(), right=True).clamp(1, X.shape[1] - 1)
        u0, u1 = u.gather(1, j - 1), u.gather(1, j)
        w = ((t - u0) / (u1 - u0).clamp(min=1e-9)).clamp(0, 1)[..., None]
        g = lambda k: X.gather(1, k[..., None].expand(-1, -1, 3))                          # noqa: E731
        out.append(g(j - 1) * (1 - w) + g(j) * w)
    return torch.cat(out)


def features(positions, dev=None, dim=DIM):
    """(S, 3 + dim) torch features (meters): root position, PCA coordinates of the other vertices"""
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    X = _resample(positions, L, dev)
    X = X - X.mean((0, 1))
    root, u = X[:, 0], X[:, 1:].flatten(1)
    u = u - u.mean(0)
    _, V = torch.linalg.eigh((u.T @ u).double())                                          # ascending
    return torch.cat([root, u @ V[:, -dim:].flip(1).float()], 1)


def _nearest(F, C, chunk=20000):
    d, j = zip(*(torch.cdist(F[i:i + chunk], C).min(1) for i in range(0, len(F), chunk)))
    return torch.cat(d), torch.cat(j)


def kmeans(F, k, iters=ITERS, seed=0):
    """k-means++ seeding, Lloyd iterations (an empty cluster restarts at the worst-fitted strand) -> (S,) ids torch.
    Sums are done on integers (units of 2^-24 m): float sums on the GPU depend on the order of the threads, and the same
    hair would be grouped differently every time"""
    k = min(int(k), len(F))
    g = torch.Generator(device=F.device).manual_seed(seed)
    Q = (F.double() * 2 ** 24).round().long()
    C = F[torch.randint(len(F), (1,), generator=g, device=F.device)]
    d = ((F - C) ** 2).sum(1)
    for _ in range(k - 1):
        p = torch.cumsum((d.double() * 2 ** 24).long() + 1, 0)                            # ~ squared distance to C
        u = torch.rand(1, generator=g, device=F.device, dtype=torch.float64) * p[-1].double()
        c = F[torch.searchsorted(p, u.long()).clamp(max=len(F) - 1)]
        C = torch.cat([C, c])
        d = torch.minimum(d, ((F - c) ** 2).sum(1))
    for _ in range(iters):
        dist, j = _nearest(F, C)
        n = torch.bincount(j, minlength=k)
        new = torch.zeros(k, F.shape[1], dtype=torch.long, device=F.device).index_add_(0, j, Q)
        new = (new.double() / n.clamp(min=1)[:, None] / 2 ** 24).float()
        e = torch.nonzero(n == 0)[:, 0]
        if len(e):
            new[e] = F[dist.topk(len(e)).indices]
        done = bool((new - C).norm(dim=1).max() < 1e-5)
        C = new
        if done:
            break
    return _nearest(F, C)[1]


def cluster(positions, k, seed=0):
    """(S, K, 3) strands (m) -> (S,) int32 wisp ids"""
    with torch.no_grad():
        w = kmeans(features(positions), k, seed=seed).cpu().numpy().astype(np.int32)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return w


def fraction(lab, w):
    """(W,) fraction of every wisp's strands that are selected"""
    n = np.bincount(w)
    return np.bincount(w, weights=np.asarray(lab, np.float64), minlength=len(n)) / np.maximum(n, 1)


def vote(lab, w):
    """(S,) bool: a wisp with more than half of its strands selected is selected as a whole, otherwise not at all"""
    return (fraction(lab, w) > 0.5)[w]
