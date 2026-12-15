"""Strand selection without the stroke network: the stroke is drawn on a rasterization of the 3D hair itself, and
the strands are decided from that rasterization directly.

1. projection: the view's strand id map (raster.view, one strand per pixel = the front-most one) gives, for every strand
   seen in that view, how many of its pixels there are (vis) and how many of them are inside the stroke (hit).
2. PCA partition: the hair is split into n parts by recursive bisection along the first principal axis of the strands'
   features (wisps.features: root position + PCA 16 of the shape), at the median, always the largest part first.
   Strands of one part run together (same place, same course), so the hidden strands of a part go with what is seen of it.
3. probability per strand and view: score(part) = sum hit / sum vis over the part's strands seen in the view (0 if none is
   seen); prob = (hit + PRIOR * score) / (vis + PRIOR): a strand seen with many pixels follows the stroke, a hidden one
   (vis = 0) its part. Several views: max (union), as the network's.

Strands hidden behind the stroke but of a part that is seen elsewhere (e.g. the back of the head behind a stroke on the
forehead) are not selected: the network mode selects them (LOG).

    ids = pca_parts(positions, 512)                         # (S,) int32
    prob, st = score({yaw: (strand_id_map, stroke)}, ids)   # (S,) float32, stats
"""
from __future__ import annotations

import numpy as np

PRIOR = 4.0             # pixels: how much a seen strand's own pixels weigh against its part
SUB = 4096              # strands per principal axis estimate


def pca_parts(positions, n, seed=0):
    """(S, K, 3) strands -> (S,) int32 part id: about n parts of about equal size (recursive PCA bisection)"""
    import torch
    from strokeapp import wisps
    with torch.no_grad():
        F = wisps.features(positions).cpu().numpy().astype(np.float64)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    rng = np.random.default_rng(seed)
    parts = [np.arange(len(F))]
    while len(parts) < n:
        i = max(range(len(parts)), key=lambda k: len(parts[k]))
        idx = parts[i]
        if len(idx) < 2:
            break
        X = F[idx]
        sub = X if len(X) <= SUB else X[rng.choice(len(X), SUB, replace=False)]
        mu = sub.mean(0)
        axis = np.linalg.svd(sub - mu, full_matrices=False)[2][0]
        t = (X - mu) @ axis
        o = np.argsort(t, kind="stable")
        h = len(o) // 2
        parts[i:i + 1] = [idx[o[:h]], idx[o[h:]]]
    out = np.empty(len(F), np.int32)
    for k, idx in enumerate(parts):
        out[idx] = k
    return out


def score(views, part, prior=PRIOR):
    """views {yaw: (ids (H, W) int, stroke (H, W) bool)}, part (S,) -> prob (S,) float32 (max over the views), stats"""
    S, P = len(part), int(part.max()) + 1
    prob = np.zeros(S, np.float64)
    seen = hit_any = 0
    for ids, st in views.values():
        h = ids >= 0
        vis = np.bincount(ids[h], minlength=S)[:S].astype(np.float64)
        hit = np.bincount(ids[h & st], minlength=S)[:S].astype(np.float64)
        sv = np.bincount(part, weights=vis, minlength=P)
        sh = np.bincount(part, weights=hit, minlength=P)
        sc = np.where(sv > 0, sh / np.maximum(sv, 1e-9), 0.0)
        prob = np.maximum(prob, (hit + prior * sc[part]) / (vis + prior))
        seen += int((vis > 0).sum())
        hit_any += int((hit > 0).sum())
    return prob.astype(np.float32), dict(parts=P, seen=seen, hit=hit_any)
