"""One connected region: of the strands the stroke model selects, only those of one connected area of the scalp are kept.

The area is the fusion mask of the selection (scribble_fusion/fuse_pair.combine: mean per root texel of the 256 scalp texture
>= 0.5, opened / closed by 2 texels; the DiffLocks scalp is one chart without cuts, so connected there = connected on the
head). Of its 8-connected components the one with the most selected strands stays; strands rooted elsewhere get probability 0.

    z = one(root_uv, lab, prob)        # dict(zone (S,) bool, parts, dropped) ; prob * zone gives a fusion mask in one piece
    m = largest(mask)                  # (H, W) bool: the largest component only
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

RES = 256
MARGIN = 3                             # texels (~2-3 mm): selected strands this close to the region belong to it
_N8 = np.ones((3, 3), bool)


def largest(mask, weight=None):
    """mask's 8-connected component with the largest sum of weight (default: its area)"""
    mask = np.asarray(mask, bool)
    L, n = ndimage.label(mask, _N8)
    if n < 2:
        return mask
    s = ndimage.sum_labels(mask if weight is None else weight, L, np.arange(1, n + 1))
    return L == 1 + int(np.argmax(s))


def _mask(root_uv, values, region):
    from strokeapp import fusion
    f = fusion.fp()
    return f.combine([f.tex_prob(root_uv, np.asarray(values, np.float64))], region)[0]


def one(root_uv, lab, prob):
    """root_uv (S, 2), lab (S,) bool selection, prob (S,) -> dict(zone: (S,) bool, the strands that may stay selected;
    parts: how many pieces the selection had; dropped: selected strands outside the zone)"""
    from strokeapp import fusion
    lab = np.asarray(lab, bool)
    zone, parts = np.ones(len(lab), bool), 0
    if lab.any():
        region = fusion.region_of(root_uv)
        rc = np.clip(np.floor(np.asarray(root_uv) * RES).astype(np.int64), 0, RES - 1)
        rc = rc[:, 0], rc[:, 1]
        m = _mask(root_uv, lab, region)
        for i in range(5):                                          # again on what is left: the mask the fusion makes of it
            L, n = ndimage.label(m, _N8)
            if i == 0:
                parts = n
            if n == 0 or (i and n == 1):                            # nothing as large as a region / one piece
                break
            near, (r, c) = ndimage.distance_transform_edt(L == 0, return_indices=True)
            part = np.where(near <= MARGIN, L[r, c], 0)[rc]         # strand -> the component it is in or next to
            k = 1 + int(np.argmax(np.bincount(part[zone & lab], minlength=n + 1)[1:]))
            zone &= part == k
            m = _mask(root_uv, np.where(zone, prob, 0.0), region)
    return dict(zone=zone, parts=int(parts), dropped=int((lab & ~zone).sum()))
