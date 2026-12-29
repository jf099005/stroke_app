"""The hair's flow drawn on the bald head: an arrow per scalp cell, from any angle (result panel, tab 頭皮髮流).

    fields = measured(positions, root_uv)             # the hair's own root directions (seamflow.field): (F, n) per cell
    tex = source_texture(source, root_uv, cols)       # the scalp in the color of the hair rooted there
    img = render(yaw, pitch, win, F, n, tex)          # (SIZE, SIZE, 3) uint8

F (64, 64, 2): (row, col) components in each cell's tangent plane, |F| = how well the cell's strands agree (1 = all the same
way). Arrows run root -> tip direction, their length is |F|. The whole head is drawn with 2 x 2 cells averaged (32 x 32
arrows), a view zoomed in by >= FINE with all 64 x 64. Cells turned away from the camera or behind an ear are left out.
Not strokeapp.flow's field (tangents of all strands passing over a cell): only the strands rooted in the cell, first 3 cm.
"""
from __future__ import annotations

import collections
import threading

import cv2
import numpy as np

from strokeapp import fusion, raster, seamflow

SIZE = 1024                      # image side: twice the other previews', or the arrows are a few pixels long
FINE = 2.0                       # zoom from which every cell has its own arrow
FILL = 0.9                       # length of an arrow of |F| = 1, in cells
DIM = 0.45                       # the scalp's color under the arrows
_HEADS, _LOCK = collections.OrderedDict(), threading.Lock()


def measured(positions, root_uv):
    """the root-direction field of a hair -> (F (64, 64, 2), n (64, 64) strands per cell). Strands of length 0 (roots that
    holefill added, in the hair before it) do not count"""
    ok = np.abs(positions[:, -1] - positions[:, 0]).max(1) > 0
    return seamflow.field(positions[ok], root_uv[ok])


def pool(F, n):
    """2 x 2 cells -> 1, weighted by n"""
    G = len(n) // 2
    s = lambda a: a.reshape(G, 2, G, 2, -1).sum((1, 3))  # noqa: E731
    m = s(n.astype(np.float64))
    return s(F * n[..., None]) / np.maximum(m, 1e-12), m[..., 0]


def source_texture(source, root_uv, cols):
    """(256, 256, 3) linear RGB: the hair region, each texel in the color (cols: per source) of most of its roots (texels
    without one: the nearest that has), NaN outside"""
    from scipy.ndimage import distance_transform_edt
    R = 256
    t = np.clip(np.floor(np.asarray(root_uv) * R).astype(np.int64), 0, R - 1)
    c = np.stack([np.bincount(t[source == k] @ (R, 1), minlength=R * R) for k in range(len(cols))]).reshape(-1, R, R)
    r, q = distance_transform_edt(c.sum(0) == 0, return_indices=True)[1]
    tex = np.float32(cols)[c.argmax(0)[r, q]]
    tex[~fusion.region_of(root_uv)] = np.nan
    return tex


def _head(yaw, pitch, win):
    k = (yaw, pitch, None if win is None else tuple(round(float(x), 5) for x in win))
    with _LOCK:
        v = _HEADS.get(k)
    if v is None:
        v = raster.head_view(yaw, pitch, SIZE, win=win)
        with _LOCK:
            _HEADS[k] = v
            while len(_HEADS) > 16:
                _HEADS.popitem(last=False)
    return v


def render(yaw, pitch, win, F, n, tex):
    v = _head(yaw, pitch, win)
    img = np.ascontiguousarray(raster.shade_head(v, tex * DIM))
    if win is None or win[2] < FINE:
        F, n = pool(F, n)
    G = len(n)
    cell = 256 // G
    S = fusion.scalp_maps()
    i = np.argwhere((n > 0) & (np.linalg.norm(F, axis=-1) >= seamflow.MIN_LEN))
    if not len(i):
        return img
    t = i * cell + cell // 2
    X, E = S["pos"][t[:, 0], t[:, 1]], S["frame"][t[:, 0], t[:, 1]]
    d = np.einsum("nij,nj->ni", E[..., :2], F[i[:, 0], i[:, 1]])
    h = 0.5 * FILL * cell * fusion.texel_size()
    p = raster.project(np.stack([X - h * d, X, X + h * d], 1), yaw, pitch, SIZE, win)
    c = np.round(p[:, 1]).astype(int)
    on = ((c >= 0) & (c < SIZE)).all(1)
    seen = v["tex"][c[on, 1], c[on, 0]]
    on[on] = (seen[:, 0] >= 0) & (np.abs(seen * 256 - t[on]).max(1) <= 1.5 * cell)
    w = 1 if win is None else 2
    q = np.round(p[on][:, [0, 2]] * 16).astype(int)                        # (sub-pixel: shift = 4)
    for col, k in (((12, 12, 14), w + 2), ((255, 255, 255), w)):           # a dark rim, so that they read on any color
        for a, b in q:
            cv2.arrowedLine(img, tuple(map(int, a)), tuple(map(int, b)), col, k, cv2.LINE_AA, 4, 0.35)
    return img
