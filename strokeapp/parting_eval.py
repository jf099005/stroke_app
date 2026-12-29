"""Helpers for evaluating saved drag fusions: load one's inputs (load), the root directions of the strand pairs across the
seam (pairs), a render (shade). ../view_keep imports them from here. (The growth-line joining this file once compared,
strokeapp.parting, was removed: strokeapp.seamflow covers it; LOG [8], [30].)"""
from __future__ import annotations

import json
import os

import numpy as np

from strokeapp import fusion, hairsrc, raster, rescue_eval

RES = 256
ROOT = 0.02                      # m: the root direction = the chord to 2 cm along the strand
BROWN = np.float32([0.10, 0.045, 0.03])


def load(folder):
    """a saved drag fusion, or the name of a disc case of strokeapp.rescue_eval (no refine, all strands)"""
    if folder in rescue_eval.CASES:
        a, b, where, rad, d, deg = rescue_eval.CASES[folder]
        return dict(a=a, b=b, prob=rescue_eval.pick(hairsrc.load(a), where, rad), d=d, deg=deg, orient="keep", preset="none", max_strands=None)
    m = json.load(open(os.path.join(folder, "meta.json")))
    r = m["regions"][0] if "regions" in m else dict(m["a"], d=m["d"], deg=m["deg"], orient=m["orient"])
    f = os.path.join(folder, "selected_a.npy")
    prob = np.load(f if os.path.isfile(f) else os.path.join(folder, "prob_a.npy")).astype(np.float32)
    return dict(a=r["spec"], b=m["b"]["spec"], prob=prob, d=r["d"], deg=r["deg"], orient=r["orient"], preset=m["preset"],
                max_strands=m["max_strands"])


def _texel(uv):
    return np.clip(np.floor(np.asarray(uv) * RES).astype(np.int64), 0, RES - 1)


def _arc(P):
    return np.concatenate([np.zeros((len(P), 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), 1)], 1)


def root_dirs(P, uv):
    """(N, 3) unit root direction in the local scalp frame (row, col, normal)"""
    t = _texel(uv)
    k = np.minimum((_arc(P) < ROOT).sum(1), P.shape[1] - 1)
    d = P[np.arange(len(P)), k].astype(np.float64) - P[:, 0]
    d = np.einsum("sji,sj->si", fusion.scalp_maps()["frame"][t[:, 0], t[:, 1]], d)
    return d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)


def pairs(z, lines=None):
    """strands across the seam < 4 mm apart -> angle (deg), diverging (bool), (row, col), within 6 mm of one of `lines`
    (texel polylines) (bool)"""
    from scipy.spatial import cKDTree
    P, s, uv = z["positions"], z["source"], z["root_uv"]
    F = fusion.scalp_maps()["frame"]
    d, t = root_dirs(P, uv), _texel(uv)
    D = np.einsum("sij,sj->si", F[t[:, 0], t[:, 1]], d)
    out = []
    for k in (0, 1):
        i, o = np.flatnonzero(s == k), np.flatnonzero(s != k)
        dist, j = cKDTree(P[o, 0]).query(P[i, 0])
        q = dist < 0.004
        i, j = i[q], o[j[q]]
        e = P[j, 0] - P[i, 0]
        e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
        out.append(np.c_[np.degrees(np.arccos(np.clip((D[i] * D[j]).sum(1), -1, 1))), ((D[j] - D[i]) * e).sum(1) > 0.3, uv[i] * 256 - 0.5])
    x = np.concatenate(out)
    near = np.zeros(len(x), bool)
    if lines and len(x):
        near = cKDTree(np.concatenate(lines)).query(x[:, 2:])[0] * fusion.texel_size() < 0.006
    return x[:, 0], x[:, 1] > 0, x[:, 2:], near


def shade(z, yaw, pitch, c, color=None, win=None):
    a = np.tile(BROWN, (len(z["positions"]), 1)) if color is None else color[z["source"]]
    return raster.shade(raster.view(z["positions"], yaw, pitch, center=c, win=win), a * raster.strand_jitter(len(a))[:, None])
