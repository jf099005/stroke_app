"""Keep strands out of the head after the Perm projection (strokeapp.perm.refine).

Perm has no collision handling, and near a parting its decoded strands can be the average of the two sides: they run
straight down through the skull and come out of the face (the eye sockets of Perm's head make it obvious). Measured on
one projection: 0.5 % of the strands more than 2 cm deep, 0.06 % before it.

    Y, n = replace_through(Y, P)         # strands deep inside the head take the shape of a nearby good strand
    X, n = push_out(X)                   # what is still slightly inside is moved to the surface

"The head" is the union of the DiffLocks body and Perm's head (neck up), as a signed distance grid in DiffLocks strand
coordinates (meters), computed once and cached in data/app/head_sdf.npz.
"""
from __future__ import annotations

import os
import threading

import numpy as np

H = 0.002                        # grid step (m)
DEEP = 0.007                     # deeper than this = runs through the head
EPS = 0.0005                     # push_out: ends this far outside, starts when this far inside
ROOT_TOL, FREE = 0.003, 0.008    # roots lie up to ~3 mm under the union of the two heads: allowed there, fading over 8 mm
FILL = 0.01                      # face: hollows narrower than ~2 FILL (eye sockets) count as inside, or strands get pushed into them
STEP = 8                         # push_out works on every STEP-th point
Y_MIN = -0.12                    # Perm head coordinates / scale: the grid ends at the neck (no shoulders)
_SDF = None
_LOCK = threading.Lock()
_NB = None


def _heads():
    """[(verts, faces)] of the DiffLocks body and Perm's head, in DiffLocks strand coordinates (m)"""
    from recon import geometry as geo
    from strokeapp import raster
    sc = geo.scene()
    M = np.asarray(sc["hair"], np.float64)
    out = []
    for V, F in ((sc["verts"], sc["faces"]), raster.perm_head()):
        W = (np.asarray(V, np.float64) - M[:3, 3]) @ np.linalg.inv(M[:3, :3]).T       # inverse of mpf.hair_world
        out.append((np.stack([W[:, 0], W[:, 2], -W[:, 1]], 1), np.asarray(F, np.int64)))
    return out


def sdf():
    """(grid (nx, ny, nz) float32 signed distance in m, < 0 inside; origin (3,))"""
    global _SDF
    with _LOCK:
        if _SDF is None:
            from strokeapp import perm
            path = os.path.join(perm.DATA, "head_sdf.npz")
            if os.path.isfile(path):
                d = np.load(path)
                _SDF = d["grid"], d["origin"]
                return _SDF
            import igl
            heads = _heads()
            V = heads[1][0]
            lo, hi = V.min(0) - 0.015, V.max(0) + 0.015
            s, R, t = perm.align()
            lo[1] = max(lo[1], Y_MIN + float((-t @ R / s)[1]))
            ax = [np.arange(a, b, H) for a, b in zip(lo, hi)]
            Q = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
            g = np.full(len(Q), np.inf)
            for V, F in heads:
                d = np.sqrt(igl.point_mesh_squared_distance(Q, V, F)[0])
                g = np.minimum(g, np.where(np.abs(igl.fast_winding_number_for_meshes(V, F, Q)) > 0.5, -d, d))
            g = g.reshape([len(a) for a in ax])
            face = (Q @ R.T * s + t)[:, 2].reshape(g.shape) > 0          # Perm coordinates: in front of the ears
            from scipy.ndimage import distance_transform_edt
            closed = FILL - distance_transform_edt(g < FILL) * H          # morphological closing
            g = np.where(face & (closed < g - H), closed, g)
            _SDF = g.astype(np.float32), lo
            np.savez_compressed(path, grid=_SDF[0], origin=lo)
        return _SDF


def _numba():
    import numba

    @numba.njit(cache=True, nogil=True)
    def at(G, o, x, y, z, g):
        """trilinear signed distance (+1 outside the grid) and its gradient into g"""
        a, b, c = (x - o[0]) / H, (y - o[1]) / H, (z - o[2]) / H
        i, j, k = int(np.floor(a)), int(np.floor(b)), int(np.floor(c))
        if i < 0 or j < 0 or k < 0 or i + 1 >= G.shape[0] or j + 1 >= G.shape[1] or k + 1 >= G.shape[2]:
            return 1.0
        a, b, c = a - i, b - j, c - k
        v = 0.0
        g[:] = 0
        for p in range(2):
            wa, da = (a, 1.0) if p else (1 - a, -1.0)
            for q in range(2):
                wb, db = (b, 1.0) if q else (1 - b, -1.0)
                for r in range(2):
                    wc, dc = (c, 1.0) if r else (1 - c, -1.0)
                    f = G[i + p, j + q, k + r]
                    v += wa * wb * wc * f
                    g[0] += da * wb * wc * f
                    g[1] += wa * db * wc * f
                    g[2] += wa * wb * dc * f
        return v

    @numba.njit(cache=True, nogil=True)
    def depth(G, o, X, out):
        g = np.empty(3)
        for s in range(X.shape[0]):
            m = 0.0
            for p in range(X.shape[1]):
                m = max(m, -at(G, o, X[s, p, 0], X[s, p, 1], X[s, p, 2], g))
            out[s] = m

    @numba.njit(cache=True, nogil=True)
    def push(G, o, X, s0, s1, iters, moved):
        """in place, strands s0..s1: on every STEP-th point, points deeper than allowed (ROOT_TOL at the root, 0 from
        FREE m along the strand on) go to the surface along the gradient, the displacement smoothed along the strand, a
        few rounds; then the displacement is interpolated (Catmull-Rom) to all points. The root stays"""
        P = X.shape[1]
        C = (P - 2) // STEP + 2
        idx = np.array([min(c * STEP, P - 1) for c in range(C)])
        g, D, E, T, Q, tol = np.empty(3), np.empty((C, 3)), np.empty((C, 3)), np.empty((C, 3)), np.empty((C, 3)), np.empty(C)
        for s in range(s0, s1):
            L = 0.0
            for c in range(C):
                Q[c] = X[s, idx[c]]
                if c:
                    L += np.sqrt(((Q[c] - Q[c - 1]) ** 2).sum())
                tol[c] = ROOT_TOL * max(0.0, 1 - L / FREE)
            T[:] = 0
            for it in range(iters):
                hit = False
                D[:] = 0
                for c in range(1, C):
                    v = at(G, o, Q[c, 0], Q[c, 1], Q[c, 2], g) + tol[c]
                    if v < -EPS:
                        m = np.sqrt(g[0] ** 2 + g[1] ** 2 + g[2] ** 2)
                        if m > 1e-12:
                            D[c] = (EPS - v) * g / m
                            hit = True
                if not hit:
                    break
                moved[s] = True
                for _ in range(2):
                    E[:] = D
                    for c in range(1, C):
                        for a in range(3):                       # wider support, but never less than the push itself
                            z = 0.25 * E[c - 1, a] + 0.5 * E[c, a] + 0.25 * E[min(c + 1, C - 1), a]
                            D[c, a] = E[c, a] if abs(E[c, a]) > abs(z) else z
                for c in range(1, C):
                    for a in range(3):
                        T[c, a] += D[c, a]
                        Q[c, a] += D[c, a]
            if moved[s]:
                for c in range(C - 1):
                    n = idx[c + 1] - idx[c]
                    for a in range(3):
                        p1, p2 = T[c, a], T[c + 1, a]
                        m1 = 0.5 * (p2 - T[c - 1, a]) if c else p2 - p1
                        m2 = 0.5 * (T[c + 2, a] - p1) if c + 2 < C else p2 - p1
                        for j in range(1, n + 1):
                            u = j / n
                            X[s, idx[c] + j, a] += ((2 * u ** 3 - 3 * u ** 2 + 1) * p1 + (u ** 3 - 2 * u ** 2 + u) * m1
                                                    + (3 * u ** 2 - 2 * u ** 3) * p2 + (u ** 3 - u ** 2) * m2)
    return depth, push


def _nb():
    global _NB
    with _LOCK:
        if _NB is None:
            _NB = _numba()
    return _NB


def depth(X):
    """(N,) how deep each strand gets into the head (m, 0 = never inside)"""
    G, o = sdf()
    out = np.zeros(len(X))
    _nb()[0](G, o, np.ascontiguousarray(X, np.float64), out)
    return out


def replace_through(Y, P, k=12):
    """strands of Y deeper than DEEP: the shape (points relative to the root) of one of the k nearest-rooted good strands,
    the one that looks most like the strand before Perm (P), so the right side of a parting -> (Y, how many)"""
    from scipy.spatial import cKDTree
    d = depth(Y)
    bad, good = np.flatnonzero(d > DEEP), np.flatnonzero(d < 0.5 * DEEP)
    if not len(bad) or len(good) < k:
        return Y, 0
    Y = Y.copy()
    nn = good[cKDTree(Y[good, 0]).query(Y[bad, 0], k=k)[1]]                                 # (B, k)
    best, cost = None, np.full(len(bad), np.inf)
    ref = P[bad] - P[bad, :1]
    for j in range(k):
        C = Y[nn[:, j]] - Y[nn[:, j], :1]
        c = np.linalg.norm(C[:, ::8] - ref[:, ::8], axis=-1).mean(1) + 5 * depth(C + Y[bad, :1])
        best = C if best is None else np.where((c < cost)[:, None, None], C, best)
        cost = np.minimum(cost, c)
    Y[bad] = best + Y[bad, :1]
    return Y, len(bad)


def push_out(X, iters=15):
    """points still inside the head -> the surface (see push) -> (X, how many strands changed)"""
    from concurrent.futures import ThreadPoolExecutor
    G, o = sdf()
    push = _nb()[1]
    X64, moved = np.array(X, np.float64, order="C"), np.zeros(len(X), bool)
    T = max(1, (os.cpu_count() or 4) - 2)
    cut = np.linspace(0, len(X), 4 * T + 1).astype(int)
    with ThreadPoolExecutor(T) as ex:
        list(ex.map(lambda i: push(G, o, X64, cut[i], cut[i + 1], iters, moved), range(4 * T)))
    return X64.astype(np.float32), int(moved.sum())
