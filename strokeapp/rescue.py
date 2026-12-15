"""Drag fusion: keep the base hair's (B) strands whose root was cut away but whose rest does not touch the moved hair (A).

B's strands rooted in the placed region are deleted as a whole, also where they hang free far from A. Here the part of a
deleted strand after its last contact with A's hair volume (its "free part") is kept, and gets a root again:

    under  (default) as tuck, and the space right above A counts as A's too (up to ABOVE off the head): the strand comes out
           where A ends, A stays on top everywhere
    tuck   the root stays where it was, under A: the part up to the free part is pressed down to the head and
           comes out from under A (hidden like the interior strands of Luo et al. 2013, flat like hair under a hat)
    host   the free part is joined to a kept B strand that passes near it in the same direction (the host): from a
           root next to the host's, along the host, then over to the free part with a C1 displacement. Follows B's own flow
    curve  the root goes to the nearest free scalp point, a cubic Hermite curve joins it to the free part (the interior
           strand of Luo et al. 2013 / snap to surface + blend along curve, Blender)
    trim   no root: the strand is cut inside A's hair (clipping, as games do under a hat); root_uv = the old root's
    full   the strand as it was, overlap included (only a reference)

The free part itself keeps its shape (resampled). Survey, measurements: LOG.md.

    r = rescue(removed (N, K, 3), their root_uv, A (M, K, 3), kept B strands (S, K, 3), their root_uv, placed (256, 256))
    r["positions"], r["root_uv"], r["index"] (which of the removed ones), r["info"]
"""
from __future__ import annotations

import time

import numpy as np

MODES = ("under", "tuck", "host", "curve", "trim", "full")
H = 0.005                # voxel (m) of the hair volumes
REL = 0.1                # a voxel belongs to a hair where its density is at least this fraction of the typical density
TOL = 0.01               # contact with A after the cut point that is ignored (m of arc length in all)
MIN_FREE = 0.05          # shortest free part worth keeping (m)
MIN_FRAC = 0.3           # ... and at least this fraction of the strand
RING = 0.04              # hosts: kept strands rooted at most this far from the placed region (m)
LAM = 0.03               # direction (unit tangent) -> meters in the host search
COS = 0.7                # host and free part at the joint: at least this cosine (HairCS's blending threshold)
CAP = 4                  # strands per host
K_HOST = 64
HUG = 0.004              # tuck: height over the head of the part under A (m)
ABOVE = 0.08             # under: up to this height over the head (m)
GRID = 0.004             # _body's grid step (m)
TUCK = 0.01              # trim: the cut lies this far inside A's hair (m)


# ---------------------------------------------------------------- hair volumes
class Volume:
    """the space a hair fills: strand length per voxel, smoothed, thresholded relative to its typical value (so that it
    does not depend on the strand count, and single stray strands do not count)"""
    def __init__(self, P, lo, hi, rel=REL, h=H):
        from scipy.ndimage import gaussian_filter
        self.lo, self.h = np.asarray(lo) - 3 * h, h
        self.n = tuple(np.ceil((np.asarray(hi) - self.lo) / h).astype(int) + 4)
        D = np.zeros(int(np.prod(self.n)), np.float64)
        for i in range(0, len(P), 20000):
            X = P[i:i + 20000]
            s = np.linalg.norm(np.diff(X, axis=1), axis=-1)
            D += np.bincount(self._flat((X[:, 1:] + X[:, :-1]) / 2).ravel(), weights=s.ravel(), minlength=len(D))
        D = gaussian_filter(D.reshape(self.n), 1.0)
        self.occ = np.zeros(self.n, bool)
        if len(P):
            ref = np.median(D.ravel()[self._flat(P[::max(len(P) // 5000, 1)])])
            self.occ = D > rel * ref

    def _flat(self, X):
        c = np.clip(np.floor((X - self.lo) / self.h).astype(np.int64), 0, np.array(self.n) - 1)
        return (c[..., 0] * self.n[1] + c[..., 1]) * self.n[2] + c[..., 2]

    def has(self, X):
        out = np.empty(X.shape[:-1], bool)
        for i in range(0, len(X), 20000):
            out[i:i + 20000] = self.occ.ravel()[self._flat(X[i:i + 20000])]
        return out


def bounds(*Ps):
    Ps = [P for P in Ps if len(P)]
    return np.min([P.min((0, 1)) for P in Ps], 0), np.max([P.max((0, 1)) for P in Ps], 0)


def arc(P):
    """(N, K) arc length at every point"""
    s = np.linalg.norm(np.diff(P, axis=1), axis=-1)
    return np.concatenate([np.zeros((len(P), 1)), np.cumsum(s, 1)], 1)


def free_from(P, S, vol, tol=TOL):
    """(N,) first point index from which on the strand is free of vol (contacts adding up to <= tol are ignored);
    K = never, 0 = it does not touch vol at all"""
    inside = vol.has(P)
    seg = np.diff(S, axis=1) * (inside[:, 1:] | inside[:, :-1])
    after = np.concatenate([np.cumsum(seg[:, ::-1], 1)[:, ::-1], np.zeros((len(P), 1))], 1)      # contact from j to the tip
    ok = after <= tol
    q = np.argmax(ok, 1)
    q = np.where(inside[np.arange(len(P)), q], np.minimum(q + 1, P.shape[1] - 1), q)
    q[inside.all(1)] = P.shape[1]
    return q


def _tangent(P, j):
    n, K = np.arange(len(P)), P.shape[1]
    t = P[n, np.minimum(j + 3, K - 1)] - P[n, np.maximum(j - 3, 0)]
    return t / (np.linalg.norm(t, axis=-1, keepdims=True) + 1e-12)


def _resample(parts, K):
    """list of polylines (Li, 3) -> (N, K, 3), uniform in arc length"""
    out = np.empty((len(parts), K, 3), np.float32)
    t = np.linspace(0, 1, K)
    for i, X in enumerate(parts):
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
        for a in range(3):
            out[i, :, a] = np.interp(t * s[-1], s, X[:, a])
    return out


def _scalp_at(uv, what="pos"):
    from scipy.ndimage import map_coordinates
    from strokeapp import fusion
    M = fusion.scalp_maps()[what]
    c = (np.asarray(uv, np.float64) * len(M) - 0.5).T
    return np.stack([map_coordinates(M[..., a], c, order=1, mode="nearest") for a in range(3)], -1)


def _texel(uv):
    return np.clip(np.floor(np.asarray(uv) * 256).astype(np.int64), 0, 255)


# ---------------------------------------------------------------- a new root + the way to the free part
def _host(P, S, q, uv, A, B, uvB, placed, rng):
    """-> (positions, root_uv, ok) for the strands P with free part from q on"""
    from scipy.spatial import cKDTree
    from strokeapp import fusion
    N, K = P.shape[:2]
    out, ruv, ok = np.array(P, np.float32), np.array(uv, np.float32), np.zeros(N, bool)
    M = fusion.scalp_maps()
    edge = M["pos"][placed]
    if not len(B) or not len(edge) or not N:
        return out, ruv, ok
    near = np.flatnonzero(cKDTree(edge).query(B[:, 0])[0] < RING)
    if not len(near):
        return out, ruv, ok
    Bn = B[near].astype(np.float64)
    Sn = arc(Bn)
    Cn = np.concatenate([np.zeros((len(Bn), 1)), np.cumsum(np.diff(Sn, axis=1) * A.has(Bn)[:, 1:], 1)], 1)     # contact so far
    js = np.arange(4, K, 4)
    Tn = np.stack([_tangent(Bn, np.full(len(Bn), j)) for j in js], 1)
    F = np.concatenate([Bn[:, js], LAM * Tn], -1).reshape(-1, 6)
    n = np.arange(N)
    Q, Tq = P[n, q].astype(np.float64), _tangent(P.astype(np.float64), q)
    k = min(K_HOST, len(F))
    _, nn = cKDTree(F).query(np.concatenate([Q, LAM * Tq], 1), k=k, workers=-1)
    nn = nn.reshape(N, k)
    h, j = nn // len(js), js[nn % len(js)]
    gap = np.linalg.norm(Bn[h, j] - Q[:, None], axis=-1)
    cos = (Tn[h, nn % len(js)] * Tq[:, None]).sum(-1)
    sj = Sn[h, j]
    cost = (gap + LAM * (1 - cos) + 0.2 * np.linalg.norm(Bn[h, 0] - P[:, None, 0], axis=-1) + 0.5 * Cn[h, j]
            + 0.1 * np.abs(sj - S[n, q][:, None]))
    cost[(cos < COS) | (sj < np.maximum(0.02, 3 * gap))] = np.inf
    order = np.argsort(cost, 1)
    load, pick = np.zeros(len(Bn), int), np.full(N, -1)
    for r in range(k):                                    # rank by rank: each host takes at most CAP strands, best cost first
        todo = np.flatnonzero(pick < 0)
        c = order[todo, r]
        good = np.isfinite(cost[todo, c])
        todo, c = todo[good], c[good]
        if not len(todo):
            break
        for i in np.argsort(cost[todo, c]):
            hh = h[todo[i], c[i]]
            if load[hh] < CAP:
                load[hh] += 1
                pick[todo[i]] = c[i]
    ok = pick >= 0
    i = np.flatnonzero(ok)
    if not len(i):
        return out, ruv, ok
    hi, ji = h[i, pick[i]], j[i, pick[i]]
    # root: next to the host's (up to 1.5 texels, ~2 mm), outside the placed region
    u0 = uvB[near][hi].astype(np.float64)
    u1 = u0 + rng.uniform(-1.5, 1.5, u0.shape) / 256
    t = _texel(u1)
    bad = placed[t[:, 0], t[:, 1]] | ~M["valid"][t[:, 0], t[:, 1]]
    u1[bad] = u0[bad]
    shift = _scalp_at(u1) - _scalp_at(u0)
    parts = []
    for a, (s, hh, jj) in enumerate(zip(i, hi, ji)):
        X, sx = Bn[hh, :jj + 1], Sn[hh, :jj + 1]
        e = Q[s] - X[-1]
        Lb = min(max(5 * np.linalg.norm(e), 0.05), sx[-1])          # the last Lb of the way moves over
        w = np.clip(1 - sx / max(0.5 * sx[-1], 1e-9), 0, 1)[:, None]
        X = X + shift[a] * w * w * (3 - 2 * w)
        u = np.clip((sx - (sx[-1] - Lb)) / Lb, 0, 1)[:, None]
        m = Lb * (Tq[s] - _tangent(Bn[hh][None], np.array([jj]))[0])
        X = X + e * (3 * u ** 2 - 2 * u ** 3) + m * (u ** 3 - u ** 2)          # C1 at both ends
        parts.append(np.concatenate([X[:-1], P[s, q[s]:]]))
    out[i] = _resample(parts, K)
    ruv[i] = u1
    return out, ruv, ok


def _curve(P, S, q, uv, A, B, uvB, placed, rng):
    from scipy.spatial import cKDTree
    from strokeapp import fusion
    N, K = P.shape[:2]
    out, ruv, ok = np.array(P, np.float32), np.array(uv, np.float32), np.zeros(N, bool)
    M = fusion.scalp_maps()
    free = fusion.region_of(uvB) & M["valid"] & ~placed if len(B) else np.zeros_like(placed)
    if not free.any() or not N:
        return out, ruv, ok
    rc = np.argwhere(free)
    R, nrm = M["pos"][free], M["frame"][free][:, :, 2]
    n = np.arange(N)
    Q, Tq = P[n, q].astype(np.float64), _tangent(P.astype(np.float64), q)
    k = min(200, len(R))
    d, nn = cKDTree(R).query(Q, k=k)
    c = nn[n, rng.integers(0, k, N)]                                  # spread over the k nearest, not all on one
    r = R[c]
    g = nrm[c] + 0.5 * Tq
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    L = np.linalg.norm(Q - r, axis=1)[:, None]
    t = np.linspace(0, 1, 48)[None, :, None]
    X = ((2 * t ** 3 - 3 * t ** 2 + 1) * r[:, None] + (t ** 3 - 2 * t ** 2 + t) * (L * g)[:, None]
         + (-2 * t ** 3 + 3 * t ** 2) * Q[:, None] + (t ** 3 - t ** 2) * (L * Tq)[:, None])
    out = _resample([np.concatenate([X[i, :-1], P[i, q[i]:]]) for i in range(N)], K)
    return out, ((rc[c] + 0.5) / 256).astype(np.float32), np.ones(N, bool)


# ---------------------------------------------------------------- under A
_BODY = None


def _body():
    """closest point of the DiffLocks body on a grid around the head: (grid (nx, ny, nz, 4) = offset to it, signed
    distance), origin; cached in data/app/body_near.npz"""
    global _BODY
    if _BODY is None:
        import os
        from strokeapp import perm
        path = os.path.join(perm.DATA, "body_near.npz")
        if os.path.isfile(path):
            d = np.load(path)
            _BODY = d["grid"], d["origin"]
            return _BODY
        import igl
        from strokeapp import fusion, headfix
        V, F = headfix._heads()[0]
        M = fusion.scalp_maps()
        X = M["pos"][M["valid"]]
        lo, hi = X.min(0) - (0.12, 0.15, 0.12), X.max(0) + 0.12
        ax = [np.arange(a, b, GRID) for a, b in zip(lo, hi)]
        Q = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        d, _, C = igl.point_mesh_squared_distance(Q, V, F)
        sg = np.where(np.abs(igl.fast_winding_number_for_meshes(V, F, Q)) > 0.5, -1, 1)
        g = np.concatenate([C - Q, (sg * np.sqrt(d))[:, None]], 1).reshape([len(a) for a in ax] + [4]).astype(np.float32)
        np.savez_compressed(path, grid=g, origin=lo)
        _BODY = g, lo
    return _BODY


def _add_above(vol):
    """vol += the voxels whose shortest way to the head passes through it (heights up to ABOVE)"""
    from scipy.ndimage import map_coordinates
    G, lo = _body()
    I = np.stack(np.meshgrid(*[np.arange(n) for n in vol.n], indexing="ij"), -1).reshape(-1, 3)
    X = vol.lo + (I + 0.5) * vol.h
    c = (X - lo) / GRID
    ok = (c >= 0).all(1) & (c <= np.array(G.shape[:3]) - 1).all(1) & ~vol.occ.ravel()
    i = np.flatnonzero(ok)
    h = map_coordinates(G[..., 3], c[i].T, order=1)
    i, h = i[(h > 0) & (h < ABOVE)], h[(h > 0) & (h < ABOVE)]
    D = np.stack([map_coordinates(G[..., a], c[i].T, order=1) for a in range(3)], 1) / h[:, None]
    hit = np.zeros(len(i), bool)
    for d in np.arange(vol.h, ABOVE, vol.h * 0.8):
        m = np.flatnonzero(~hit & (d < h))
        hit[m] = vol.occ.ravel()[vol._flat(X[i[m]] + d * D[m])]
    vol.occ.ravel()[i[hit]] = True


def _tuck(P, S, q, rng, after=False):
    """the part before q pressed down to the head (height h -> about HUG at most, order kept) -> positions. It comes back to
    its own height over the last part before q (the free part stays as it is), or after: over the first part after q (at most
    half of the free part), so that it is still low where it leaves A"""
    from scipy.ndimage import gaussian_filter1d, map_coordinates
    G, lo = _body()
    out = np.array(P, np.float64)
    K = P.shape[1]
    top = HUG * rng.uniform(0.5, 1.5, len(P))
    for i in range(0, len(P), 10000):
        X, s, e = out[i:i + 10000], S[i:i + 10000], q[i:i + 10000]
        sq = s[np.arange(len(X)), e]
        on = (np.arange(K)[None] < e[:, None]) | after
        c = ((X - lo) / GRID)
        ins = on & (c >= 0).all(-1) & (c <= np.array(G.shape[:3]) - 1).all(-1)
        g = np.zeros(X.shape[:2] + (4,))
        for a in range(4):
            g[..., a][ins] = map_coordinates(G[..., a], c[ins].T, order=1)
        h = np.maximum(g[..., 3], 0)
        hq = h[np.arange(len(X)), np.maximum(e - 1, 0)]
        Lb = np.minimum(np.maximum(0.03, 4 * hq), sq)[:, None]                  # ease out over this length (slope ~ 1 / 4)
        s1 = sq[:, None]
        if after:
            Lb = np.minimum(np.maximum(0.02, 4 * hq), 0.5 * (s[:, -1] - sq))[:, None]
            s1 = s1 + Lb
        w = np.clip((s1 - s) / np.maximum(Lb, 1e-9), 0, 1)
        w = w * w * (3 - 2 * w) * ins
        t = top[i:i + 10000, None]
        down = (h - t * (1 - np.exp(-h / t))) * w
        D = g[..., :3] * (down / np.maximum(np.abs(g[..., 3]), 1e-6))[..., None]
        D = gaussian_filter1d(D, 3, axis=1)                                     # the closest point can jump between points
        r = np.clip(np.minimum(s / 0.005, (s1 - s) / 0.005), 0, 1)[..., None]       # root and q do not move
        out[i:i + 10000] = X + D * r
    return out


def rescue(P, uv, A, B, uvB, placed, mode="under", min_free=MIN_FREE, min_frac=MIN_FRAC, seed=0, log=print):
    """P (N, K, 3), uv (N, 2): the removed strands; A: the moved hair; B, uvB: B's kept strands; placed (256, 256) bool"""
    if mode not in MODES:
        raise ValueError(f"rescue: one of {MODES}")
    t0 = time.time()
    N, K = P.shape[:2]
    info = dict(mode=mode, n_removed=int(N), n_free=0, n=0, n_untouched=0, ms=0)
    empty = dict(positions=np.zeros((0, K, 3), np.float32), root_uv=np.zeros((0, 2), np.float32), index=np.zeros(0, int), info=info)
    if not N or not len(A):
        return empty
    vol = Volume(A, *bounds(A, P, B))
    if mode == "under":
        _add_above(vol)
    S = arc(P)
    q = free_from(P, S, vol)
    n = np.arange(N)
    L = S[:, -1]
    Lf = L - S[n, np.minimum(q, K - 1)]
    idx = np.flatnonzero((q < K - 1) & (Lf >= min_free) & (Lf >= min_frac * L))
    info["n_free"] = int(len(idx))
    if not len(idx):
        return empty
    P, S, q, uv = np.asarray(P[idx]), S[idx], q[idx], np.asarray(uv[idx], np.float32)
    rng = np.random.default_rng(seed)
    touch = q > 0                                  # q = 0: does not touch A anywhere, stays as it is
    X, ruv, ok = np.array(P, np.float32), uv.copy(), np.ones(len(P), bool)
    if mode == "trim":
        c = np.array([max(np.searchsorted(s, s[j] - TUCK), 0) for s, j in zip(S, q)])
        X[touch] = _resample([P[i, c[i]:] for i in np.flatnonzero(touch)], K)
    elif mode != "full" and touch.any():
        if mode in ("tuck", "under"):
            X[touch] = _tuck(P[touch], S[touch], q[touch], rng, after=mode == "under")
        else:
            f = _host if mode == "host" else _curve
            X[touch], ruv[touch], ok[touch] = f(P[touch], S[touch], q[touch], uv[touch], vol, np.asarray(B), np.asarray(uvB), placed, rng)
        from strokeapp import headfix
        m = np.flatnonzero(touch & ok)
        if len(m):
            X[m] = headfix.push_out(X[m])[0]
    info.update(n=int(ok.sum()), n_untouched=int((~touch).sum()), ms=round(1000 * (time.time() - t0)))
    log(f"rescue {mode}: {info['n']} of {N} removed strands kept ({info['n_free']} with a free part, {info['ms']} ms)")
    return dict(positions=X[ok], root_uv=ruv[ok], index=idx[ok], info=info)
