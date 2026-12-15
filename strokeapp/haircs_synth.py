"""HairCS (../HairCS.pdf) sec. 4.4 - 4.5, appendices A and B: guides -> wrappers -> dense strands, for strokeapp.haircs.

    r = synthesize(G, gid_normal..., roots, ...)       # see synthesize()

    4.4  every guide gets a tube (wrapper): its Voronoi cell on the scalp, carried along the guide by a rotation-minimizing
         frame = the target ring of every layer; started as a spindle (10 % of it) and expanded K_RELAX times by DR, each
         step clamped by continuous collision detection (edge - edge against the other wrappers, distance fields against
         the hair volume and the bust) and smoothed along the tube; the blocked part of the step pushes the guide, an
         elastic rod (XPBD)                                                                                      (Alg. 1)
    4.5  every root gets the strand at its (angle, normalized radius) in its wrapper (eq. 11 - 13), then all strands are
         relaxed together: segment rotations minimizing shape + density + wrapper + bust terms with Adam       (eq. 7 - 8)

Values are Table 3's. Its lengths are in "head units"; the scalp that ships with the dataset measures 0.077 square units
against 0.081 m2 here, so one unit is taken as one meter.

Where the paper leaves something open or needs its hair cards:
- The hair volume Omega is rasterized from the strands of the guides that are left, instead of the cards.
- Voronoi cells are polygons in the tangent plane of the guide's root (distances on the scalp are straight-line distances,
  the cells are ~1 cm). The parting curves are not fitted: a root goes to the nearest guide that does not run opposite to
  the root's own original strand (their threshold TAU_PART), which splits the cells at the parting too.
- The frame starts at the scalp normal (its root smoothing, eq. 6, makes guides leave the scalp along it).
- Collision tests (numba, not Warp): additive CCD on all edge pairs of different wrappers; the layer on the scalp is fixed
  and not tested (neighboring cells share their boundary there). After a guide moved, rings that got too close to another
  wrapper are shrunk instead of moved back.
- A ring vertex stopped by the LAMBDA_CAP limit is not "blocked": it does not push its guide.
- SEG = 64 samples per strand (the paper: 32 for plain hair, 64 for wavy / groomed): the input hairs are wavy.
- Density: the paper gives no unit; here the rms difference to the target at the start is 1, which keeps the wrapper and bust
  terms effective next to it. The target has the same total as the strands it starts from. Its gradient is taken at the strand points with the density grid of the current step held fixed.
- A segment's two angles turn that segment only (the rest of the strand moves along without turning); all joints are
  updated together, not swept root to tip. Stops at 10 % of the first loss or ITERS steps.
"""
from __future__ import annotations

import os
import threading

import numpy as np

SEG = 64                                    # samples per guide and strand
T = 16                                      # samples per ring
N_GRID = 128
K_RELAX, DR, LAMBDA_CAP, START = 30, 1e-3, 1.5, 0.1
XI = 3e-4                                   # ACCD margin
K_SMOOTH, ALPHA = 30, 0.5
W_MOM, W_LEN, W_ANG, SWEEPS = 1e3, 1e3, 1e2, 50
SIG_T, SIG_N = 2.0, 0.5                     # voxels
W_SHAPE, W_DEN, W_WRAP, W_BUST = 10.0, 1.0, 1e4, 1e4
EPS_WRAP, EPS_BUST = 2e-3, 0.0
LR, STOP, ITERS = 5e-3, 0.1, 40
RAMP = 4                                    # w_j: 0 -> 1 over the first joints
TAU_PART = float(np.cos(3 * np.pi / 4))
GAP_MAX = 0.06                              # m: how far outwards the hair over a gap voxel is looked for
_BUST = None
_LOCK = threading.Lock()
_NB = None


# ---------------------------------------------------------------- the bust's signed distance
def bust():
    """(grid float32 signed distance (m, < 0 inside), origin, step) of the DiffLocks body, head to shoulders; cached"""
    global _BUST
    with _LOCK:
        if _BUST is None:
            from strokeapp import headfix, perm
            path = os.path.join(perm.DATA, "bust_sdf.npz")
            if os.path.isfile(path):
                d = np.load(path)
                _BUST = d["grid"], d["origin"], float(d["step"])
                return _BUST
            import igl
            V, F = headfix._heads()[0]
            F = F[(np.abs(V[F]) < 3).all((1, 2))]           # (the scene also holds a far away, 100 x larger scalp mesh)
            h = 0.005
            ax = [np.arange(a, b, h) for a, b in ((-0.35, 0.35), (-0.25, 0.52), (-0.32, 0.32))]
            Q = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
            d = np.sqrt(igl.point_mesh_squared_distance(Q, V, F)[0])
            d = np.where(np.abs(igl.fast_winding_number_for_meshes(V, F, Q)) > 0.5, -d, d)
            _BUST = d.reshape([len(a) for a in ax]).astype(np.float32), np.array([a[0] for a in ax]), h
            np.savez_compressed(path, grid=_BUST[0], origin=_BUST[1], step=h)
        return _BUST


class Field:
    """a scalar (or C-channel) grid sampled trilinearly with torch; outside = the border's value"""
    def __init__(self, g, lo, h, dev):
        import torch
        g = torch.as_tensor(g, dtype=torch.float32, device=dev)
        self.g = g[None] if g.ndim == 3 else g                                       # (C, nx, ny, nz)
        self.lo, self.h = torch.as_tensor(np.asarray(lo, np.float32), device=dev), float(h)
        self.n = torch.tensor(self.g.shape[1:], device=dev, dtype=torch.float32)

    def __call__(self, X):
        """(..., 3) m -> (...) or (..., C)"""
        import torch
        u = ((X - self.lo) / self.h) / (self.n - 1) * 2 - 1
        v = torch.nn.functional.grid_sample(self.g[None], u.reshape(1, 1, 1, -1, 3).flip(-1), align_corners=True,
                                            padding_mode="border")[0, :, 0, 0]
        return v[0].reshape(X.shape[:-1]) if len(v) == 1 else v.T.reshape(*X.shape[:-1], len(v))


class Volume:
    """Omega on an N_GRID^3 grid: the voxels touched by the strands P, and the space between them and the bust"""
    def __init__(self, P, dev):
        import torch
        from scipy.ndimage import distance_transform_edt, gaussian_filter
        lo, hi = P.min((0, 1)), P.max((0, 1))
        self.h = h = float((hi - lo).max() / (N_GRID - 9))
        self.lo = (lo + hi) / 2 - h * (N_GRID - 1) / 2
        self.dev = dev
        bg, bo, bh = bust()
        self.bust = Field(gaussian_filter(bg, 0.5), bo, bh, dev)
        occ = torch.zeros(N_GRID ** 3, dtype=torch.bool, device=dev)
        for i in range(0, len(P), 20000):
            X = torch.as_tensor(P[i:i + 20000], device=dev)
            n = int(np.ceil(float((X[:, 1:] - X[:, :-1]).norm(dim=-1).max()) / (0.7 * h)))
            for t in np.arange(max(n, 1)) / max(n, 1):
                occ[self.flat(X[:, :-1] + (X[:, 1:] - X[:, :-1]) * float(t)).unique()] = True
        occ = occ.reshape(N_GRID, N_GRID, N_GRID)
        ax = [torch.arange(N_GRID, device=dev) * h + float(o) for o in self.lo]
        C = torch.stack(torch.meshgrid(*ax, indexing="ij"), -1)
        d = self.bust(C)
        # the gap: an empty voxel outside the bust from which the way straight out meets hair
        idx = torch.nonzero((~occ & (d > 0) & (d < GAP_MAX)).reshape(-1))[:, 0]
        x, hit = C.reshape(-1, 3)[idx].clone(), torch.zeros(len(idx), dtype=torch.bool, device=dev)
        e = h / 2
        for _ in range(int(GAP_MAX / (0.8 * h))):
            g = torch.stack([self.bust(x + dx) - self.bust(x - dx) for dx in torch.eye(3, device=dev) * e], -1)
            x = x + 0.8 * h * g / g.norm(dim=-1, keepdim=True).clamp(min=1e-9)
            hit |= occ.reshape(-1)[self.flat(x)]
        vol = occ.reshape(-1).clone()
        vol[idx[hit]] = True
        vol = vol.reshape(occ.shape)
        self.hair, self.vol = occ, vol
        v = vol.cpu().numpy()
        sd = np.where(v, 0.5 - distance_transform_edt(v), distance_transform_edt(~v) - 0.5) * h
        self.sdf = Field(gaussian_filter(sd, 0.7), self.lo, h, dev)                   # < 0 inside

    def flat(self, X):
        import torch
        c = torch.round((X - torch.as_tensor(self.lo, dtype=X.dtype, device=X.device)) / self.h).long().clamp(0, N_GRID - 1)
        return (c[..., 0] * N_GRID + c[..., 1]) * N_GRID + c[..., 2]

    def np(self, field, X):
        import torch
        return field(torch.as_tensor(np.asarray(X, np.float32), device=self.dev)).cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------- geometry
def resample(P, n=SEG, smooth=False):
    """(N, K, 3) -> (N, n, 3) float64, uniform in arc length; smooth: cubic through the points (P already uniform)"""
    P = np.asarray(P, np.float64)
    out = np.empty((len(P), n, 3))
    if smooth:
        from scipy.interpolate import CubicSpline
        t, u = np.linspace(0, 1, P.shape[1]), np.linspace(0, 1, n)
        for i in range(0, len(P), 20000):
            out[i:i + 20000] = CubicSpline(t, P[i:i + 20000], axis=1)(u)
        return out
    S = np.concatenate([np.zeros((len(P), 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), 1)], 1)
    for i, (s, p) in enumerate(zip(S, P)):
        u = np.linspace(0, s[-1], n)
        for a in range(3):
            out[i, :, a] = np.interp(u, s, p[:, a])
    return out


def _turn(a, b, *vs):
    """vectors vs (N, 3) turned by the smallest rotation unit a -> unit b"""
    w, c = np.cross(a, b), (a * b).sum(-1, keepdims=True)
    f = 1 / np.maximum(1 + c, 1e-3)
    return [v * c + np.cross(w, v) + w * (w * v).sum(-1, keepdims=True) * f for v in vs]


def frames(G, n0, e0):
    """rotation-minimizing (N, B) (W, K, 3) of every guide: at the root n0 (the scalp normal), e0 in the tangent plane"""
    K = G.shape[1]
    d = np.diff(G, axis=1)
    d /= np.linalg.norm(d, axis=2, keepdims=True) + 1e-12
    t = np.concatenate([d[:, :1], d[:, 1:] + d[:, :-1], d[:, -1:]], 1)
    t /= np.linalg.norm(t, axis=2, keepdims=True) + 1e-12
    N, B = np.empty_like(G), np.empty_like(G)
    N[:, 0], B[:, 0] = e0, np.cross(n0, e0)
    a, n, b = n0, N[:, 0], B[:, 0]
    for k in range(1, K):                                       # (layer 0 is the cell on the scalp itself)
        n, b = _turn(a, t[:, k], n, b)
        n = n - (n * t[:, k]).sum(1, keepdims=True) * t[:, k]
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        b = np.cross(t[:, k], n)
        N[:, k], B[:, k], a = n, b, t[:, k]
    return N, B


def _cs():
    th = 2 * np.pi * np.arange(T) / T
    return np.cos(th), np.sin(th)


def rings(G, R, NB):
    """(W, K, T, 3) ring vertices and their outward unit directions"""
    c, s = _cs()
    e = NB[0][:, :, None] * c[None, None, :, None] + NB[1][:, :, None] * s[None, None, :, None]
    return G[:, :, None] + R[..., None] * e, e


def cells(g0, n0, roots, own):
    """the Voronoi cells of the guides' roots g0 (W, 3) (normals n0) over the dense roots (N, 3); own (N, W') see assign
    -> (e0 (W, 3), R0 (W, T) cell radius by angle, theta (N,), dist (N,))"""
    from scipy.spatial import cKDTree
    ref = np.where(np.abs(n0[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 0, 1.0]])
    e0 = ref - (ref * n0).sum(1, keepdims=True) * n0
    e0 /= np.linalg.norm(e0, axis=1, keepdims=True)
    b0 = np.cross(n0, e0)

    def log(j, X):
        """X in the tangent plane of guide j: the in-plane direction, with the distance kept"""
        v = X - g0[j]
        x, y = (v * e0[j]).sum(-1), (v * b0[j]).sum(-1)
        return np.arctan2(y, x), np.linalg.norm(v, axis=-1)
    W = len(g0)
    k = min(25, W)
    nb = cKDTree(g0).query(g0, k=k)[1].reshape(W, k)[:, 1:]
    th = 2 * np.pi * np.arange(T) / T
    R = np.full((W, T), np.inf)
    for c in range(nb.shape[1]):
        a, d = log(np.arange(W), g0[nb[:, c]])
        cos = np.cos(th[None] - a[:, None])
        R = np.minimum(R, np.where(cos > 1e-3, d[:, None] / 2 / np.maximum(cos, 1e-3), np.inf))
    theta, dist = log(own, roots)
    # no farther than the cell's own roots in that direction (the hairline; a cell cut at the parting)
    far = np.zeros((W, T))
    for o in (-1, 0, 1):
        np.maximum.at(far, (own, (np.round(theta / (2 * np.pi / T)).astype(int) + o) % T), dist)
    R = np.maximum(np.minimum(R, np.maximum(1.05 * far, 1e-3)), 1e-3)
    return e0, R, theta % (2 * np.pi), dist


def assign(g0, gt, roots, rt, k=16):
    """(N,) the wrapper of every dense root: the nearest guide root g0 (tangent gt) that does not run opposite to the
    root's own strand (rt; 0 = unknown); all k opposite: the nearest"""
    from scipy.spatial import cKDTree
    k = min(k, len(g0))
    j = cKDTree(g0).query(roots, k=k)[1].reshape(len(roots), k)
    ok = (gt[j] * rt[:, None]).sum(-1) >= TAU_PART
    return j[np.arange(len(j)), np.where(ok.any(1), ok.argmax(1), 0)]


# ---------------------------------------------------------------- collisions and rods (numba)
def _nb():
    global _NB
    if _NB is not None:
        return _NB
    import numba
    nj = numba.njit(cache=True, nogil=True, fastmath=True)

    @nj
    def segdist(p1, q1, p2, q2):
        """distance of two segments (Ericson, Real-Time Collision Detection 5.1.9)"""
        a = e = f = c = b = 0.0
        for i in range(3):
            d1, d2, r = q1[i] - p1[i], q2[i] - p2[i], p1[i] - p2[i]
            a += d1 * d1
            e += d2 * d2
            f += d2 * r
            c += d1 * r
            b += d1 * d2
        a, e = max(a, 1e-16), max(e, 1e-16)
        den = a * e - b * b
        s = min(max((b * f - c * e) / den, 0.0), 1.0) if den > 1e-12 * a * e else 0.0
        t = (b * s + f) / e
        if t < 0:
            t, s = 0.0, min(max(-c / a, 0.0), 1.0)
        elif t > 1:
            t, s = 1.0, min(max((b - c) / a, 0.0), 1.0)
        o = 0.0
        for i in range(3):
            x = p1[i] + s * (q1[i] - p1[i]) - p2[i] - t * (q2[i] - p2[i])
            o += x * x
        return np.sqrt(o)

    @numba.njit(cache=True, nogil=True, parallel=True, fastmath=True)
    def accd(X, D, E, own, margin, cell):
        """(M,) the fraction of the displacements D that every edge E (M, 2) of the points X can take before it is closer than
        margin to an edge of another owner (additive CCD, conservative); 0 = it already is"""
        M = len(E)
        lo, hi = np.empty((M, 3)), np.empty((M, 3))
        reach = np.empty(M)
        for m in numba.prange(M):
            a, b = E[m, 0], E[m, 1]
            da = db = 0.0
            for i in range(3):
                lo[m, i] = min(X[a, i], X[b, i], X[a, i] + D[a, i], X[b, i] + D[b, i]) - margin / 2
                hi[m, i] = max(X[a, i], X[b, i], X[a, i] + D[a, i], X[b, i] + D[b, i]) + margin / 2
                da += D[a, i] ** 2
                db += D[b, i] ** 2
            reach[m] = np.sqrt(max(da, db))
        o = np.empty(3)
        n = np.empty(3, np.int64)
        for i in range(3):
            o[i] = lo[:, i].min()
            n[i] = int((hi[:, i].max() - o[i]) / cell) + 1
        L, H = np.empty((M, 3), np.int64), np.empty((M, 3), np.int64)
        cnt = np.zeros(n[0] * n[1] * n[2] + 1, np.int64)
        for m in range(M):
            for i in range(3):
                L[m, i], H[m, i] = int((lo[m, i] - o[i]) / cell), int((hi[m, i] - o[i]) / cell)
            for x in range(L[m, 0], H[m, 0] + 1):
                for y in range(L[m, 1], H[m, 1] + 1):
                    for z in range(L[m, 2], H[m, 2] + 1):
                        cnt[(x * n[1] + y) * n[2] + z + 1] += 1
        st = np.cumsum(cnt)
        pos = st.copy()
        it = np.empty(st[-1], np.int64)
        for m in range(M):
            for x in range(L[m, 0], H[m, 0] + 1):
                for y in range(L[m, 1], H[m, 1] + 1):
                    for z in range(L[m, 2], H[m, 2] + 1):
                        c = (x * n[1] + y) * n[2] + z
                        it[pos[c]] = m
                        pos[c] += 1
        toi = np.ones(M)
        for m in numba.prange(M):
            a, b = E[m, 0], E[m, 1]
            P = np.empty((4, 3))
            best = 1.0
            for x in range(L[m, 0], H[m, 0] + 1):
                for y in range(L[m, 1], H[m, 1] + 1):
                    for z in range(L[m, 2], H[m, 2] + 1):
                        c = (x * n[1] + y) * n[2] + z
                        for u in range(st[c], st[c + 1]):
                            w = it[u]
                            if own[w] == own[m]:
                                continue
                            hit = True
                            for i in range(3):
                                if lo[m, i] > hi[w, i] or lo[w, i] > hi[m, i]:
                                    hit = False
                                    break
                            # a pair sharing several cells: only in the first one
                            if not hit or max(L[m, 0], L[w, 0]) != x or max(L[m, 1], L[w, 1]) != y or max(L[m, 2], L[w, 2]) != z:
                                continue
                            e, f = E[w, 0], E[w, 1]
                            sp = reach[m] + reach[w]
                            t = 0.0
                            for r in range(12):
                                for i in range(3):
                                    P[0, i], P[1, i] = X[a, i] + t * D[a, i], X[b, i] + t * D[b, i]
                                    P[2, i], P[3, i] = X[e, i] + t * D[e, i], X[f, i] + t * D[f, i]
                                g = segdist(P[0], P[1], P[2], P[3]) - margin
                                if g <= 0.02 * margin:
                                    break
                                t += g / max(sp, 1e-12)
                                if t >= best:
                                    break
                            best = min(best, t)
                            if best <= 0:
                                break
            toi[m] = best
        return toi

    @numba.njit(cache=True, nogil=True, parallel=True)
    def rods(X, Y, rest_l, rest_a, sweeps, wm, wl, wa):
        """XPBD on every strand: predicted positions Y, segment lengths and angles of the rest shape; the root fixed -> in Y"""
        W, K = Y.shape[:2]
        for j in numba.prange(W):
            ll, la = np.zeros(K - 1), np.zeros(K - 1)
            im = np.full(K, 1.0 / wm)
            im[0] = 0.0
            u, v = np.empty(3), np.empty(3)
            ga, gc = np.empty(3), np.empty(3)
            for _ in range(sweeps):
                for k in range(K - 1):
                    for i in range(3):
                        u[i] = Y[j, k + 1, i] - Y[j, k, i]
                    L = np.sqrt((u * u).sum()) + 1e-12
                    dl = (-(L - rest_l[j, k]) - ll[k] / wl) / (im[k] + im[k + 1] + 1 / wl)
                    ll[k] += dl
                    for i in range(3):
                        Y[j, k + 1, i] += im[k + 1] * dl * u[i] / L
                        Y[j, k, i] -= im[k] * dl * u[i] / L
                    if k == 0:
                        continue
                    for i in range(3):                                   # the angle between segments k - 1 and k
                        u[i] = Y[j, k, i] - Y[j, k - 1, i]
                        v[i] = Y[j, k + 1, i] - Y[j, k, i]
                    lu, lv = np.sqrt((u * u).sum()) + 1e-12, np.sqrt((v * v).sum()) + 1e-12
                    c = min(max((u * v).sum() / (lu * lv), -1.0), 1.0)
                    s = np.sqrt(1 - c * c)
                    if s < 1e-4:
                        continue
                    g2 = 0.0
                    for i in range(3):                                   # d angle / d point k - 1 and k + 1
                        ga[i] = (v[i] / lv - c * u[i] / lu) / (s * lu)
                        gc[i] = -(u[i] / lu - c * v[i] / lv) / (s * lv)
                        g2 += im[k - 1] * ga[i] ** 2 + im[k + 1] * gc[i] ** 2 + im[k] * (ga[i] + gc[i]) ** 2
                    dl = (-(np.arccos(c) - rest_a[j, k]) - la[k] / wa) / (g2 + 1 / wa)
                    la[k] += dl
                    for i in range(3):
                        Y[j, k - 1, i] += im[k - 1] * dl * ga[i]
                        Y[j, k + 1, i] += im[k + 1] * dl * gc[i]
                        Y[j, k, i] -= im[k] * dl * (ga[i] + gc[i])
    _NB = accd, rods
    return _NB


def _angles(G):
    d = np.diff(G, axis=1)
    L = np.linalg.norm(d, axis=2)
    u = d / (L[..., None] + 1e-12)
    a = np.zeros(L.shape)
    a[:, 1:] = np.arccos(np.clip((u[:, 1:] * u[:, :-1]).sum(-1), -1, 1))
    return L, a


def _inside(vol, X, D):
    """(...) the fraction of the displacement D that keeps X in Omega and out of the bust: all of it when it ends inside
    (or no farther out than it starts), else up to the surface by the distance there"""
    step = np.linalg.norm(D, axis=-1) + 1e-15
    out = np.ones(step.shape)
    for f, sg in ((vol.sdf, 1.0), (vol.bust, -1.0)):
        a, b = sg * vol.np(f, X), sg * vol.np(f, X + D)
        out = np.minimum(out, np.where(b <= np.maximum(a, -XI), 1.0, np.clip((-a - XI) / step, 0, 1)))
    return out


# ---------------------------------------------------------------- 4.4 wrapper relaxation
def relax_wrappers(G, n0, e0, R0, vol, say=None):
    """G (W, SEG, 3), the cells (cells()) -> relaxed G, ring radii (W, SEG, T), (N, B) frames, info"""
    accd, rods = _nb()
    W, K = G.shape[:2]
    G = G.copy()
    target = np.repeat(R0[:, None], K, 1)
    R = START * target
    R[:, 0] = R0
    rest_l, rest_a = _angles(G)
    idx = np.arange(W * K * T).reshape(W, K, T)
    Er = np.stack([idx[:, 1:], np.roll(idx, -1, 2)[:, 1:]], -1).reshape(-1, 2)           # ring edges, without layer 0
    El = np.stack([idx[:, 1:-1], idx[:, 2:]], -1).reshape(-1, 2)                         # along the tube
    E = np.concatenate([Er, El])
    own = E[:, 0] // (K * T)
    gi = np.arange(W * K).reshape(W, K)
    Eg = np.stack([gi[:, 1:-1], gi[:, 2:]], -1).reshape(-1, 2)
    cell = 0.006
    G_in, moved, grow = G.copy(), 0.0, []
    for it in range(K_RELAX):
        NB = frames(G, n0, e0)
        X, e = rings(G, R, NB)
        cap = np.clip(LAMBDA_CAP * target - R, 0, DR)
        s = np.full(R.shape, DR)
        s[:, 0] = 0
        D = cap[..., None] * e                                                           # what it may do without collisions
        D[:, 0] = 0
        t = np.ones(W * K * T)
        te = accd(X.reshape(-1, 3), D.reshape(-1, 3), E, own, XI, cell)
        np.minimum.at(t, E[:, 0], te)
        np.minimum.at(t, E[:, 1], te)
        free = np.minimum(t.reshape(R.shape), _inside(vol, X, D))
        ceil = free * cap
        s = ceil.copy()
        for _ in range(K_SMOOTH):
            m = s.copy()
            m[:, 2:-1] = (s[:, 1:-2] + s[:, 3:]) / 2
            m[:, 1], m[:, -1] = s[:, 2], s[:, -2]
            s = np.minimum((1 - ALPHA) * s + ALPHA * m, ceil)
        s[:, 0] = 0
        R = R + s
        grow.append(float(s[:, 1:].mean()))
        # the guides: pushed by the blocked part of the step
        block = np.where(cap > 0, (1 - free) * DR, 0.0)
        block[:, 0] = 0
        d = -(block[..., None] * e).mean(2)
        Y = G + d
        rods(G, Y, rest_l, rest_a, SWEEPS, W_MOM, W_LEN, W_ANG)
        dG = Y - G
        t = np.ones(W * K)
        te = accd(G.reshape(-1, 3), dG.reshape(-1, 3), Eg, Eg[:, 0] // K, XI, cell)
        np.minimum.at(t, Eg[:, 0], te)
        np.minimum.at(t, Eg[:, 1], te)
        t = np.minimum(t.reshape(W, K), _inside(vol, G, dG))
        G = G + t[..., None] * dG
        moved = max(moved, float(np.linalg.norm(G - G_in, axis=2).max()))
        # the rings follow their guide; what came too close is shrunk
        X, e = rings(G, R, frames(G, n0, e0))
        bad = np.zeros(W * K * T, bool)
        te = accd(X.reshape(-1, 3), np.zeros((W * K * T, 3)), E, own, XI, cell)
        bad[E[te <= 0].ravel()] = True
        bad = bad.reshape(R.shape) & (R > START * target)
        bad |= (vol.np(vol.bust, X) < 0) & (R > START * target)
        bad[:, 0] = False
        R = np.where(bad, np.maximum(R - DR / 2, START * target), R)
        if say:
            say((it + 1) / K_RELAX)
        if grow[-1] < 1e-3 * DR:
            break
    info = dict(wrapper_iters=len(grow), ring_fill=float(np.median(R[:, 1:] / target[:, 1:])),
                guide_moved_mm=float(1000 * np.linalg.norm(G - G_in, axis=2).mean()))
    return G, R, frames(G, n0, e0), info


# ---------------------------------------------------------------- 4.5 full hair synthesis
def strands_in(G, R, NB, own, theta, eta, roots):
    """eq. 13: (N, SEG, 3) float32, each strand at its angle and normalized radius in its wrapper"""
    u = theta / (2 * np.pi / T)
    a = np.floor(u).astype(int)
    f = (u - a)[:, None]
    a %= T
    r = R[own, :, a] * (1 - f) + R[own, :, (a + 1) % T] * f
    e = NB[0][own] * np.cos(theta)[:, None, None] + NB[1][own] * np.sin(theta)[:, None, None]
    S = G[own] + (eta[:, None] * r)[..., None] * e
    S[:, 0] = roots
    return S.astype(np.float32)


def _splat(vol, X, L, val=None):
    """length L (N, K-1) of every segment of X (N, K, 3) into the grid trilinearly (two points per segment), weighted by
    val (N, K-1, 3) -> (n^3,) or (n^3, 3). Summed as integers (2^-40 m): float sums on the GPU depend on the thread order"""
    import torch
    lo = torch.as_tensor(vol.lo, dtype=torch.float32, device=X.device)
    out = torch.zeros((N_GRID ** 3,) if val is None else (N_GRID ** 3, 3), device=X.device, dtype=torch.long)
    fix = lambda x: (x.double() * 2 ** 40).round().long()                             # noqa: E731
    for q in (0.25, 0.75):
        u = ((X[:, :-1] * (1 - q) + X[:, 1:] * q) - lo) / vol.h
        i = torch.floor(u).long().clamp(0, N_GRID - 2)
        f = (u - i).clamp(0, 1)
        for c in range(8):
            o = torch.tensor([c >> 2 & 1, c >> 1 & 1, c & 1], device=X.device)
            w = torch.where(o == 1, f, 1 - f).prod(-1) * L / 2
            j = i + o
            j = ((j[..., 0] * N_GRID + j[..., 1]) * N_GRID + j[..., 2]).reshape(-1)
            if val is None:
                out.index_add_(0, j, fix(w.reshape(-1)))
            else:
                out.index_add_(0, j, fix((w[..., None] * val).reshape(-1, 3)))
    return (out.double() / 2 ** 40).float()


def target_density(vol, X, L, steps=300):
    """(n, n, n) the root density diffused through Omega along the strands' orientation field (rho*_O), scaled to the strands'
    total length"""
    import torch
    dev, n = X.device, N_GRID
    t = X[:, 1:] - X[:, :-1]
    t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    O = _splat(vol, X, L, t).T.reshape(1, 3, n, n, n)
    g = torch.exp(-torch.arange(-4, 5, device=dev) ** 2 / (2 * SIG_T ** 2))
    g = g / g.sum()
    for a in range(3):                                          # (fills voxels of Omega that no strand passes)
        sh = [1, 1, 1]
        sh[a] = 9
        pad = [0, 0, 0]
        pad[a] = 4
        O = torch.nn.functional.conv3d(O, g.reshape(1, 1, *sh).expand(3, 1, *sh), padding=pad, groups=3)
    O = O[0].reshape(3, -1).T
    O = O / O.norm(dim=1, keepdim=True).clamp(min=1e-12)
    inside = vol.vol.reshape(-1)
    at = torch.nonzero(inside)[:, 0]
    C = torch.stack([at // (n * n), at // n % n, at % n], -1).float()
    # source: the voxels of the first segments; the other voxels take the values along +- the orientation
    src = torch.zeros(n ** 3, device=dev)
    src.index_add_(0, vol.flat(X[:, 0]), torch.ones(len(X), device=dev))
    src = torch.nn.functional.avg_pool3d(src.reshape(1, 1, n, n, n), 3, 1, 1).reshape(-1)
    has = torch.zeros(n ** 3, dtype=torch.bool, device=dev)
    has[vol.flat(X[:, 0])] = True
    fix = (has & inside)[at]
    rho = torch.zeros(n ** 3, device=dev)
    mean = src[has].mean()
    rho[inside] = mean
    rho[has & inside] = src[has & inside]
    offs = [(k * O[at], float(np.exp(-k * k / (2 * SIG_T ** 2)))) for k in range(-4, 5)]
    cross = float(np.exp(-1 / (2 * SIG_N ** 2)))
    offs += [(torch.tensor(v, device=dev, dtype=torch.float32), cross) for v in np.concatenate([np.eye(3), -np.eye(3)]).tolist()]
    js = []
    for o, w in offs:
        j = torch.round(C + o).long().clamp(0, n - 1)
        j = (j[:, 0] * n + j[:, 1]) * n + j[:, 2]
        js.append((j, w * inside[j]))
    den = sum(w for _, w in js)
    keep = rho[at][fix]
    for _ in range(steps):
        v = sum(rho[j] * w for j, w in js) / den
        v[fix] = keep
        rho[at] = v
    return (rho * (L.sum() / rho.sum())).reshape(n, n, n)


def relax_strands(S, guide_t, vol, say=None):
    """S (N, SEG, 3) float32 strands, guide_t (N, SEG - 1, 3) their guides' segment directions -> relaxed S, info"""
    import torch
    dev = vol.dev
    X0 = torch.as_tensor(S, device=dev)
    d = X0[:, 1:] - X0[:, :-1]
    L = d.norm(dim=-1)
    t0 = d / L[..., None].clamp(min=1e-9)
    gt = torch.as_tensor(guide_t, dtype=torch.float32, device=dev)
    ref = torch.where(t0[..., :1].abs() < 0.9, torch.tensor([1.0, 0, 0], device=dev), torch.tensor([0, 1.0, 0], device=dev))
    u = torch.cross(t0, ref, dim=-1)
    u = u / u.norm(dim=-1, keepdim=True)
    v = torch.cross(t0, u, dim=-1)
    q = torch.zeros(*L.shape, 2, device=dev)
    ramp = (torch.arange(SEG - 1, device=dev) / RAMP).clamp(max=1)
    star = target_density(vol, X0, L)
    with torch.no_grad():                           # the density unit: the rms excess at the points of the strands it starts from
        e0 = Field(_splat(vol, X0, L).reshape(star.shape) - star, vol.lo, vol.h, dev)
        unit = torch.cat([e0(X0[i:i + 50000]) for i in range(0, len(X0), 50000)]).square().mean().sqrt().clamp(min=1e-12)

    def build(q):
        a = q.norm(dim=-1, keepdim=True)
        ax = q[..., :1] * u + q[..., 1:] * v                                      # (turns t0 towards u / v by |q|)
        t = t0 * torch.cos(a) + ax * torch.sinc(a / np.pi)
        return torch.cat([X0[:, :1], X0[:, :1] + torch.cumsum(t * L[..., None], 1)], 1), t
    m1, m2 = torch.zeros_like(q), torch.zeros_like(q)
    hist, parts = [], []
    batch = 50000
    best = None
    for it in range(ITERS + 1):
        with torch.no_grad():
            X, _ = build(q)
            ex = Field(((_splat(vol, X, L).reshape(star.shape) - star) / unit), vol.lo, vol.h, dev)
            del X
        tot = np.zeros(4)
        grad = torch.empty_like(q)
        for i in range(0, len(q), batch):
            s = slice(i, i + batch)
            with torch.enable_grad():
                z = q[s].clone().requires_grad_(True)
                a = (z ** 2).sum(-1, keepdim=True).add(1e-20).sqrt()
                t = t0[s] * torch.cos(a) + (z[..., :1] * u[s] + z[..., 1:] * v[s]) * torch.sinc(a / np.pi)
                X = X0[s][:, :1] + torch.cumsum(t * L[s][..., None], 1)
                ls = (W_SHAPE * (ramp * (1 - (t * gt[s]).sum(-1)) ** 2).sum(), W_DEN * (ex(X) ** 2).sum(),
                      W_WRAP * ((vol.sdf(X) + EPS_WRAP).clamp(min=0) ** 2).sum(), W_BUST * ((EPS_BUST - vol.bust(X)).clamp(min=0) ** 2).sum())
                grad[s] = torch.autograd.grad(sum(ls), z)[0]
            tot += [float(x) for x in ls]
        hist.append(float(tot.sum()) / len(q))
        parts.append((tot / len(q)).tolist())
        if best is None or hist[-1] < best[0]:
            best = hist[-1], q.clone(), it
        if hist[-1] <= STOP * hist[0] or it == ITERS:
            break
        m1 = 0.9 * m1 + 0.1 * grad
        m2 = 0.999 * m2 + 0.001 * grad ** 2
        q = q - LR * (m1 / (1 - 0.9 ** (it + 1))) / ((m2 / (1 - 0.999 ** (it + 1))).sqrt() + 1e-8)
        if say:
            say((it + 1) / ITERS)
    with torch.no_grad():
        X, _ = build(best[1])
    k = best[2]
    return X.cpu().numpy(), dict(relax_iters=k, loss=[round(hist[0], 4), round(hist[k], 4)],
                                 loss_parts=[[round(x, 4) for x in parts[0]], [round(x, 4) for x in parts[k]]])


def synthesize(guides, normals, hair, roots, root_t, n_out, say=None):
    """guides (W, P, 3) the guides that are left, normals (W, 3) the scalp normal at their roots; hair (S, P, 3) the strands
    of those guides (for Omega); roots (N, 3) the dense roots, root_t (N, 3) their original strands' root tangents (0 =
    unknown); n_out points per strand; say(stage "wrap" / "synth", fraction done)
    -> strands (N, n_out, 3) float32, own (N,) the guide of each, info, debug dict"""
    import time
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    say = say or (lambda *_: None)
    t0 = time.time()
    say("wrap", 0)
    vol = Volume(np.asarray(hair, np.float32), dev)
    G = resample(guides)
    gt = G[:, 2] - G[:, 0]
    gt /= np.linalg.norm(gt, axis=1, keepdims=True) + 1e-12
    roots = np.asarray(roots, np.float64)
    own = assign(G[:, 0], gt, roots, root_t)
    e0, R0, theta, dist = cells(G[:, 0], normals, roots, own)
    G1, R, NB, info = relax_wrappers(G, normals, e0, R0, vol, lambda f: say("wrap", f))
    t1 = time.time()
    say("synth", 0)
    u = theta / (2 * np.pi / T)
    a = np.floor(u).astype(int)
    edge = R0[own, a % T] * (1 - (u - a)) + R0[own, (a + 1) % T] * (u - a)
    S0 = strands_in(G1, R, NB, own, theta, np.minimum(dist / edge, 1), roots)
    gd = np.diff(G1, axis=1)
    gd /= np.linalg.norm(gd, axis=2, keepdims=True) + 1e-12
    with torch.no_grad():
        S, i2 = relax_strands(S0, gd[own], vol, lambda f: say("synth", f))
    if dev == "cuda":
        torch.cuda.empty_cache()
    out = resample(S, n_out, smooth=True).astype(np.float32) if n_out != SEG else S
    info.update(i2, voxel_mm=round(1000 * vol.h, 2), ms_wrap=round(1000 * (t1 - t0)), ms_synth=round(1000 * (time.time() - t1)))
    return out, own, info, dict(G0=G, G=G1, R=R, R0=R0, NB=NB, S0=S0, S=S, vol=vol)
