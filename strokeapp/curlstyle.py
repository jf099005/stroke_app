"""Strand style (curl radius, curl wavelength) across the A / B seam, as a post-step of a fusion: the haircut (every strand's
centerline, root, length) stays, only what the strand does around its centerline changes.

    P2, info = apply(P, side, root_uv, heads, mask, region, mode="smooth")

mode     smooth  the style parameters go over continuously from one hair to the other in a band around the seam
         a / b   the whole fused hair gets hair 0's / hair 1's style (that hair's own strands are not touched)
         ("none" = the step is not run, the caller's None)

Why not average latents: two curls of different phase average to a straight strand (GroomGen, Zhou et al. 2023, sec. 3;
LOG [12], [21] measured it for the DiffLocks VAE, Perm's PCA and 3D points). So the parameters are averaged, never the shapes:

1. split     strand = centerline c + residual r in c's parallel-transport frame (HairGPT, Luo et al. 2026; the canonical space of
             Detangled, Jobalia et al. 2026). c = the segment vectors' DCT below the wavelength CUT (in m, so strands of
             different length are split alike; HairGPT keeps 4 coefficients whatever the length)
2. measure   per strand R = rms distance to the centerline, lam = wavelength at the residual's spectral centroid (Detangled's curl
             radius / wavelength); the phase is not a parameter: it stays the strand's own
3. field     (log R, log lam) per cell of the scalp texture (seamflow's cells) and hair, before the cut
             smooth: the composed field solved in the band as seamflow's Poisson problem (Perez et al. 2003): the correction is a
             membrane that is half the jump on both sides of the seam and 0 at the band's edge, each hair's variation stays
             a / b:  that hair's field, harmonically extended over the scalp
4. resynth   r'(s) = g r(s / q), g = R ratio, q = wavelength ratio of the target to the strand's own cell: own phase and shape.
             A strand too straight to be amplified (g > GMAX) gets the rest from a donor strand of the other hair (detail transfer,
             Wang et al. 2009): the one with the nearest root, or, farther than NEAR, coherent patches of the donor hair
             (neighbors keep neighboring donors, so curls stay in locks)
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

MODES = ("smooth", "a", "b")
CUT = 0.12                       # m: longer waves belong to the centerline (12 cm: best agreement with the DiffLocks generator's metadata, LOG [23])
ITERS = 4                        # fixed-point rounds of the centerline's length
KMIN = 3                         # DCT coefficients the centerline always keeps (short strands: their bend is no curl)
R0 = 1e-4                        # m: added to R (log of a straight strand)
R_CURL = 5e-4                    # m: cells with a smaller R have no wavelength
BAND = 6                         # cells of 4 texels on both sides of the seam
DEEP_FREE = 0.35                 # share of a small region's depth that keeps its own style
GMAX = 1.5                       # own residual amplified at most this much (a straight strand has bends, not curls, to amplify)
QMAX = 2.5                       # wavelength changed at most by this factor
NEAR = 0.01                      # m
PATCH = 10                       # texels: size of the donor patches
TOL = 0.02                       # |log g|, |log q| below it: strand left as it is
CELL, RES = 4, 256
CHUNK = 4000
SAMPLE = 30000                   # strands per hair the fields are measured on
_NB = None


def opts(o):
    """mode string, or dict(mode, band) -> dict, checked; None / "none" -> None"""
    o = dict(mode=o) if isinstance(o, str) else dict(o or {})
    m = o.get("mode") or "none"
    if m == "none":
        return None
    if m not in MODES:
        raise ValueError(f"style: none or one of {MODES}")
    b = int(o.get("band") or BAND)
    if not 1 <= b <= 32:
        raise ValueError("style: band 1..32 cells")
    return dict(mode=m, band=b)


# ---------------------------------------------------------------- 1. centerline + residual
def _numba():
    import numba

    @numba.njit(cache=True, nogil=True)
    def frames(c, n0, F):
        """parallel-transport frames (tangent, normal, binormal in the last axis' columns) of the polylines c (S, N, 3)"""
        S, N, _ = c.shape
        t, u, a = np.zeros(3), np.zeros(3), np.zeros(3)
        for s in range(S):
            t[:] = n0[s]
            u[:] = 0
            for j in range(N):
                m = 0.0
                if j < N - 1:
                    for k in range(3):
                        a[k] = c[s, j + 1, k] - c[s, j, k]
                    m = np.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)
                if m > 1e-9:
                    a /= m
                else:
                    a[:] = t
                if j == 0:
                    u[:] = n0[s]
                    if abs(u[0] * a[0] + u[1] * a[1] + u[2] * a[2]) > 0.999:
                        u[:] = 0
                        u[np.argmin(np.abs(a))] = 1
                else:                                                # double reflection-free transport: rotate t -> a
                    x0, x1, x2 = t[1] * a[2] - t[2] * a[1], t[2] * a[0] - t[0] * a[2], t[0] * a[1] - t[1] * a[0]
                    co = t[0] * a[0] + t[1] * a[1] + t[2] * a[2]
                    if co > -0.999:
                        h = (x0 * u[0] + x1 * u[1] + x2 * u[2]) / (1 + co)
                        y0, y1, y2 = x1 * u[2] - x2 * u[1], x2 * u[0] - x0 * u[2], x0 * u[1] - x1 * u[0]
                        u[0], u[1], u[2] = co * u[0] + y0 + h * x0, co * u[1] + y1 + h * x1, co * u[2] + y2 + h * x2
                d = u[0] * a[0] + u[1] * a[1] + u[2] * a[2]
                u -= d * a
                u /= np.sqrt(u[0] ** 2 + u[1] ** 2 + u[2] ** 2) + 1e-12
                t[:] = a
                for k in range(3):
                    F[s, j, k, 0], F[s, j, k, 1] = t[k], u[k]
                F[s, j, 0, 2], F[s, j, 1, 2], F[s, j, 2, 2] = t[1] * u[2] - t[2] * u[1], t[2] * u[0] - t[0] * u[2], t[0] * u[1] - t[1] * u[0]
    return frames


def split(P, n0, cut=CUT):
    """P (S, N, 3) uniform in arc length, n0 (S, 3) scalp normals -> centerline (S, N, 3), frames (S, N, 3, 3), residual (S, N, 3)
    in m, centerline length (S,); P = c + F r exactly"""
    global _NB
    from scipy.fft import dct, idct
    if _NB is None:
        _NB = _numba()
    P = np.asarray(P, np.float64)
    V = np.diff(P, axis=1)
    L = np.linalg.norm(V, axis=-1).sum(1)
    C = dct(V, axis=1, norm="ortho")
    k = np.arange(V.shape[1])[None]
    for _ in range(ITERS):                                           # the length that counts is the centerline's: it does not
        kc = np.maximum(2 * L / cut, KMIN - 0.5)[:, None]            # change with the curl (coefficient k = wavelength 2 L / k)
        v = idct(C * (1 / (1 + (k / kc) ** 8))[..., None], axis=1, norm="ortho")       # soft edge: no ringing
        L = np.linalg.norm(v, axis=-1).sum(1)
    c = np.concatenate([P[:, :1], P[:, :1] + np.cumsum(v, 1)], 1)
    F = np.empty(c.shape + (3,))
    _NB(c, np.ascontiguousarray(n0, np.float64), F)
    r = np.einsum("snji,snj->sni", F, P - c)
    return c, F, r, np.linalg.norm(np.diff(c, axis=1), axis=-1).sum(1)


def params(r, Lc):
    """R (S,) m, lam (S,) m"""
    from scipy.fft import dct
    E = (dct(r[..., 1:], axis=1, norm="ortho") ** 2).sum(-1)
    k = np.arange(r.shape[1])
    cen = (E[:, 1:] * k[1:]).sum(1) / np.maximum(E[:, 1:].sum(1), 1e-20)
    return np.sqrt((r[..., 1:] ** 2).sum(-1).mean(1)), 2 * Lc / np.maximum(cen, 1.0)


def _normals(root_uv):
    from strokeapp import fusion
    t = _texel(root_uv)
    return fusion.scalp_maps(RES)["frame"][t[:, 0], t[:, 1], :, 2]


def _texel(uv):
    return np.clip(np.floor(np.asarray(uv) * RES).astype(np.int64), 0, RES - 1)


def _map(f, n):
    """f(slice) over chunks of n strands in threads (numpy / scipy.fft / numba release the GIL)"""
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as ex:
        return list(ex.map(f, [slice(i, min(i + CHUNK, n)) for i in range(0, n, CHUNK)]))


def _points(P):
    from strokeapp import perm
    return perm._resample_fast(P, max(P.shape[1], 128))


def analyze(P, root_uv):
    """-> R (N,), lam (N,) of every strand"""
    if not len(P):
        return np.zeros(0), np.zeros(0)
    P, nv = np.asarray(P), _normals(root_uv)

    def f(s):
        _, _, r, Lc = split(_points(P[s]), nv[s])
        return params(r, Lc)
    R, lam = zip(*_map(f, len(P)))
    return np.concatenate(R), np.concatenate(lam)


# ---------------------------------------------------------------- 3. fields
def field(R, lam, root_uv):
    """per cell (G, G, 2) mean log R, R^2-weighted mean log lam (both smoothed over the hair's own neighboring cells) and
    (G, G, 2) bool: has a value"""
    from scipy.ndimage import gaussian_filter
    G = RES // CELL
    t = _texel(root_uv) // CELL
    c = t[:, 0] * G + t[:, 1]
    out, has = np.zeros((G, G, 2)), np.zeros((G, G, 2), bool)
    for i, (x, w) in enumerate(((np.log(R + R0), np.ones(len(R))), (np.log(np.maximum(lam, 1e-3)), R ** 2))):
        n = np.bincount(c, minlength=G * G).reshape(G, G) > 0
        a, b = (np.bincount(c, v, minlength=G * G).reshape(G, G) for v in (w * x, w))
        a, b = gaussian_filter(a, 1.0), gaussian_filter(b, 1.0)
        out[..., i] = a / np.maximum(b, 1e-30)
        has[..., i] = n & (b > 1e-30)
    has[..., 1] &= out[..., 0] > np.log(R_CURL)
    return out, has


def _solve(F0, side, has, unknown, guide):
    """seamflow.smooth of one scalar field; cells no fixed cell reaches get the mean"""
    from strokeapp import seamflow
    if not has.any():
        return np.zeros(F0.shape)
    m = F0[has].mean()
    X = np.where(has, F0 - m, 0.0)
    return seamflow.smooth(np.stack([X, X], -1), side, has, unknown, guide, lam=0.0)[..., 0] + m


def _band(side, band):
    """seamflow.band_cells, narrower in a hair whose region is not deep: its inner DEEP_FREE stays fixed (a region with no fixed
    cell would drift to the other hair's style as a whole)"""
    from scipy.ndimage import distance_transform_cdt
    from strokeapp import seamflow
    out = np.zeros(side.shape, bool)
    for h in (0, 1):
        d = distance_transform_cdt(np.pad(side != 1 - h, 1, constant_values=True), "chessboard")[1:-1, 1:-1]   # to the other hair
        own = side == h
        if own.any() and (side == 1 - h).any():
            out |= own & (d <= min(band, max(int(d[own].max() * (1 - DEEP_FREE)), 1)))
    return out


# ---------------------------------------------------------------- 4. resynthesis
def _warp(r, x):
    """r (S, N, 3) read at the (fractional) indices x (S, N); past the tip it goes on, reflected within the outer half"""
    N = r.shape[1]
    a, b = (N - 1) / 2, float(N - 1)
    y = np.mod(x - a, 2 * (b - a))
    x = np.where(x > b, a + np.where(y > b - a, 2 * (b - a) - y, y), x)
    i = np.clip(np.floor(x).astype(np.int64), 0, N - 2)
    f = (x - i)[..., None]
    s = np.arange(len(r))[:, None]
    return r[s, i] * (1 - f) + r[s, i + 1] * f


def donors(root, uv, root_d, uv_d, seed=0):
    """(S,) index of a donor strand for each strand: the nearest root, farther than NEAR: patches (PATCH texels) of the donor hair
    laid over the scalp at random, so neighboring strands get neighboring donors"""
    from scipy.spatial import cKDTree
    d, j = cKDTree(root_d).query(root)
    far = np.flatnonzero(d > NEAR)
    if len(far):
        rng = np.random.default_rng(seed)
        u, ud = np.asarray(uv)[far] * RES, np.asarray(uv_d) * RES
        g = np.stack(np.meshgrid(*[np.arange(0, RES, PATCH)] * 2, indexing="ij"), -1).reshape(-1, 2) + rng.uniform(0, PATCH, ((-(-RES // PATCH)) ** 2, 2))
        p = cKDTree(g).query(u)[1]
        o = ud[rng.integers(len(ud), size=len(g))]                    # where each patch is taken from
        j[far] = cKDTree(ud).query(o[p] + u - g[p])[1]
    return j


def apply(P, side, root_uv, heads, mask, region, mode="smooth", band=BAND, log=print):
    """P (N, K, 3) fused strands, side (N,) bool: True = from heads[1]; heads [(positions, root_uv)] of both hairs before the cut;
    mask (256, 256) bool: 1 = heads[1]; region: the scalp with hair. mode a / b = heads[0] / heads[1]
    -> (positions, info)"""
    from strokeapp import headfix, seamflow
    t0 = time.time()
    o = opts(dict(mode=mode, band=band))
    P, side = np.asarray(P, np.float32), np.asarray(side, bool)
    info = dict(o, n=len(P), n_changed=0, n_donor=0, ms=0)
    if not len(P) or any(not len(h[0]) for h in heads):
        log("style: only one hair -> unchanged")
        return P, info
    par, fh = [], []
    for Ph, uvh in heads:                                            # (a sample is enough for the cells' means)
        i = np.arange(len(Ph)) if len(Ph) <= SAMPLE else np.sort(np.random.default_rng(0).choice(len(Ph), SAMPLE, replace=False))
        par.append(analyze(np.asarray(Ph)[i], np.asarray(uvh)[i]))
        fh.append(field(*par[-1], np.asarray(uvh)[i]))
    G = RES // CELL
    dom = seamflow._cells(region, CELL, "max") > 0
    t = _texel(root_uv) // CELL
    dom[t[:, 0], t[:, 1]] = True                                     # (a strand's cell is always solved for)
    cs = np.where(dom, (seamflow._cells(mask, CELL) >= 0.5).astype(np.int8), -1).astype(np.int8)
    none = np.zeros((G, G), bool)
    full = [np.stack([_solve(F[..., i], np.where(dom, 0, -1), h[..., i] & dom, none, "laplace") for i in (0, 1)], -1) for F, h in fh]
    own = np.where(side[:, None], full[1][t[:, 0], t[:, 1]], full[0][t[:, 0], t[:, 1]])
    if mode == "smooth":
        bc = _band(cs, band)
        T = np.empty((G, G, 2))
        one = [h[..., 1] & dom for _, h in fh]                      # one hair straight everywhere: the other's wavelength
        for i in (0, 1):
            X = [full[0][..., i], full[1][..., i]]
            if i and one[0].any() != one[1].any():
                X[int(not one[1].any())] = X[int(one[1].any())]
            T[..., i] = _solve(np.where(cs == 1, X[1], X[0]), cs, dom, bc, "poisson")
        go = bc[t[:, 0], t[:, 1]]
    else:
        k = MODES.index(mode) - 1
        T = full[k]
        go = side != bool(k)
    tg = T[t[:, 0], t[:, 1]]
    lg = np.log(np.maximum(np.exp(tg[:, 0]) - R0, 1e-6) / np.maximum(np.exp(own[:, 0]) - R0, 1e-6))
    curly = np.exp(own[:, 0]) - R0 > R_CURL                            # own wavelength is meaningful
    lq = np.where(curly, np.clip(tg[:, 1] - own[:, 1], -np.log(QMAX), np.log(QMAX)), 0.0)
    idx = np.flatnonzero(go & ((np.abs(lg) > TOL) | (np.abs(lq) > TOL)))
    if not len(idx):
        log("style: nothing to change")
        return P, info
    g = np.exp(lg[idx])
    gs = np.minimum(g, GMAX)
    h = np.sqrt(np.maximum(1 - (gs / g) ** 2, 0))                      # the part of the target the own residual cannot give
    don = np.full(len(idx), -1)
    for s in (0, 1):
        i = np.flatnonzero((side[idx] == bool(s)) & (h > 0))
        if len(i):
            Pd, uvd = np.asarray(heads[1 - s][0]), np.asarray(heads[1 - s][1])
            don[i] = donors(P[idx[i], 0], np.asarray(root_uv)[idx[i]], Pd[:, 0], uvd)
    nv = _normals(root_uv)

    def work(sl):
        ii = idx[sl]
        X = _points(P[ii])
        N = X.shape[1]
        c, F, r, Lc = split(X, nv[ii])
        j = np.arange(N)[None]
        Y = gs[sl, None, None] * _warp(r, j / np.exp(lq[ii])[:, None])
        for s in (0, 1):
            m = np.flatnonzero((don[sl] >= 0) & (side[ii] == bool(s)))
            if not len(m):
                continue
            dn = don[sl][m]
            Ph, uvh = heads[1 - s]
            _, _, rd, Ld = split(_points(np.asarray(Ph)[dn]), _normals(np.asarray(uvh)[dn]))
            td = _texel(np.asarray(uvh)[dn]) // CELL
            fd = full[1 - s][td[:, 0], td[:, 1]]
            a = h[sl][m] * np.minimum((np.exp(tg[ii[m], 0]) - R0) / np.maximum(np.exp(fd[:, 0]) - R0, 1e-6), GMAX)
            q = np.exp(np.clip(tg[ii[m], 1] - fd[:, 1], -np.log(QMAX), np.log(QMAX)))
            Y[m] += a[:, None, None] * _warp(rd, j * (Lc[m] / np.maximum(Ld, 1e-6) / q)[:, None])
        return c + np.einsum("snij,snj->sni", F, Y)
    Z = np.concatenate(_map(work, len(idx)))
    from strokeapp import perm
    Z = perm._resample_fast(Z, P.shape[1]).astype(np.float32)
    Z[:, 0] = P[idx, 0]
    before = int((headfix.depth(P[idx]) > headfix.DEEP).sum())
    Z, _ = headfix.push_out(Z)
    out = P.copy()
    out[idx] = Z
    med = lambda x: float(np.median(x)) if len(x) else 0.0  # noqa: E731
    info.update(n_changed=int(len(idx)), n_donor=int((h > 0).sum()), R_mm=[round(1000 * med(p[0]), 2) for p in par],
                lam_cm=[round(100 * med(p[1]), 2) for p in par],
                through_head=[before, int((headfix.depth(Z) > headfix.DEEP).sum())], ms=round(1000 * (time.time() - t0)))
    log(f"style {mode}: curl radius {info['R_mm']} mm, wavelength {info['lam_cm']} cm (hair 0 / 1), {len(idx)} of {len(P)} strands "
        f"changed, {info['n_donor']} with a donor's curl, through the head {info['through_head']} ({info['ms']} ms)")
    return out, info
