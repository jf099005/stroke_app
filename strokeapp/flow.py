"""Scalp flow field of a (fused) hair, its |div| and the hair's density, fast enough to show after every fusion.

Same quantities as the research code, on the same scalp grid (n x n cells, each with a column along its normal):
    vec   per-cell weighted mean of the strands' unit tangents (hair_algorithms.flow_field.compute_grid_vector_field)
    flux  net outward flux of those tangents through the column's faces (cal_grid_flux_3d); |flux| = "|div|", large
          where the flow is discontinuous: partings, whorls, a junction that does not match
    roots  strand roots in the cell per cm2 of scalp
    above  strands passing through the column above the cell (rooted there or not) per cm2 of its cross-section
    curv / length / straight   shape of the strands rooted in the cell (median of the cell's strands, strand_shape):
          mean curvature (1/cm; Perm's metric: 1 / the circumradius of 3 neighboring points, utils/metric.py, here on
          points resampled every STEP of arc length so that it does not depend on the point count), length (cm),
          chord / arc length (1 = straight)
There vec and flux are two Python loops over the cells (~11 s for 100 k strands at n = 32); here one numba pass over the samples.

    r = compute(positions, n=32)     # dict(vec (n, n, 3) in the cell frame (t1, t2, normal), flux, ok, valid), (row, col)
    s = cell_sources(positions, source, r)                # which hair each cell's roots come from
    flow_rgb, div_rgb = images(r, s, [color_a, color_b])  # row 0 = forehead, as the app's scalp texture
    d = scalar_maps(r, s)                                 # {roots, above, curv, length, straight: dict(img, lo, hi = the color scale)}

n = 32 is the research default. At 64 (1.7 s) neighboring cells of hair_algorithms' ScalpGrid are partly out of order, so
the arrows would not be readable; the pages use 32.
"""
from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

BAND, MIN_PTS, SEG = 0.3, 3, 16          # edge_detect_flux_3d's band / min_pts; points per culling sphere
EDGE = 0.3                               # |div| above this = a discontinuity (the research's 2_stage / mask threshold)
_NB = None
_GRIDS, _AREAS = {}, {}
STEP, MIN_SEG = 0.005, 3                 # m: curvature on points this far apart; strands shorter than MIN_SEG steps have none
SCALAR = ("roots", "above", "curv", "length", "straight")
MIN_AREA = 0.2                           # cells with less scalp under them than this share of their cross-section have no root density
_LOCK = threading.Lock()


def _numba():
    import numba

    @numba.njit(cache=True, nogil=True)
    def spheres(pos, s0, s1, cen, rad):
        P = pos.shape[1]
        for s in range(s0, s1):
            for k in range(cen.shape[1]):
                p0, p1 = k * SEG, min(P, (k + 1) * SEG)
                for a in range(3):
                    m = 0.0
                    for p in range(p0, p1):
                        m += pos[s, p, a]
                    cen[s, k, a] = m / (p1 - p0)
                r = 0.0
                for p in range(p0, p1):
                    d = 0.0
                    for a in range(3):
                        d += (pos[s, p, a] - cen[s, k, a]) ** 2
                    r = max(r, d)
                rad[s, k] = np.sqrt(r) * (1 + 1e-5) + 1e-7

    @numba.njit(cache=True, nogil=True)
    def cells(pos, cen, rad, o, B, hs, hmin, hmax, c0, step, vec, flux, ok, above):
        """cells c0, c0 + step, ...: B (C, 3, 3) rows = t1, t2, normal"""
        S, P = pos.shape[0], pos.shape[1]
        ext = np.array([hs, hs, 0.5 * (hmax - hmin)])
        mid = np.array([0.0, 0.0, 0.5 * (hmax + hmin)])
        edge = 1.0 - 2.0 * BAND
        x, t = np.empty(3), np.empty(3)
        for c in range(c0, o.shape[0], step):
            b, q = B[c], o[c]
            W, V = 0.0, np.zeros(3)
            n, w_, v_ = np.zeros((3, 2), np.int64), np.zeros((3, 2)), np.zeros((3, 2))      # per axis: - / + band
            M = 0
            for s in range(S):
                M0 = M
                for k in range(cen.shape[1]):
                    r = rad[s, k]
                    d0, d1, d2 = cen[s, k, 0] - q[0], cen[s, k, 1] - q[1], cen[s, k, 2] - q[2]
                    if abs(d0 * b[0, 0] + d1 * b[0, 1] + d2 * b[0, 2]) > hs + r:
                        continue
                    if abs(d0 * b[1, 0] + d1 * b[1, 1] + d2 * b[1, 2]) > hs + r:
                        continue
                    h = d0 * b[2, 0] + d1 * b[2, 1] + d2 * b[2, 2]
                    if h < hmin - r or h > hmax + r:
                        continue
                    for p in range(k * SEG, min(P, (k + 1) * SEG)):
                        d0, d1, d2 = pos[s, p, 0] - q[0], pos[s, p, 1] - q[1], pos[s, p, 2] - q[2]
                        for a in range(3):
                            x[a] = d0 * b[a, 0] + d1 * b[a, 1] + d2 * b[a, 2]
                        if abs(x[0]) > hs or abs(x[1]) > hs or x[2] < hmin or x[2] > hmax:
                            continue
                        i, j = min(p + 1, P - 1), max(p - 1, 0)
                        d0, d1, d2 = pos[s, i, 0] - pos[s, j, 0], pos[s, i, 1] - pos[s, j, 1], pos[s, i, 2] - pos[s, j, 2]
                        m = np.sqrt(d0 * d0 + d1 * d1 + d2 * d2) + 1e-12
                        w = float(P - 1 - p)
                        M += 1
                        W += w
                        for a in range(3):
                            t[a] = (d0 * b[a, 0] + d1 * b[a, 1] + d2 * b[a, 2]) / m
                            V[a] += w * t[a]
                            u = (x[a] - mid[a]) / ext[a]
                            if u >= edge or u <= -edge:
                                e = 1 if u >= edge else 0
                                n[a, e] += 1
                                w_[a, e] += w
                                v_[a, e] += w * t[a]
                above[c] += M > M0
            if W > 0:
                for a in range(3):
                    vec[c, a] = V[a] / W
            if M < 2 * MIN_PTS:
                continue
            for a in range(3):
                if n[a, 0] < MIN_PTS or n[a, 1] < MIN_PTS or w_[a, 0] <= 0 or w_[a, 1] <= 0:
                    continue
                flux[c] += (v_[a, 1] / w_[a, 1] - v_[a, 0] / w_[a, 0]) * hs / (2.0 * (1.0 - BAND) * ext[a])
                ok[c] = True
    return spheres, cells


def grid(n):
    """hair_algorithms' ScalpGrid (cached)"""
    with _LOCK:
        if n not in _GRIDS:
            from hair_algorithms.update_contour import ScalpGrid
            _GRIDS[n] = ScalpGrid.from_dataset(n)
        return _GRIDS[n]


def _in_cells(g, points):
    """(cells,) number of points on the scalp (strand roots, samples of the mesh) within each valid cell's cross-section"""
    from scipy.spatial import cKDTree
    from hair_algorithms.update_contour.grid import uv_to_rc
    v, hs = uv_to_rc(g.grid_valid), g.half_size
    o, t1, t2, nm = (np.asarray(uv_to_rc(a)[v], np.float64) for a in (g.grid_pos, g.grid_t1, g.grid_t2, g.grid_normal))
    out = np.zeros(len(o))
    if len(points):
        for c, i in enumerate(cKDTree(points).query_ball_point(o, 2 * hs)):
            d = points[i] - o[c]
            out[c] = ((np.abs(d @ t1[c]) <= hs) & (np.abs(d @ t2[c]) <= hs) & (np.abs(d @ nm[c]) <= hs)).sum()
    return out


def _areas(n, samples=400000):
    """(cells,) m2 of scalp within each valid cell's cross-section (less than the whole at the scalp's edge; cached)"""
    g = grid(n)
    with _LOCK:
        if n not in _AREAS:
            from hair_algorithms.scalp.scalp_grid import load_scalp_mesh
            from hair_algorithms.update_contour.grid import default_dataset_path
            V, _, _, F = load_scalp_mesh(os.path.join(default_dataset_path(), "body_data", "scalp.ply"))
            T = np.asarray(V, np.float64)[np.asarray(F)]
            a = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2
            rng = np.random.default_rng(0)
            f, u = rng.choice(len(a), samples, p=a / a.sum()), rng.random((samples, 2))
            u = np.where(u.sum(1, keepdims=True) > 1, 1 - u, u)
            P = T[f, 0] + u[:, :1] * (T[f, 1] - T[f, 0]) + u[:, 1:] * (T[f, 2] - T[f, 0])
            _AREAS[n] = _in_cells(g, P) * a.sum() / samples
        return _AREAS[n]


def compute(positions, n=32):
    global _NB
    from hair_algorithms.update_contour.grid import H_MAX, H_MIN, uv_to_rc
    g = grid(n)
    with _LOCK:
        if _NB is None:
            _NB = _numba()
    spheres, cells = _NB
    pos = np.ascontiguousarray(positions, np.float32)
    S = len(pos)
    valid = np.ascontiguousarray(g.valid_rc)
    o = np.ascontiguousarray(uv_to_rc(g.grid_pos)[valid], np.float64)
    B = np.ascontiguousarray(np.stack([uv_to_rc(a)[valid] for a in (g.grid_t1, g.grid_t2, g.grid_normal)], 1), np.float64)
    ns = (pos.shape[1] + SEG - 1) // SEG
    cen, rad = np.empty((S, ns, 3), np.float32), np.empty((S, ns), np.float32)
    v, f, ok = np.zeros((len(o), 3)), np.zeros(len(o)), np.zeros(len(o), bool)
    above = np.zeros(len(o), np.int64)
    T = max(1, (os.cpu_count() or 4) - 2)                 # threads, not numba's parallel: other requests run numba too
    with ThreadPoolExecutor(T) as ex:
        cut = np.linspace(0, S, T + 1).astype(int)
        list(ex.map(lambda i: spheres(pos, cut[i], cut[i + 1], cen, rad), range(T)))
        K = 4 * T
        list(ex.map(lambda i: cells(pos, cen, rad, o, B, float(g.half_size), float(H_MIN), float(H_MAX), i, K, v, f, ok, above),
                    range(K)))
    out = dict(n=n, valid=valid, vec=np.zeros((n, n, 3)), flux=np.zeros((n, n)), ok=np.zeros((n, n), bool))
    out["vec"][valid], out["flux"][valid], out["ok"][valid] = v, f, ok
    full, area = (2 * g.half_size) ** 2, _areas(n)
    out["roots"], out["above"] = np.full((n, n), np.nan), np.full((n, n), np.nan)               # per cm2; nan = no value
    out["roots"][valid] = np.where(area >= MIN_AREA * full, _in_cells(g, pos[:, 0].astype(np.float64)) / np.maximum(area, 1e-12) / 1e4, np.nan)
    out["above"][valid] = above / full / 1e4
    out.update(_shape_maps(pos, out, g))
    return out


def strand_shape(positions, step=STEP):
    """per strand: (mean curvature 1/m, length m, chord / length); curvature nan when shorter than MIN_SEG steps"""
    P = np.asarray(positions, np.float64)
    seg = np.linalg.norm(np.diff(P, axis=1), axis=-1)
    s = np.concatenate([np.zeros((len(P), 1)), np.cumsum(seg, 1)], 1)
    L = s[:, -1]
    chord = np.linalg.norm(P[:, -1] - P[:, 0], axis=-1)
    curv = np.full(len(P), np.nan)
    order = np.argsort(L)
    for i0 in range(0, len(P), 8192):                          # chunks of similar length: m points per strand
        sl = order[i0:i0 + 8192]
        m = int(np.ceil(L[sl].max() / step)) + 1
        t = np.arange(m) * step                                 # resample every `step` of arc length
        ok = t[None] <= L[sl, None]
        sc = s[sl]
        off = np.arange(len(sc))[:, None] * (L[sl].max() + 2 * step)            # all strands' arc lengths in one sorted array
        j = np.searchsorted((sc + off).ravel(), (t[None] + off).ravel(), side="right").reshape(len(sc), m)
        j = np.clip(j - np.arange(len(sc))[:, None] * P.shape[1] - 1, 0, P.shape[1] - 2)
        s0, s1 = np.take_along_axis(s[sl], j, 1), np.take_along_axis(s[sl], j + 1, 1)
        w = np.clip((t[None] - s0) / np.maximum(s1 - s0, 1e-12), 0, 1)[..., None]
        Q = np.take_along_axis(P[sl], j[..., None], 1) * (1 - w) + np.take_along_axis(P[sl], j[..., None] + 1, 1) * w
        a, b = Q[:, :-2] - Q[:, 2:], Q[:, 1:-1] - Q[:, 2:]        # utils/metric.py curvature
        k = 2 * np.linalg.norm(np.cross(a, b), axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) * np.linalg.norm(a - b, axis=-1) + 1e-12)
        v = ok[:, 2:]
        n = v.sum(1)
        curv[sl] = np.where(n >= MIN_SEG, (k * v).sum(1) / np.maximum(n, 1), np.nan)
    return curv, L, chord / np.maximum(L, 1e-12)


def _shape_maps(pos, r, g):
    """curv (1/cm), length (cm), straight per cell: median over the strands rooted nearest to it (nan = no roots)"""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    from hair_algorithms.update_contour.grid import uv_to_rc
    v = r["valid"]
    cell = cKDTree(uv_to_rc(g.grid_pos)[v]).query(pos[:, 0])[1]
    out = {}
    for k, x in zip(("curv", "length", "straight"), strand_shape(pos)):
        x = x / 100 if k == "curv" else x * 100 if k == "length" else x
        f = np.isfinite(x)
        m = np.full(v.shape, np.nan)
        if f.any():
            idx = np.arange(int(v.sum()))
            has = np.bincount(cell[f], minlength=len(idx)) > 0
            med = np.asarray(ndimage.median(x[f], cell[f], idx), np.float64)
            m[v] = np.where(has, med, np.nan)
        out[k] = m
    return out


def cell_sources(positions, source, r):
    """(n, n) int8: the source (0, 1, ...) of most strands rooted in the cell, -1 = no roots. By the nearest cell in 3D (the
    app's root_uv is not in ScalpGrid's uv convention, and strand files may have none)"""
    from scipy.spatial import cKDTree
    from hair_algorithms.update_contour.grid import uv_to_rc
    v = r["valid"]
    i = cKDTree(uv_to_rc(grid(r["n"]).grid_pos)[v]).query(positions[:, 0])[1]
    cnt = np.stack([np.bincount(i[source == k], minlength=int(v.sum())) for k in range(max(int(source.max(initial=0)) + 1, 2))])
    out = np.full(v.shape, -1, np.int8)
    out[v] = np.where(cnt.sum(0) > 0, cnt.argmax(0), -1)
    return out


def _seam_edges(src):
    """cell edges between the cells of different sources -> [((col, row), (col, row))] in cell units"""
    e = []
    for (r, c) in np.argwhere((src[:, :-1] >= 0) & (src[:, 1:] >= 0) & (src[:, :-1] != src[:, 1:])):
        e.append(((c + 1, r), (c + 1, r + 1)))
    for (r, c) in np.argwhere((src[:-1] >= 0) & (src[1:] >= 0) & (src[:-1] != src[1:])):
        e.append(((c, r + 1), (c + 1, r + 1)))
    return e


def stats(r, src):
    """mean |div| and the SCALAR maps over the hair's cells and over the cells along the junction (a 4-neighbor from the other
    hair); jump[k] = mean |difference| of 4-neighbor cells [across the junction, of the same source]"""
    d, ok = np.abs(r["flux"]), r["ok"] & (src >= 0)
    seam = np.zeros_like(ok)
    for ax in (0, 1):
        a, b = (src[:, :-1], src[:, 1:]) if ax else (src[:-1], src[1:])
        x = (a >= 0) & (b >= 0) & (a != b)
        if ax:
            seam[:, :-1] |= x
            seam[:, 1:] |= x
        else:
            seam[:-1] |= x
            seam[1:] |= x
    den, jump = {}, {}
    for k in SCALAR:
        x, has = r[k], np.isfinite(r[k]) & (src >= 0)
        den[k] = [float(x[q].mean()) if q.any() else None for q in (has & seam, has & ~seam)]     # [junction, the rest]
        dd = [[], []]
        for a, b, sa, sb, ha, hb in ((x[:, :-1], x[:, 1:], src[:, :-1], src[:, 1:], has[:, :-1], has[:, 1:]),
                                     (x[:-1], x[1:], src[:-1], src[1:], has[:-1], has[1:])):
            q = ha & hb
            dd[0].append(np.abs(a - b)[q & (sa != sb)])
            dd[1].append(np.abs(a - b)[q & (sa == sb)])
        jump[k] = [float(np.concatenate(d).mean()) if sum(map(len, d)) else None for d in dd]
    seam &= ok
    rest = ok & ~seam
    m = lambda q: float(d[q].mean()) if q.any() else None  # noqa: E731
    f = lambda q: float((d[q] > EDGE).mean()) if q.any() else None  # noqa: E731
    return dict(n=r["n"], seam_cells=int(seam.sum()), seam=m(seam), rest=m(rest), seam_high=f(seam), rest_high=f(rest), jump=jump, **den)


def images(r, src, cols, cell=28):
    """(arrows of the in-plane flow, root -> tip, length = how well the cell's strands agree, in the source's color
    cols[source];
    |div| 0..1 in magma), both with the junction's cell edges; black background, gray = the scalp's outline"""
    n = r["n"]
    up = lambda a: cv2.resize(a, (n * cell, n * cell), interpolation=cv2.INTER_NEAREST)  # noqa: E731
    hull, _ = cv2.findContours(up(r["valid"].astype(np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    d = np.clip(np.abs(r["flux"]), 0, 1) * r["ok"]
    div = cv2.applyColorMap((d * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)[..., ::-1]
    div = up(np.ascontiguousarray(np.where(r["ok"][..., None], div, 0).astype(np.uint8)))
    arr = np.zeros_like(div)
    pal = {**dict(enumerate(cols)), -1: (110, 110, 110)}
    q = lambda x: int(round(x * 16))  # noqa: E731       (sub-pixel coordinates: shift = 4)
    for i, c in np.argwhere(r["valid"]):
        x, y = r["vec"][i, c, 0], -r["vec"][i, c, 1]        # t1 = +col, t2 = -row
        m = float(np.hypot(x, y))
        if m < 0.03:
            continue
        h = 0.55 * cell                                     # |mean| = 1 -> 1.1 cells long
        cx, cy = (c + 0.5) * cell, (i + 0.5) * cell
        cv2.arrowedLine(arr, (q(cx - h * x), q(cy - h * y)), (q(cx + h * x), q(cy + h * y)), pal[int(src[i, c])], 2,
                        cv2.LINE_AA, 4, 0.35)
    for im, col in ((arr, (255, 255, 255)), (div, (58, 209, 255))):
        cv2.drawContours(im, hull, -1, (90, 90, 96), 1, cv2.LINE_AA)
        for a, b in _seam_edges(src):
            cv2.line(im, tuple(int(v) * cell for v in a), tuple(int(v) * cell for v in b), col, 2)
    return arr, div


# color scales of the SCALAR maps: None = from 0 to a round number above the hair's 98th percentile (hairs of similar
# density get the same one), else fixed (lo, hi), so that hairs can be compared
SCALES = dict(roots=None, above=None, curv=(0.0, 0.5), length=(0.0, 60.0), straight=(0.3, 1.0))


def scalar_maps(r, src, cell=28):
    """the SCALAR maps as images like images()' |div| (viridis, black = no value) -> {name: dict(img, lo, hi)}"""
    n, out = r["n"], {}
    up = lambda a: cv2.resize(a, (n * cell, n * cell), interpolation=cv2.INTER_NEAREST)  # noqa: E731
    hull, _ = cv2.findContours(up(r["valid"].astype(np.uint8)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for k in SCALAR:
        x, has = r[k], np.isfinite(r[k])
        lo, top = SCALES[k] or (0.0, None)
        if top is None:
            p = max(float(np.percentile(x[has], 98)) if has.any() else 0.0, 1e-6)
            e = 10.0 ** np.floor(np.log10(p))
            top = next(m * e for m in (1, 1.5, 2, 3, 5, 7, 10) if m * e >= p * 0.999)
        im = cv2.applyColorMap((np.clip((np.nan_to_num(x, nan=lo) - lo) / (top - lo), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[..., ::-1]
        im = up(np.ascontiguousarray(np.where(has[..., None], im, 0).astype(np.uint8)))
        cv2.drawContours(im, hull, -1, (90, 90, 96), 1, cv2.LINE_AA)
        for a, b in _seam_edges(src):
            cv2.line(im, tuple(int(v) * cell for v in a), tuple(int(v) * cell for v in b), (255, 255, 255), 2)
        out[k] = dict(img=im, lo=float(lo), hi=float(top))
    return out
