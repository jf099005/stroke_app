"""Seam repair of a drag fusion: the growth lines (partings) of the two hairs are joined and the root directions made
continuous across the seam. Post-step of fusion.drag_run(parting=...), off by default.

    lines = find(P, root_uv)                                       # the partings of one hair: [(n, 2) texel polylines]
    P2, info = repair(P, source, root_uv, base, lines_a, mask)     # P2: only B strands rooted near the seam changed

A parting is a curve across which the root directions point away from each other. Smoothing or averaging over it (latent
blend, Perm) cancels the two sides, so here it is handled first, then used as a barrier:
 1. find(): texels whose neighbors 1 texel to either side have root directions > ANGLE apart and diverging (positive
    divergence alone does not tell a parting from a mismatch at the seam, so it is run on each hair BEFORE the fusion)
 2. the partings end where the region is cut. Each end of A's is joined with the nearest end of B's by a smooth curve that
    leaves along A's parting and runs into B's `reach` further back
 3. the B strands between that curve and B's old parting are now on the wrong side: they take the path of a B strand from
    the other side of the old parting, entered at the point closest to their own root (flip)
 4. the root directions (local scalp frame) within `band` of the seam = harmonic interpolation between A's at the seam and
    B's at the band's end, without links across partings (cf. arXiv 2608.13679 sec. 3.4)
 5. strands follow by a displacement that has the new direction at the root and is gone `back` further along: tips, curls
    and the far part stay as they are
A's strands never move. Lengths in meters, curves in texels (row, col) of the 256 scalp texture.
"""
from __future__ import annotations

import time

import numpy as np

RES = 256
ANGLE, MIN_LEN = 60.0, 0.015     # deg; a shorter parting is noise
ROOT = 0.02                      # the root direction = the chord to 2 cm along the strand
DEFAULTS = dict(reach=0.06, band=0.03, back=0.12, max_gap=0.09, cap=45.0, flip=True, smooth=True)
HOLD = 0.02                      # the new direction is kept this far before the strand starts to return to its path
KEEP = 0.08                      # a flipped strand keeps this share of its offset, so that copies do not coincide
TURN = 75.0                      # deg: a larger turn of the root is not bent, the strand adopts a neighbor's path
SPILL = 0.02                     # A's parting still separates B's strands this far outside A's region
INTO = 0.5                       # a flipped strand d from the old parting copies one INTO * d behind it


def _texel(uv):
    return np.clip(np.floor(np.asarray(uv) * RES).astype(np.int64), 0, RES - 1)


def _arc(P):
    return np.concatenate([np.zeros((len(P), 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), 1)], 1)


def root_dirs(P, uv):
    """(N, 3) unit root direction in the local scalp frame (row, col, normal)"""
    from strokeapp import fusion
    t = _texel(uv)
    k = np.minimum((_arc(P) < ROOT).sum(1), P.shape[1] - 1)
    d = P[np.arange(len(P)), k].astype(np.float64) - P[:, 0]
    d = np.einsum("sji,sj->si", fusion.scalp_maps()["frame"][t[:, 0], t[:, 1]], d)
    return d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)


def dir_map(P, uv):
    """(256, 256, 3) mean root direction per texel (unit), (256, 256) bool: has roots"""
    d, t = root_dirs(P, uv), _texel(uv)
    M, n = np.zeros((RES, RES, 3)), np.zeros((RES, RES))
    np.add.at(M, (t[:, 0], t[:, 1]), d)
    np.add.at(n, (t[:, 0], t[:, 1]), 1)
    return M / (np.linalg.norm(M, axis=-1, keepdims=True) + 1e-12), n > 0


def texel_size():
    """median distance between neighboring texels on the scalp (m)"""
    from strokeapp import fusion
    S = fusion.scalp_maps()
    v = S["valid"][:, 1:] & S["valid"][:, :-1]
    return float(np.median(np.linalg.norm(np.diff(S["pos"], axis=1), axis=-1)[v]))


def _length(c):
    from strokeapp import fusion
    t = np.clip(np.round(c).astype(int), 0, RES - 1)
    X = fusion.scalp_maps()["pos"][t[::4, 0], t[::4, 1]]
    return float(np.linalg.norm(np.diff(X, axis=0), axis=1).sum())


def _resample(c, step=1.0):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    t = np.linspace(0, s[-1], max(int(round(s[-1] / step)) + 1, 2))
    return np.stack([np.interp(t, s, c[:, a]) for a in range(2)], 1)


def opposing(P, uv, angle=ANGLE):
    """(256, 256) bool: texels with diverging root directions more than `angle` apart on their two sides"""
    from scipy.ndimage import distance_transform_edt
    D, has = dir_map(P, uv)
    dist, (ir, ic) = distance_transform_edt(~has, return_indices=True)
    T = D[ir, ic][..., :2]
    T = T / (np.linalg.norm(T, axis=-1, keepdims=True) + 1e-12)
    ok = dist <= 2.5
    out = np.zeros((RES, RES), bool)
    for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
        a, b = np.roll(T, (dr, dc), (0, 1)), np.roll(T, (-dr, -dc), (0, 1))     # texel - step, texel + step
        e = np.array([dr, dc]) / np.hypot(dr, dc)
        oa, ob = np.roll(ok, (dr, dc), (0, 1)), np.roll(ok, (-dr, -dc), (0, 1))
        out |= oa & ob & ((a * b).sum(-1) < np.cos(np.radians(angle))) & (((b - a) @ e) > 0.5)
    return out & ok


def find(P, uv, angle=ANGLE, min_len=MIN_LEN):
    """the partings of a hair, longest first: [(n, 2) float polyline in texels, ~1 texel apart]"""
    from scipy.ndimage import gaussian_filter1d, label
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree
    m = opposing(P, uv, angle)
    lab, n = label(m, np.ones((3, 3)))
    size = np.bincount(lab.ravel(), minlength=n + 1)
    rc = np.argwhere(m & (size[lab] >= 4)).astype(float)
    if len(rc) < 4:
        return []
    pairs = cKDTree(rc).query_pairs(4.3, output_type="ndarray")                 # bridges gaps of a few texels
    w = np.linalg.norm(rc[pairs[:, 0]] - rc[pairs[:, 1]], axis=1) ** 2           # squared: many small steps, the ridge
    G = coo_matrix((w, (pairs[:, 0], pairs[:, 1])), (len(rc),) * 2).tocsr()
    left, out = np.ones(len(rc), bool), []
    while left.any():
        i = int(np.flatnonzero(left)[0])
        d = dijkstra(G, directed=False, indices=i)
        comp = np.flatnonzero(np.isfinite(d))
        a = comp[np.argmax(d[comp])]
        d, pre = dijkstra(G, directed=False, indices=a, return_predecessors=True)
        b = comp[np.argmax(d[comp])]
        path = [b]
        while path[-1] != a:
            path.append(pre[path[-1]])
        left[comp] = False
        c = rc[path]
        if len(c) < 4:
            continue
        c = _resample(c)
        s = gaussian_filter1d(c, 3, axis=0, mode="nearest")
        s[0], s[-1] = c[0], c[-1]
        if _length(s) >= min_len:
            out.append(s)
    return sorted(out, key=lambda c: -len(c))


def move(lines, cen, d, deg):
    """polylines carried along with a dragged region (fusion.place)"""
    from strokeapp import fusion
    R, cen = fusion._rot(deg), np.asarray(cen, float)
    return [(c - cen) @ R.T + cen + np.asarray(d, float) for c in lines]


def _cut(line, inside):
    """the runs of a polyline where inside[...] holds -> [(polyline, start is a cut, end is a cut)]"""
    t = np.clip(np.round(line).astype(int), 0, RES - 1)
    k = np.r_[False, inside[t[:, 0], t[:, 1]], False]
    a, b = np.flatnonzero(k[1:] & ~k[:-1]), np.flatnonzero(~k[1:] & k[:-1])
    return [(line[i:j], i > 0, j < len(line)) for i, j in zip(a, b) if j - i >= 3]


def _extend(c, n):
    """a polyline n texels longer at both ends, straight on"""
    a, b = c[0] - c[min(6, len(c) - 1)], c[-1] - c[max(len(c) - 7, 0)]
    a, b = (x / (np.linalg.norm(x) + 1e-9) for x in (a, b))
    k = np.arange(1, n + 1)[:, None]
    return np.concatenate([c[0] + k[::-1] * a, c, c[-1] + k * b])


def _ends(lines, inside):
    """the cut ends: [polyline running away from the cut (first point = the end at the cut)]"""
    out = []
    for c in lines:
        for run, s, e in _cut(c, inside):
            out += ([run] if s else []) + ([run[::-1]] if e else [])
    return out


def _bridge(a, b, n):
    """from a's first point, leaving in the direction a comes from, into b at its n-th point, along b (cubic Hermite)"""
    k = min(n, len(b) - 1)
    ta, tb = a[0] - a[min(8, len(a) - 1)], b[min(k + 8, len(b) - 1)] - b[max(k - 8, 0)]
    L = np.linalg.norm(b[k] - a[0])
    ta, tb = (0.8 * L * x / (np.linalg.norm(x) + 1e-9) for x in (ta, tb))
    t = np.linspace(0, 1, 64)[:, None]
    c = (2 * t**3 - 3 * t**2 + 1) * a[0] + (t**3 - 2 * t**2 + t) * ta + (3 * t**2 - 2 * t**3) * b[k] + (t**3 - t**2) * tb
    return _resample(c), k


def _polygon(c):
    import cv2
    m = np.zeros((RES, RES), np.uint8)
    cv2.fillPoly(m, [np.round(c[:, ::-1]).astype(np.int32)], 1)
    return m > 0


def plan(base, root_uv, source, lines_a, lines_b, side_a, reach, max_gap):
    """joins the cut ends -> [dict(bridge, old = B's parting given up, zone (256, 256) bool: strands to flip, gap m)],
    the partings of the result"""
    from scipy.ndimage import binary_dilation
    px = texel_size()
    near = binary_dilation(side_a, iterations=3)
    ea = _ends(lines_a, binary_dilation(side_a, iterations=3))        # A's region often ends on its own parting
    eb = _ends(lines_b, ~side_a)
    cand = sorted((float(np.linalg.norm(a[0] - b[0])) * px, i, j) for i, a in enumerate(ea) for j, b in enumerate(eb))
    joins, ua, ub, kept = [], set(), set(), []
    drop = []
    for g, i, j in cand:
        if g > max_gap or i in ua or j in ub:
            continue
        ua.add(i), ub.add(j)
        br, k = _bridge(ea[i], eb[j], int(round(max(reach, 1.2 * g) / px)))
        old = eb[j][:k + 1]
        zone = _polygon(np.concatenate([br, old[::-1]])) & ~side_a
        joins.append(dict(bridge=br, old=old, zone=zone, gap=g))
        kept.append(br)
        drop.append(old)
    joined = [ea[i][0] for i in ua]
    for c in lines_a:
        t = np.clip(np.round(c).astype(int), 0, RES - 1)
        k = np.flatnonzero(near[t[:, 0], t[:, 1]])
        if not len(k):
            continue
        c = _extend(c, 6)                                             # up to the hairline: a gap there would leak
        i, j, n = k[0] + 6, k[-1] + 6, int(round(SPILL / px))
        free = [not any(np.linalg.norm(c[q] - e) < 2 for e in joined) for q in (i, j)]
        kept.append(c[(max(i - n, 0) if free[0] else i):(min(j + n, len(c) - 1) if free[1] else j) + 1])
    for c in lines_b:                                                 # B's partings without the parts given up
        ok = ~side_a
        for o in drop:
            t = np.round(o).astype(int)
            z = np.zeros((RES, RES), bool)
            z[t[:, 0], t[:, 1]] = True
            ok = ok & ~binary_dilation(z, iterations=1)
        kept += [r for r, _, _ in _cut(c, ok)]
    return joins, kept


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def flip(P, idx, uv, join, base, back):
    """strands idx (in the join's zone) take the path of a B strand from the other side of the old parting -> (n, K, 3)"""
    from scipy.spatial import cKDTree
    Pb, uvb = base
    old = join["old"]
    rc = np.asarray(uv)[idx] * RES - 0.5
    d, j = cKDTree(old).query(rc)
    tan = np.gradient(old, axis=0)[j]
    nrm = np.stack([-tan[:, 1], tan[:, 0]], 1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    sgn = np.sign(np.median(((rc - old[j]) * nrm).sum(1)[d > 2])) if (d > 2).any() else 1.0
    q = old[j] - sgn * nrm * (2.5 + INTO * d)[:, None]                 # behind the old parting
    rb = np.asarray(uvb) * RES - 0.5
    db, jb = cKDTree(old).query(rb)
    tb = np.gradient(old, axis=0)[jb]
    other = sgn * ((rb - old[jb]) * np.stack([-tb[:, 1], tb[:, 0]], 1)).sum(1) < 0
    pool = np.flatnonzero(other & (db > 1.5))
    if not len(pool):
        return P[idx], 0
    src = pool[cKDTree(rb[pool]).query(q)[1]]
    return follow(P[idx, 0], Pb[src], P.shape[1], back).astype(P.dtype), len(idx)


def follow(roots, donors, K, back):
    """strands from new roots into the paths of donor strands: each path is entered at the point closest to the root
    (first half only), the offset fades over `back` -> (n, K, 3); the tips stay the donors'"""
    out = np.empty((len(roots), K, 3))
    for n, (r, X) in enumerate(zip(np.asarray(roots, np.float64), np.asarray(donors, np.float64))):
        S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]
        k = int(np.argmin(np.where(S < 0.5 * S[-1], np.linalg.norm(X - r, axis=1), np.inf)))
        off = r - X[k]
        L = min(max(back, 1.6 * np.linalg.norm(off)), 0.7 * max(S[-1] - S[k], 1e-6))
        w = KEEP + (1 - KEEP) * (1 - _smoothstep((S[k:] - S[k]) / L))
        Y = X[k:] + off * w[:, None]
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Y, axis=0), axis=1))]
        t = np.linspace(0, a[-1], K)
        out[n] = np.stack([np.interp(t, a, Y[:, c]) for c in range(3)], 1)
    return out


def adopt(P, idx, uv, target, back):
    """strands idx whose root would turn by more than TURN: the path of the nearest strand that already has about the
    target direction (a bend that large would be a kink) -> (n, K, 3)"""
    from scipy.spatial import cKDTree
    d, rest = root_dirs(P, uv), np.ones(len(P), bool)
    rest[idx] = False
    pool = np.flatnonzero(rest)
    k = min(200, len(pool))
    nn = pool[cKDTree(P[pool, 0]).query(P[idx, 0], k=k)[1]].reshape(len(idx), k)
    ok = np.einsum("nka,na->nk", d[nn], target) > np.cos(np.radians(35))
    src = nn[np.arange(len(idx)), np.where(ok.any(1), ok.argmax(1), np.einsum("nka,na->nk", d[nn], target).argmax(1))]
    return follow(P[idx, 0], P[src], P.shape[1], back).astype(P.dtype)


def _barrier(lines):
    """texel edges that cross a parting -> (256, 256) bool cut_down (to row + 1), cut_right (to col + 1)"""
    down, right = np.zeros((RES, RES), bool), np.zeros((RES, RES), bool)
    for c in lines:
        c = _resample(c, 0.2)
        m = 0.5 * (c[1:] + c[:-1])
        for a, b, p in ((c[:-1], c[1:], m),):
            f = np.floor(a) != np.floor(b)
            for q0, q1 in zip(a[f[:, 1]], b[f[:, 1]]):                 # crosses a column of texel centers: cuts a vertical edge
                r, k = int(np.floor(0.5 * (q0[0] + q1[0]))), int(max(np.floor(q0[1]), np.floor(q1[1])))
                if 0 <= r < RES and 0 <= k < RES:
                    down[r, k] = True
            for q0, q1 in zip(a[f[:, 0]], b[f[:, 0]]):
                r, k = int(max(np.floor(q0[0]), np.floor(q1[0]))), int(np.floor(0.5 * (q0[1] + q1[1])))
                if 0 <= r < RES and 0 <= k < RES:
                    right[r, k] = True
    return down, right


def smooth(D, has, side_a, region, lines, band):
    """harmonic root directions within `band` of A: fixed on A's texels and beyond the band -> (256, 256, 3), free mask"""
    from scipy.ndimage import distance_transform_edt
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse.linalg import spsolve
    from scipy.spatial import cKDTree
    from strokeapp import fusion
    X = fusion.scalp_maps()["pos"]
    use = region | side_a | has
    dist = np.full((RES, RES), np.inf)
    a = side_a & has
    if not a.any():
        return D, np.zeros((RES, RES), bool)
    dist[use] = cKDTree(X[a]).query(X[use])[0]
    free = use & ~side_a & (dist < band)
    fixed = use & ~free & has
    node = free | fixed
    id_ = np.full((RES, RES), -1)
    id_[node] = np.arange(node.sum())
    down, right = _barrier(lines)
    # the curves are smoothed: within a few texels of one, texels that point apart are on different sides as well
    rc = np.argwhere(node)
    close = np.zeros((RES, RES), bool)
    if lines:
        q = rc[cKDTree(np.concatenate(lines)).query(rc)[0] < 4]
        close[q[:, 0], q[:, 1]] = True
    _, (ir, ic) = distance_transform_edt(~has, return_indices=True)
    E = D[ir, ic]                                                       # texels without roots: as the nearest with
    n = int(node.sum())

    def graph(strict):
        I, J = [], []
        for sl0, sl1, cut in ((np.s_[:-1], np.s_[1:], down[:-1]), (np.s_[:, :-1], np.s_[:, 1:], right[:, :-1])):
            ok = node[sl0] & node[sl1] & ~cut
            if strict:
                ok &= ~(close[sl0] & close[sl1] & ((E[sl0] * E[sl1]).sum(-1) < np.cos(np.radians(TURN))))
            I.append(id_[sl0][ok]), J.append(id_[sl1][ok])
        I, J = np.concatenate(I), np.concatenate(J)
        W = coo_matrix((np.ones(len(I)), (I, J)), (n, n)).tocsr()
        return W + W.T

    u, f = np.where(has[node][:, None], D[node], 0.0), free[node].copy()
    for strict in (True, False):                                        # second round: pieces the strict test cut off entirely
        W = graph(strict)
        lab = connected_components(W, directed=False)[1]
        g = f & np.isin(lab, np.unique(lab[~f]))
        if g.any():
            L = diags(np.asarray(W.sum(1)).ravel()) - W
            k = ~f
            u[g] = np.stack([spsolve(L[g][:, g].tocsc(), -(L[g][:, k] @ u[k])[:, a]) for a in range(3)], 1)
            f &= ~g
    out = D.copy()
    u /= np.linalg.norm(u, axis=1, keepdims=True) + 1e-12
    out[node] = u
    return out, free


def holes(uv, region, mask, r=1.5):
    """(256, 256) bool: texels of the hair's region near the seam without a root within r texels (a refine cut them)"""
    from scipy.ndimage import binary_dilation, distance_transform_edt
    t = _texel(uv)
    has = np.zeros((RES, RES), bool)
    has[t[:, 0], t[:, 1]] = True
    core = distance_transform_edt(~has) > r
    n = int(round(0.02 / texel_size()))
    seam = binary_dilation(mask, iterations=n) & binary_dilation(region & ~mask, iterations=n)
    return binary_dilation(core & region & seam, iterations=int(np.ceil(r))) & ~has & region


def _capped(d0, d1, deg):
    """d1 - d0 for unit directions, the turn limited to deg"""
    c = np.clip((d0 * d1).sum(1), -1, 1)
    a = np.arccos(c)
    k = np.minimum(1, np.radians(deg) / np.maximum(a, 1e-9))[:, None]
    e = d1 - c[:, None] * d0
    e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-12
    a = a[:, None] * k
    return np.cos(a) * d0 + np.sin(a) * e - d0


def bend(P, idx, uv, delta, back):
    """displaces strands idx: root direction + delta (local frame), gone after `back` -> (n, K, 3)"""
    from strokeapp import fusion
    t = _texel(np.asarray(uv)[idx])
    d = np.einsum("sij,sj->si", fusion.scalp_maps()["frame"][t[:, 0], t[:, 1]], delta)
    X = P[idx].astype(np.float64)
    S = _arc(X)
    L = np.minimum(back, 0.8 * S[:, -1])[:, None]
    h = np.minimum(HOLD, 0.25 * L)
    b = S * (1 - _smoothstep((S - h) / (L - h + 1e-9)))
    return (X + b[..., None] * d[:, None]).astype(P.dtype)


def repair(P, source, root_uv, base, lines_a, mask, region=None, log=print, **opts):
    """P (N, K, 3), source (N,) 0 = A, root_uv (N, 2): the fused hair; base = (positions, root_uv) of B before the cut;
    lines_a: A's partings, already moved to the placed region (texels); mask (256, 256) bool: A's region
    -> (positions, info). info["joins"], info["lines"] = the partings of the result"""
    from scipy.ndimage import distance_transform_edt
    from strokeapp import headfix
    t0 = time.time()
    o = dict(DEFAULTS, **opts)
    P, A = np.array(P, np.float32), np.asarray(source) == 0
    t = _texel(root_uv)
    region = np.asarray(mask, bool) if region is None else np.asarray(region, bool) | np.asarray(mask, bool)
    own = [np.zeros((RES, RES), bool) for _ in range(2)]               # A's side = where the nearest root is A's (a refine
    for k, m in enumerate((A, ~A)):                                    # leaves texels of its mask without A's strands)
        own[k][t[m, 0], t[m, 1]] = True
    side_a = region & (distance_transform_edt(~own[0]) <= distance_transform_edt(~own[1]))
    info = dict(n=len(P), flipped=0, bent=0, adopted=0, joins=[], lines=[], opts=o)
    if not A.any() or A.all():
        return P, info
    lines_b = find(*base)
    joins, lines = plan(base, root_uv, source, lines_a, lines_b, side_a, o["reach"], o["max_gap"])
    if not o["flip"]:
        joins, lines = [], [r for c in lines_a for r, _, _ in _cut(c, side_a)] + [r for c in lines_b for r, _, _ in _cut(c, ~side_a)]
    changed = np.zeros(len(P), bool)
    for j in joins:
        idx = np.flatnonzero(~A & j["zone"][t[:, 0], t[:, 1]])
        if len(idx):
            P[idx], n = flip(P, idx, root_uv, j, base, o["back"])
            info["flipped"] += n
            changed[idx] = True
    if o["smooth"]:
        D, has = dir_map(P, root_uv)
        D2, free = smooth(D, has, side_a, region, lines, o["band"])
        idx = np.flatnonzero(~A & free[t[:, 0], t[:, 1]])
        if len(idx):
            r, c = t[idx, 0], t[idx, 1]
            big = (D[r, c] * D2[r, c]).sum(1) < np.cos(np.radians(TURN))
            if big.any():
                P[idx[big]] = adopt(P, idx[big], root_uv, D2[r, c][big], o["back"])
            P[idx[~big]] = bend(P, idx[~big], root_uv, _capped(D[r, c], D2[r, c], o["cap"])[~big], o["back"])
            info.update(bent=int((~big).sum()), adopted=int(big.sum()))
            changed[idx] = True
    idx = np.flatnonzero(changed)
    if len(idx):
        P[idx] = headfix.push_out(P[idx])[0]
    info.update(joins=[dict(gap_cm=100 * j["gap"], zone=int(j["zone"].sum())) for j in joins], lines=lines, changed=changed,
                ms=round(1000 * (time.time() - t0)))
    log(f"parting repair: {len(joins)} joined (gaps {[round(100 * j['gap'], 1) for j in joins]} cm), "
        f"{info['flipped']} strands flipped, {info['bent']} bent, {info['adopted']} adopted ({info['ms']} ms)")
    return P, info
