"""Seam-smoothed scalp flow -> per-strand weights of the latent blend (strokeapp.latent): field first, then the hair.

    1. field    each hair's flow on the scalp texture, before the cut (cells of CELL x CELL texels): per cell the mean of
                its strands' unit root directions (the first REACH of the strand, in the root texel's tangent plane,
                (row, col) components of fusion.scalp_maps' frame: neighboring cells share one chart, so the components
                can be smoothed directly)
    2. compose  the fused field F0 = per cell the field of the hair the fusion mask gives it (the other hair's where that
                one has no roots there)
    3. smooth   only a band of `band` cells on both sides of the seam is unknown, the rest is fixed (Dirichlet), one sparse
                solve per component (SMOOTHERS):
                  poisson  screened Poisson (Perez et al. 2003): the gradients of F0 within one hair are the guidance,
                           across the seam none -> the jump is spread over the band, each hair's own detail stays
                  laplace  the smoothest field (no guidance)
                both + lam * |v - F0|^2 where F0 has a value (lam = 0: pure Dirichlet problem)
                  direction  unit complex field z = exp(i theta) (Knoeppel et al. 2013), held at F0 by (d / band)^2
                           (free on the seam, held at the band's edge), relaxed to |z| = 1: large turns spread evenly
                  line     the same on z^2 (a line field: a parting and B running head on into A are the same value, not
                           cancelled), then the direction of every cell by one min cut (sign_cut): the parting is placed
                           short, with the hair leaving it at a right angle, never as a collision, only where a hair has
                           roots pointing that way. With a wide band (12-16) the growth line is straightened instead of
                           kept as each side's detail (Poisson's S-bend where two partings meet)
    4. weights  per strand rooted in the band, for hair h = 0, 1 (WEIGHTINGS), with X_h(g) the unit field of hair h
                at the strand's cell g and (projected, `topk` k > 0)
                  c_h(g) = beta_0 X_h(g) . V(g) + sum_i beta_i u_i D_h(g, g_i) . V(g_i)
                (V = the unit smoothed field, 0 where it has none)
                g_1..g_k = the k cells (other than g, and farther than `skip` cells, with a value of V) whose column the most
                strands of hair h rooted in g pass over (hair_algorithms.scalp.membership.strand_mask_grid_cpu on columns
                over this module's cells, `coverage`), u_i = that fraction of them (<= 1),
                D_h(g, g_i) = the mean direction these strands really have while they are over g_i: per strand the unit
                sum of its tangents at its points in g_i's column, in g_i's tangent plane (`passing`; |D| <= 1: short
                where the strands disagree or run along the column's normal). A long strand that is aligned at the root
                but crosses the field further down gets a lower weight. via = "root": X_h(g) in place of D_h(g, g_i), the
                method before (a root direction against a distant cell's field, in another chart; for comparison). betas (`betas`): beta_0 = 1, beta_i by
                beta_kind = const (beta), arith (beta - (i-1) step) or geom (beta step^(i-1)), always beta_0 > beta_i
                (so beta_0 > beta_i u_i). k = 0: c_h = cos(X_h(g), V(g)), the method before.
                  relu     w_h = max(c_h, 0)                        (the method asked for; the default)
                  softmax  w_h = exp(c_h / tau)                     (never 0: also where both point away)
                  hard     w_h = 1 for the larger c_h, else 0        (a strand takes one hair's latent, no average)
                mask gain (gain, default GAIN): the hair the fusion mask gives the root texel gets G = gain, the other
                1; relu / softmax: w_h *= G_h, hard: argmax of max(c_h, 0) * G_h. So under the mask its own hair wins
                whenever it points the same way as the smoothed field (c > 0), and the other hair only takes over where
                the mask's hair points away; gain = 1: the method without the mask (for comparison)
                Gaussian mask on (sigma): w_0 *= 1 - M, w_1 *= M (M: latent.soft_mask at the root texel)
                The latent is then (w_0 z_0 + w_1 z_1) / (w_0 + w_1) (latent.blend); a strand with w_0 + w_1 = 0, or
                outside the band, keeps its own latent (is not changed).

    W, info, maps = weights(side, root_uv, heads, mask, region, m1=None, mode="relu", band=16, guide="line", gain=GAIN)

Not the research's flow (strokeapp.flow: tangents of all strands passing over a ScalpGrid cell): here only the strands
rooted in a cell, on the app's 256 texture, so that the weights refer to the latents of exactly those strands.
Opposite directions across the seam average to ~0 in the band: there the weights are undefined and the strands are
kept with poisson / laplace (guides direction / line solve on unit complex fields instead).
"""
from __future__ import annotations

import time

import numpy as np

RES = 256
CELL = 4                         # texels per cell side -> 64 x 64 cells
REACH = 0.03                     # m: a strand's direction = its root -> the point this far along it
MIN_LEN = 0.1                    # cells whose mean direction is shorter than this (strands disagree / stand up): no value
LAM = 0.05                       # screening (the data term's weight)
TAU = 0.25                       # softmax temperature
GAIN = 10.0                      # weight factor of the hair the mask gives the root texel (1 = the mask is not used)
TOPK = 4                         # projected cells per root cell in the weight's target (0 = the root cell only)
BETA = 0.3                       # beta_1 (all of them with beta_kind "const")
PER_CELL = 64                    # strands per root cell (random, fixed seed) that the coverage is measured on
MODES = ("relu", "softmax", "hard")
VIAS = ("tangent", "root")
GUIDES = ("poisson", "laplace", "direction", "line")
ANCHOR = 1.0                     # direction / line: the hold on the old direction at the band's edge (0 on the seam)
ITERS = 4                        # direction / line: rounds of the unit-length relaxation
CUT = 1.0                        # line: weight of a parting's length against the data (sign_cut)
ANISO = 0.3                      # line: a parting with the hair leaving it at a right angle costs this share
CRASH = 3.0                      # line: extra cost of a cut where the hair runs into it from both sides
ETA = 2.0                        # line: cost of a direction no hair has roots for at the cell
BETA_KINDS = ("const", "arith", "geom")
DEFAULTS = dict(mode="relu", band=16, guide="line", lam=LAM, anchor=ANCHOR, cut=CUT, tau=TAU, reach=REACH, cell=CELL, gain=GAIN,
                topk=TOPK, beta0=1.0, beta=BETA, beta_kind="const", beta_step=None, skip=0, per_cell=PER_CELL, via="tangent")


def opts(o):
    """o (dict, may be partial) -> the full options, checked"""
    o = dict(DEFAULTS, **{k: v for k, v in (o or {}).items() if v is not None})
    if o["mode"] not in MODES:
        raise ValueError(f"flow mode: one of {MODES}")
    if o["guide"] not in GUIDES:
        raise ValueError(f"flow guide: one of {GUIDES}")
    o["band"], o["cell"], o["gain"] = int(o["band"]), int(o["cell"]), float(o["gain"])
    if not 1 <= o["gain"] <= 1000:
        raise ValueError("flow: gain 1..1000")
    if not 1 <= o["band"] <= 32 or RES % o["cell"]:
        raise ValueError("flow: band 1..32 cells, cell a divisor of 256")
    o["anchor"], o["cut"] = float(o["anchor"]), float(o["cut"])
    if o["anchor"] < 0 or o["cut"] < 0:
        raise ValueError("flow: anchor, cut >= 0")
    o["topk"], o["skip"], o["per_cell"] = int(o["topk"]), int(o["skip"]), int(o["per_cell"])
    if not 0 <= o["topk"] <= 32 or not 0 <= o["skip"] <= 8 or o["per_cell"] < 1:
        raise ValueError("flow: topk 0..32, skip 0..8 cells, per_cell >= 1")
    if o["beta_kind"] not in BETA_KINDS:
        raise ValueError(f"flow beta_kind: one of {BETA_KINDS}")
    if o["via"] not in VIAS:
        raise ValueError(f"flow via: one of {VIAS}")
    betas(o)
    return o


def betas(o):
    """(topk + 1,) beta_0, beta_1, ..., beta_k; raises unless beta_0 > beta_i >= 0 (then beta_0 > beta_i u_i, u_i <= 1)"""
    k, b, kind = int(o["topk"]), float(o["beta"]), o["beta_kind"]
    i = np.arange(k, dtype=np.float64)
    step = o.get("beta_step")
    if kind == "const":
        bi = np.full(k, b)
    elif kind == "arith":
        bi = b - i * float(0.0 if step is None else step)
    else:
        bi = b * float(1.0 if step is None else step) ** i
    B = np.concatenate([[float(o["beta0"])], bi])
    if k and not (B[1:].min() >= 0 and B[0] > B[1:].max()):
        raise ValueError(f"flow betas: need beta_0 > beta_i >= 0, got {np.round(B, 4).tolist()}")
    return B


def reach_texels(o):
    """how far from the seam (texels) the blend may change strands"""
    o = opts(o)
    return (o["band"] + 1) * o["cell"]


# ---------------------------------------------------------------- 1. field
def strand_dirs(P, root_uv, reach=REACH):
    """(N, 2) the (row, col) direction of each strand's first `reach` in its root texel's tangent plane (not unit:
    0 for a strand standing straight up) and (N, 2) its root texel"""
    from strokeapp import fusion
    S = fusion.scalp_maps(RES)
    P = np.asarray(P, np.float64)
    seg = np.linalg.norm(np.diff(P, axis=1), axis=-1)
    cum = np.cumsum(seg, 1)
    j = np.where((cum >= reach).any(1), (cum >= reach).argmax(1) + 1, P.shape[1] - 1)
    d = P[np.arange(len(P)), j] - P[:, 0]
    t = np.clip(np.floor(np.asarray(root_uv) * RES).astype(np.int64), 0, RES - 1)
    loc = np.einsum("sji,sj->si", S["frame"][t[:, 0], t[:, 1]], d)          # (row, col, normal) components
    v = loc[:, :2] / (np.linalg.norm(loc, axis=1, keepdims=True) + 1e-12)
    return v, t


def field(P, root_uv, reach=REACH, cell=CELL):
    """-> (G, G, 2) per cell the mean of its strands' unit tangent-plane directions, (G, G) its number of strands"""
    G = RES // cell
    if not len(P):
        return np.zeros((G, G, 2)), np.zeros((G, G), np.int64)
    v, t = strand_dirs(P, root_uv, reach)
    u = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-12)
    c = (t[:, 0] // cell) * G + t[:, 1] // cell
    n = np.bincount(c, minlength=G * G)
    F = np.stack([np.bincount(c, u[:, k], minlength=G * G) for k in range(2)], -1) / np.maximum(n, 1)[:, None]
    return F.reshape(G, G, 2), n.reshape(G, G)


def _cells(m, cell, how="mean"):
    G = RES // cell
    x = np.asarray(m, np.float64).reshape(G, cell, G, cell)
    return x.mean((1, 3)) if how == "mean" else x.max((1, 3))


# ---------------------------------------------------------------- 2. compose
def compose(fields, counts, mask, region, cell=CELL):
    """-> F0 (G, G, 2), side (G, G) int8 (which hair the mask gives the cell, -1 outside the hair), has (G, G) bool
    (F0 has a value: that hair's own, or the other's where it has no roots)"""
    dom = _cells(region, cell, "max") > 0
    side = np.where(dom, (_cells(mask, cell) >= 0.5).astype(np.int8), -1).astype(np.int8)
    ok = [(n > 0) & (np.linalg.norm(F, axis=-1) >= MIN_LEN) for F, n in zip(fields, counts)]
    F0, has = np.zeros_like(fields[0]), np.zeros(side.shape, bool)
    for h in (0, 1):
        own = (side == h) & ok[h]
        other = (side == h) & ~ok[h] & ok[1 - h]
        F0[own], F0[other] = fields[h][own], fields[1 - h][other]
        has |= own | other
    return F0, side, has


def seam_cells(side):
    """(G, G) bool: cells with a 4-neighbor of the other hair"""
    s = np.zeros(side.shape, bool)
    for ax in (0, 1):
        a, b = (side[:, :-1], side[:, 1:]) if ax else (side[:-1], side[1:])
        x = (a >= 0) & (b >= 0) & (a != b)
        if ax:
            s[:, :-1] |= x
            s[:, 1:] |= x
        else:
            s[:-1] |= x
            s[1:] |= x
    return s


def band_cells(side, band):
    """cells of the hair within `band` cells (Chebyshev) of the seam"""
    from scipy.ndimage import binary_dilation
    s = seam_cells(side)
    return binary_dilation(s, np.ones((3, 3), bool), iterations=max(band - 1, 0)) & (side >= 0) if s.any() else s


# ---------------------------------------------------------------- 3. smooth
def _edges(dom):
    """4-neighbor edges (i, j) (flat cell indices) with both cells in dom"""
    G = dom.shape[0]
    idx = np.arange(G * G).reshape(G, G)
    out = []
    for a, b in ((idx[:, :-1], idx[:, 1:]), (idx[:-1], idx[1:])):
        k = dom.ravel()[a.ravel()] & dom.ravel()[b.ravel()]
        out.append(np.stack([a.ravel()[k], b.ravel()[k]], 1))
    return np.concatenate(out)


def smooth(F0, side, has, unknown, guide="poisson", lam=LAM, dw=None, tgt=None):
    """minimize over the unknown cells  sum_edges |v_i - v_j - g_ij|^2 + lam sum_{has} |v_i - F0_i|^2, the other cells of the
    hair fixed at F0 (g_ij = F0_i - F0_j within one hair for poisson, else 0) -> F (G, G, 2).
    dw (G, G), tgt (G, G, 2): the data term sum dw_i |v_i - tgt_i|^2 instead (directional, as there)"""
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    G = side.shape[0]
    dom = side >= 0
    unk = (unknown | (dom & ~has)) & dom                       # cells without a value are always solved for
    F = F0.copy()
    if not unk.any():
        return F
    e = _edges(dom)
    fl, sd, hs = F0.reshape(-1, 2), side.ravel(), has.ravel()
    g = np.zeros((len(e), 2))
    if guide == "poisson":
        same = (sd[e[:, 0]] == sd[e[:, 1]]) & hs[e[:, 0]] & hs[e[:, 1]]
        g[same] = fl[e[same, 0]] - fl[e[same, 1]]
    num = -np.ones(G * G, np.int64)
    ui = np.flatnonzero(unk.ravel())
    num[ui] = np.arange(len(ui))
    rows, cols, vals = [], [], []
    b = np.zeros((len(ui), 2))
    diag = np.full(len(ui), 1e-8)
    for (i, j), s in ((e.T, 1.0), (e[:, ::-1].T, -1.0)):          # each edge from both ends: (x_i - x_j) = s g
        k = num[i] >= 0
        ii, jj, gg = num[i[k]], j[k], s * g[k]
        np.add.at(diag, ii, 1.0)
        np.add.at(b, ii, gg)
        ju = num[jj] >= 0
        rows += [ii[ju]]
        cols += [num[jj[ju]]]
        vals += [-np.ones(int(ju.sum()))]
        np.add.at(b, ii[~ju], fl[jj[~ju]])                          # fixed neighbor
    if dw is None:
        d, tg = hs[ui] * lam, fl[ui]
    else:
        d, tg = dw.ravel()[ui], tgt.reshape(-1, 2)[ui]
    diag += d
    b += d[:, None] * tg
    A = sp.csr_matrix((np.concatenate(vals + [diag]), (np.concatenate(rows + [np.arange(len(ui))]),
                                                        np.concatenate(cols + [np.arange(len(ui))]))), shape=(len(ui),) * 2)
    X = spsolve(A.tocsc(), b)
    F.reshape(-1, 2)[ui] = X
    return F


def _unit(v, eps=1e-12):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + eps)


def seam_dist(side):
    """(G, G) distance in cells to the nearest seam cell (inf: no seam)"""
    from scipy.ndimage import distance_transform_edt
    s = seam_cells(side)
    return distance_transform_edt(~s) if s.any() else np.full(side.shape, np.inf)


def direction(F0, side, has, unknown, n=2, anchor=ANCHOR, iters=ITERS):
    """the smoothest unit n-direction field over the unknown cells (Knoeppel et al. 2013, the field as complex
    z = exp(i n theta): n = 1 a vector field, n = 2 a line field, in which opposite directions -- a parting, or the false
    growth line where B meets A head on -- are the same value and do not cancel), the other cells fixed at F0^n:
        minimize  sum_edges |z_i - z_j|^2 + sum_i a_i |z_i - z0_i|^2 + mu sum_i |z_i - u_i|^2
    a_i = anchor * (d_i / band)^2 (d_i = distance to the seam: free on the seam, held more and more toward the band's
    edge, so the band's edge has no kink and the change can be large near the seam), u_i = the previous solution
    normalized (`iters` rounds, mu = 1: a relaxation of |z_i| = 1, so a large turn is spread evenly instead of along the
    chord). -> (G, G, 2) unit field (for n = 2 one of its two directions, see sign_cut), |z| (G, G)"""
    dom = side >= 0
    unk = (unknown | (dom & ~has)) & dom
    U = _unit(F0)
    z0 = (U[..., 0] + 1j * U[..., 1]) ** n * has
    Z0 = np.stack([z0.real, z0.imag], -1)
    d = seam_dist(side)
    band = max(float(d[unknown].max()) if unknown.any() else 1.0, 1.0)
    a = anchor * np.clip(d / band, 0, 1) ** 2 * has
    Z = smooth(Z0, side, has, unk, "laplace", dw=a, tgt=Z0)
    for _ in range(iters):
        T = (a[..., None] * Z0 + _unit(Z)) / (a + 1)[..., None]
        Z = smooth(Z0, side, has, unk, "laplace", dw=a + 1, tgt=T)
    m = np.linalg.norm(Z, axis=-1)
    th = np.arctan2(Z[..., 1], Z[..., 0]) / n
    R = np.stack([np.cos(th), np.sin(th)], -1)
    R[~unk] = U[~unk]
    return R, np.where(unk, m, 1.0)


# 8-neighbor offsets with their cut weights (Boykov & Kolmogorov 2003: d_phi / (2 |e|), d_phi = pi / 4): a cut's cost
# approximates the parting's Euclidean length instead of its L1 length (no staircase preferred over a diagonal)
_NB8 = [((0, 1), np.pi / 8), ((1, 0), np.pi / 8), ((1, 1), np.pi / (8 * np.sqrt(2))), ((1, -1), np.pi / (8 * np.sqrt(2)))]


def sign_cut(R, F0, side, has, unknown, fields, counts, cut=CUT, aniso=ANISO, crash=CRASH, eta=ETA):
    """the direction (+R or -R) of every unknown cell of a line field R: a binary labeling by one min cut
    (scipy maximum_flow), i.e. where the partings go. Energy:
      data      kappa_i max(0, -s_i R_i . F0_i)   (kappa = (d / band)^2: the old direction counts toward the band's edge,
                                                    not on the seam -- there the parting is free to move)
              + eta [no hair has roots at the cell pointing that way]  (a strand there could not follow it)
      parting   cut * w_e * (aniso + (1 - aniso)(1 - p^2) + crash * max(0, converging))   per 8-neighbor edge whose two
                cells point opposite ways, p = R . e (e the edge's unit vector): a natural parting has the hair leaving it
                at a right angle (p = +-1: cheapest); hair running along the cut costs more; hair running INTO the cut
                from both sides (a collision, the false growth line) costs `crash` more
    The cells outside `unknown` keep F0's direction. -> (G, G) +1 / -1 (relative to R), info"""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import breadth_first_order, connected_components, maximum_flow
    G = side.shape[0]
    dom = side >= 0
    unk = (unknown | (dom & ~has)) & dom
    N = G * G
    R = R.reshape(N, 2).copy()
    e = _edges(dom)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (N, N)).tocsr()
    A = A + A.T
    nc, lab = connected_components(A, directed=False)               # roots made consistent along a BFS tree
    for c in range(nc):
        cells = np.flatnonzero(lab == c)
        if len(cells) < 2 or not dom.ravel()[cells[0]]:
            continue
        start = cells[np.argmax(~unk.ravel()[cells])]                 # a fixed cell if any
        order, pred = breadth_first_order(A, start, directed=False)
        for j in order[1:]:
            if (R[j] * R[pred[j]]).sum() < 0:
                R[j] = -R[j]
    U = _unit(F0.reshape(N, 2))
    score = (R * U).sum(1) * has.ravel()                              # + = R agrees with the composed field
    d = seam_dist(side).ravel()
    band = max(float(d[unknown.ravel()].max()) if unknown.any() else 1.0, 1.0)
    kappa = np.clip(d / band, 0, 1) ** 2
    plus, minus = np.zeros(N, bool), np.zeros(N, bool)
    for F, nh in zip(fields, counts):
        ok = (nh.ravel() > 0) & (np.linalg.norm(F.reshape(N, 2), axis=1) >= MIN_LEN)
        q = (_unit(F.reshape(N, 2)) * R).sum(1)
        plus |= ok & (q > 0)
        minus |= ok & (q < 0)
    c_plus = kappa * np.maximum(-score, 0) + eta * ~plus              # cost of s = +1
    c_minus = kappa * np.maximum(score, 0) + eta * ~minus
    BIG = 1e4
    fixed = dom.ravel() & ~unk.ravel()
    fs = np.where(score >= 0, 1, -1)
    c_plus = np.where(fixed, np.where(fs < 0, BIG, 0.0), c_plus)
    c_minus = np.where(fixed, np.where(fs > 0, BIG, 0.0), c_minus)
    idx = np.arange(N).reshape(G, G)
    rows, cols, caps = [], [], []
    n_edges = 0
    for (dr, dc), w in _NB8:
        r0, r1 = max(0, -dr), G - max(0, dr)
        c0, c1 = max(0, -dc), G - max(0, dc)
        i = idx[r0:r1, c0:c1].ravel()
        j = idx[r0 + dr:r1 + dr, c0 + dc:c1 + dc].ravel()
        k = dom.ravel()[i] & dom.ravel()[j] & (unk.ravel()[i] | unk.ravel()[j])
        i, j = i[k], j[k]
        rr = (R[i] * R[j]).sum(1)
        ok = rr > 0                                                   # frustrated edges (around a singularity): left out
        i, j, rr = i[ok], j[ok], rr[ok]
        ev = np.array([dr, dc], float) / np.hypot(dr, dc)
        p = (_unit(R[i] + R[j]) * ev).sum(1)                          # + : R runs from i toward j
        base = cut * w * rr * (aniso + (1 - aniso) * (1 - p ** 2))
        # (s_i, s_j) = (+, -): directions R_i, -R_j: they run INTO each other across the edge when p > 0 (collision)
        rows += [i, j]
        cols += [j, i]
        caps += [base + cut * w * rr * crash * np.maximum(p, 0), base + cut * w * rr * crash * np.maximum(-p, 0)]
        n_edges += len(i)
    S, T = N, N + 1
    nodes = np.flatnonzero(dom.ravel())
    rows += [nodes, np.full(len(nodes), S)]
    cols += [np.full(len(nodes), T), nodes]
    caps += [c_plus[nodes], c_minus[nodes]]                           # i -> T cut when i is +; S -> i cut when i is -
    cap = np.round(np.concatenate(caps) * 1000).astype(np.int64)
    C = sp.coo_matrix((np.minimum(cap, 2 ** 30).astype(np.int32), (np.concatenate(rows), np.concatenate(cols))),
                      (N + 2, N + 2)).tocsr()
    C.sum_duplicates()
    flow = maximum_flow(C, S, T).flow
    Cf = (C - flow).tocsr()
    Cf.data[Cf.data < 0] = 0
    Cf.eliminate_zeros()
    reach = breadth_first_order(Cf, S, directed=True, return_predecessors=False)
    s = -np.ones(N, np.int8)
    s[reach[reach < N]] = 1
    out = np.where(dom.ravel(), s, 0).reshape(G, G)
    flipped = unk & (score.reshape(G, G) * out < 0) & has
    return (R * out.reshape(N, 1)).reshape(G, G, 2), dict(flipped=int(flipped.sum()), edges=n_edges)


def smooth_direction(F0, side, has, unknown, o, fields=None, counts=None, n=2):
    """direction() then, for a line field, sign_cut() -> F (G, G, 2), info"""
    R, m = direction(F0, side, has, unknown, n, o["anchor"])
    info = dict(n=n, singular=int(((m < 0.3) & unknown).sum()))
    if n == 2:
        R, ci = sign_cut(R, F0, side, has, unknown, fields, counts, o["cut"])
        info.update(ci)
    dom = side >= 0
    unk = (unknown | (dom & ~has)) & dom
    F = np.where(unk[..., None], R * (m >= 0.1)[..., None], F0)
    return F, info


SMOOTHERS = dict(poisson=lambda F0, side, has, unk, o, **k: (smooth(F0, side, has, unk, "poisson", o["lam"]), {}),
                 laplace=lambda F0, side, has, unk, o, **k: (smooth(F0, side, has, unk, "laplace", o["lam"]), {}),
                 direction=lambda F0, side, has, unk, o, **k: smooth_direction(F0, side, has, unk, o, n=1, **k),
                 line=lambda F0, side, has, unk, o, **k: smooth_direction(F0, side, has, unk, o, n=2, **k))


def seam_angle(F, side, ok=None):
    """mean angle (deg) between the unit directions of 4-neighbor cells of different hairs (None: no such pair)"""
    ok = (np.linalg.norm(F, axis=-1) >= 1e-6) if ok is None else ok
    u = F / (np.linalg.norm(F, axis=-1, keepdims=True) + 1e-12)
    out = []
    for a, b, sa, sb, oa, ob in ((u[:, :-1], u[:, 1:], side[:, :-1], side[:, 1:], ok[:, :-1], ok[:, 1:]),
                                 (u[:-1], u[1:], side[:-1], side[1:], ok[:-1], ok[1:])):
        k = (sa >= 0) & (sb >= 0) & (sa != sb) & oa & ob
        out.append(np.degrees(np.arccos(np.clip((a[k] * b[k]).sum(-1), -1, 1))))
    x = np.concatenate(out)
    return float(x.mean()) if len(x) else None


# ---------------------------------------------------------------- 4. weights
_COLS = {}


def columns(cell=CELL):
    """the hair_algorithms column grid over this module's (G, G) cells (row, col of the scalp texture): per cell the
    scalp point, frame and normal at its center texel (fusion.scalp_maps); half_size = half the median distance of
    4-neighbor cell centers. Duck-types the update_contour.ScalpGrid fields strand_mask_grid_cpu reads."""
    if cell not in _COLS:
        from types import SimpleNamespace
        from strokeapp import fusion
        S = fusion.scalp_maps(RES)
        c = np.arange(RES // cell) * cell + cell // 2
        pos, fr, val = S["pos"][np.ix_(c, c)], S["frame"][np.ix_(c, c)], S["valid"][np.ix_(c, c)]
        d = [np.linalg.norm(np.diff(pos, axis=a), axis=-1)[(np.diff(val.astype(int), axis=a) == 0) &
                                                            np.delete(val, 0, axis=a)] for a in (0, 1)]
        _COLS[cell] = SimpleNamespace(n=len(c), grid_pos=pos, grid_t1=fr[..., 0], grid_t2=fr[..., 1],
                                      grid_normal=fr[..., 2], grid_valid=val, half_size=float(np.median(np.concatenate(d))) / 2)
    return _COLS[cell]


_NB = None


def _numba():
    import numba

    @numba.njit(cache=True, nogil=True)
    def passing(pos, strand, cell, o, B, hs, hmin, hmax, out):
        """out[i] = the (t1, t2) components of the unit mean tangent of strand[i] over its points in cell[i]'s column
        (the points strand_mask_grid_cpu counts); B (C, 3, 3) rows = t1, t2, normal"""
        K = pos.shape[1]
        for i in range(len(strand)):
            s, q, b = strand[i], o[cell[i]], B[cell[i]]
            T0, T1, T2 = 0.0, 0.0, 0.0
            for p in range(K):
                d0, d1, d2 = pos[s, p, 0] - q[0], pos[s, p, 1] - q[1], pos[s, p, 2] - q[2]
                h = d0 * b[2, 0] + d1 * b[2, 1] + d2 * b[2, 2]
                if (h < hmin or h > hmax or abs(d0 * b[0, 0] + d1 * b[0, 1] + d2 * b[0, 2]) > hs
                        or abs(d0 * b[1, 0] + d1 * b[1, 1] + d2 * b[1, 2]) > hs):
                    continue
                e, j = min(p + 1, K - 1), max(p - 1, 0)
                d0, d1, d2 = pos[s, e, 0] - pos[s, j, 0], pos[s, e, 1] - pos[s, j, 1], pos[s, e, 2] - pos[s, j, 2]
                m = np.sqrt(d0 * d0 + d1 * d1 + d2 * d2) + 1e-12
                T0 += d0 / m
                T1 += d1 / m
                T2 += d2 / m
            m = np.sqrt(T0 * T0 + T1 * T1 + T2 * T2) + 1e-12
            out[i, 0] = (T0 * b[0, 0] + T1 * b[0, 1] + T2 * b[0, 2]) / m
            out[i, 1] = (T0 * b[1, 0] + T1 * b[1, 1] + T2 * b[1, 2]) / m
    return passing


def passing(P, strand, cell, cols):
    """(n, 2) the direction of strand[i] of P while it is over cell[i] (flat id), as (row, col) components in that cell's
    tangent plane: the unit sum of its tangents at its points in the column, projected"""
    global _NB
    from hair_algorithms.update_contour.grid import H_MAX, H_MIN
    if _NB is None:
        _NB = _numba()
    B = np.stack([cols.grid_t1, cols.grid_t2, cols.grid_normal], -2).reshape(-1, 3, 3)
    out = np.zeros((len(strand), 2))
    _NB(np.ascontiguousarray(P, np.float32), np.asarray(strand, np.int64), np.asarray(cell, np.int64),
        np.ascontiguousarray(cols.grid_pos.reshape(-1, 3), np.float64), np.ascontiguousarray(B, np.float64),
        float(cols.half_size), float(H_MIN), float(H_MAX), out)
    return out


def coverage(P, root_uv, need, cols, k, skip=0, target=None, per_cell=PER_CELL, seed=0):
    """for the root cells `need` (G, G) bool of one hair: the k cells whose columns the most of its strands rooted there
    pass over -> top (G*G, k) int cell ids (-1: none), u (G*G, k) the fraction of the cell's (sampled) strands,
    D (G*G, k, 2) the mean direction (`passing`) of those that pass, in the passed cell's (row, col) chart.
    Candidates: the cells in `target` (default all valid columns) farther than `skip` cells (Chebyshev) from the root cell."""
    from scipy import sparse
    from hair_algorithms.scalp.membership import strand_mask_grid_cpu
    G = need.shape[0]
    top, u, D = -np.ones((G * G, k), np.int64), np.zeros((G * G, k)), np.zeros((G * G, k, 2))
    if not k or not len(P):
        return top, u, D
    t = np.clip(np.floor(np.asarray(root_uv) * RES).astype(np.int64), 0, RES - 1) // (RES // G)
    c = t[:, 0] * G + t[:, 1]
    idx = np.flatnonzero(need.ravel()[c])
    if not len(idx):
        return top, u, D
    rng = np.random.default_rng(seed)
    idx = idx[rng.permutation(len(idx))]
    idx = idx[np.argsort(c[idx], kind="stable")]
    cc = c[idx]
    first = np.r_[0, np.flatnonzero(np.diff(cc)) + 1]
    rank = np.arange(len(cc)) - np.repeat(first, np.diff(np.r_[first, len(cc)]))
    idx, cc = idx[rank < per_cell], cc[rank < per_cell]
    grid = cols
    if target is not None:
        from types import SimpleNamespace
        grid = SimpleNamespace(**vars(cols))
        grid.grid_valid = cols.grid_valid & target
    Q = np.ascontiguousarray(np.asarray(P)[idx], np.float32)
    M = sparse.csr_matrix(strand_mask_grid_cpu(grid, Q).reshape(G * G, -1))
    R = sparse.csr_matrix((np.ones(len(idx)), (cc, np.arange(len(idx)))), shape=(G * G, len(idx)))
    N = (R @ M.T.astype(np.float64)).tocsr()                          # root cell x column: strands passing over
    n = np.bincount(cc, minlength=G * G)
    for g in np.flatnonzero(n):
        lo, hi = N.indptr[g], N.indptr[g + 1]
        col, val = N.indices[lo:hi], N.data[lo:hi]
        far = np.maximum(np.abs(col // G - g // G), np.abs(col % G - g % G)) > skip
        col, val = col[far], val[far]
        if not len(col):
            continue
        o = np.argsort(-val, kind="stable")[:k]
        top[g, :len(o)], u[g, :len(o)] = col[o], val[o] / n[g]
    A = sparse.csr_matrix(M.T)                                         # strand x column
    A.sort_indices()
    key = np.repeat(np.arange(len(idx)), np.diff(A.indptr)) * (G * G) + A.indices         # sorted: strand, then column
    s, i = np.nonzero(top[cc] >= 0)                                    # every (strand, slot) of its root cell ...
    g = top[cc[s], i]
    q = s * (G * G) + g
    j = np.minimum(np.searchsorted(key, q), len(key) - 1)
    hit = key[j] == q if len(key) else np.zeros(0, bool)               # ... that it passes over
    s, i, g = s[hit], i[hit], g[hit]
    d, slot = passing(Q, s, g, cols), cc[s] * k + i
    m = np.bincount(slot, minlength=G * G * k)
    D = np.stack([np.bincount(slot, d[:, a], minlength=G * G * k) for a in (0, 1)], -1) / np.maximum(m, 1)[:, None]
    D = D.reshape(G * G, k, 2)
    return top, u, D


def _w(c, defined, G, mode, tau):
    """c (N, 2) cosines to the smoothed field of hair 0, 1; defined (N, 2); G (N, 2) the mask gain -> (N, 2) weights"""
    if mode == "relu":
        w = np.maximum(c, 0) * G
    elif mode == "softmax":
        w = np.exp((c - 1) / tau) * G
    else:
        s = np.where(defined, np.maximum(c, 0) * G, -1.0)
        w = np.zeros_like(c)
        k = s.max(1) > 0
        w[np.flatnonzero(k), s[k].argmax(1)] = 1
    return np.where(defined, w, 0.0)


WEIGHTINGS = {m: (lambda m: lambda c, d, G, o: _w(c, d, G, m, o["tau"]))(m) for m in MODES}


def weights(side, root_uv, heads, mask, region, m1=None, log=print, **o):
    """side (N,) bool: the strand's hair is heads[1] (mask 1's); heads [(positions, root_uv)] of both hairs before the cut;
    m1 (N,) the Gaussian mask at the roots, None = off -> W (N, 2) float64: the weights of hair 0, 1 (both 0: the strand
    is kept), info (scalars) and the maps (F0, F, side, band, fields) for display"""
    t0 = time.time()
    o = opts(o)
    cell = o["cell"]
    side = np.asarray(side, bool)
    fc = [field(np.asarray(P), uv, o["reach"], cell) for P, uv in heads]
    fields, counts = [f for f, _ in fc], [n for _, n in fc]
    F0, cs, has = compose(fields, counts, mask, region, cell)
    band = band_cells(cs, o["band"])
    F, sinfo = SMOOTHERS[o["guide"]](F0, cs, has, band, o, fields=fields, counts=counts)
    t = np.clip(np.floor(np.asarray(root_uv) * RES).astype(np.int64), 0, RES - 1) // cell
    inb = band[t[:, 0], t[:, 1]]
    fs = F[t[:, 0], t[:, 1]]
    nf = np.linalg.norm(fs, axis=1)
    ok = inb & (nf >= MIN_LEN * 0.5)
    B, k = betas(o), o["topk"]
    nF = np.linalg.norm(F, axis=-1)
    hasV = (cs >= 0) & (nF >= MIN_LEN * 0.5)
    V = np.where(hasV[..., None], F / (nF[..., None] + 1e-12), 0.0).reshape(-1, 2)       # unit smoothed field
    c, defined = np.zeros((len(side), 2)), np.zeros((len(side), 2), bool)
    cg = t[:, 0] * band.shape[0] + t[:, 1]
    proj = dict(k=k, betas=np.round(B, 4).tolist(), skip=o["skip"], via=o["via"], u=[], dist=[], cos=[], ms=0)
    for h in (0, 1):
        v = fields[h][t[:, 0], t[:, 1]]
        nv = np.linalg.norm(v, axis=1)
        defined[:, h] = ok & (counts[h][t[:, 0], t[:, 1]] > 0) & (nv >= MIN_LEN)
        T, E = B[0] * V, None                                       # (G*G, 2) target per root cell; (G*G,) the passed cells' term
        if k:
            t1 = time.time()
            Ph, uvh = heads[h]
            top, u, D = coverage(np.asarray(Ph), uvh, band & (counts[h] > 0), columns(cell), k, o["skip"], hasV,
                                 o["per_cell"])
            Vi = np.where(top[..., None] >= 0, V[np.maximum(top, 0)], 0.0)              # (G*G, k, 2)
            if o["via"] == "root":
                T = T + ((B[1:] * u)[..., None] * Vi).sum(1)
            else:
                E = (B[1:] * u * (D * Vi).sum(-1)).sum(1)
            got = (top >= 0) & band.ravel()[:, None] & (counts[h].ravel() > 0)[:, None]
            nG = band.shape[0]
            g = np.broadcast_to(np.arange(nG * nG)[:, None], top.shape)
            proj["u"].append(round(float(u[got].mean()), 3) if got.any() else 0.0)
            proj["dist"].append(round(float(np.maximum(np.abs(top[got] // nG - g[got] // nG),
                                                       np.abs(top[got] % nG - g[got] % nG)).mean()), 2)
                                if got.any() else 0.0)
            proj["ms"] += round(1000 * (time.time() - t1))
            if got.any():
                proj["cos"].append(round(float((D * Vi).sum(-1)[got].mean()), 3))
        c[:, h] = (v * T[cg]).sum(1) / (nv + 1e-12)
        if E is not None:
            c[:, h] += E[cg]
    tt = np.clip(np.floor(np.asarray(root_uv) * RES).astype(np.int64), 0, RES - 1)
    under = np.asarray(mask, bool)[tt[:, 0], tt[:, 1]].astype(int)           # the hair the mask gives the root texel
    G = np.ones((len(side), 2))
    G[np.arange(len(G)), under] = o["gain"]
    W = WEIGHTINGS[o["mode"]](c, defined, G, o)
    if m1 is not None:
        W[:, 0] *= 1 - m1
        W[:, 1] *= m1
    own = W[np.arange(len(W)), side.astype(int)]
    other = W[np.arange(len(W)), (~side).astype(int)]
    ch = other > 0
    tot = np.maximum(own + other, 1e-12)
    sa = seam_angle(F0, cs, has)
    info = dict(mode=o["mode"], guide=o["guide"], band=o["band"], cell=cell, lam=o["lam"], gain=o["gain"],
                band_cells=int(band.sum()), seam_cells=int(seam_cells(cs).sum()),
                seam_angle=[sa, seam_angle(F, cs, has | band)],
                n_band=int(inb.sum()), n_undefined=int((inb & ~ok).sum()), proj=proj, smooth=sinfo,
                other_share=float((other[ch] / tot[ch]).mean()) if ch.any() else 0.0,
                ms_field=round(1000 * (time.time() - t0)))
    log(f"seam flow: {o['guide']} band {o['band']} cells ({info['band_cells']} cells), seam angle "
        f"{_deg(info['seam_angle'][0])} -> {_deg(info['seam_angle'][1])}, {info['n_band']} strands in the band, "
        f"{int(ch.sum())} take the other hair (mean share {info['other_share']:.2f}, {o['mode']}, mask gain {o['gain']:g})"
        + (f", projected top-{k} ({o['via']}) betas {proj['betas'][1:]} (mean u {proj['u']}, mean distance {proj['dist']} cells, "
           f"{proj['ms']} ms)" if k else ""))
    return W, info, dict(F0=F0, F=F, side=cs, band=band, fields=fields, counts=counts)


def azimuths(fm, side, root_uv):
    """fm = weights()' maps -> per strand the azimuths (row -> col direction) at its root cell of the smoothed field, of its
    own hair's and of the other hair's field, and (N, 2) bool: smoothed field and the own / the other hair's field known, in the band"""
    side, G = np.asarray(side, bool).astype(int), fm["band"].shape[0]
    t = np.clip(np.floor(np.asarray(root_uv) * G).astype(np.int64), 0, G - 1)
    at = lambda M: M[t[:, 0], t[:, 1]]  # noqa: E731
    F, X, n = at(fm["F"]), np.stack([at(f) for f in fm["fields"]], 1), np.stack([at(c) for c in fm["counts"]], 1)
    i = np.arange(len(side))
    ok = (at(fm["band"]) & (np.linalg.norm(F, axis=1) >= MIN_LEN * 0.5))[:, None] & (n > 0) & (np.linalg.norm(X, axis=-1) >= MIN_LEN)
    ang = lambda v: np.arctan2(v[:, 1], v[:, 0])  # noqa: E731
    return ang(F), ang(X[i, side]), ang(X[i, 1 - side]), np.stack([ok[i, side], ok[i, 1 - side]], 1)


def field_images(fm, cols, cell=12):
    """fm = weights()' maps (F0, F, side, band) + hair (side h -> source index of cols), cols [(r, g, b)] per source
    -> (before, after) uint8 RGB (G cell)^2 images, row 0 = forehead (the scalp texture's rows): an arrow per cell (root ->
    tip, length = |field|: 1 = the cell's strands agree), in its hair's color; after: the smoothed band's cells on gray,
    their arrows white; white lines = the seam (the mask's A / B boundary), gray = the hair's outline"""
    import cv2
    side, band = np.asarray(fm["side"]), np.asarray(fm["band"], bool)
    G = side.shape[0]
    S = G * cell
    up = lambda a: cv2.resize(np.ascontiguousarray(a, np.uint8), (S, S), interpolation=cv2.INTER_NEAREST)  # noqa: E731
    hull, _ = cv2.findContours(up(side >= 0), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    hair = fm.get("hair", (0, 1))
    pal = {h: tuple(int(v) for v in cols[hair[h]]) for h in (0, 1)}
    q = lambda x: int(round(x * 16))  # noqa: E731       (sub-pixel coordinates: shift = 4)
    out = []
    for k in ("F0", "F"):
        im = np.zeros((S, S, 3), np.uint8)
        if k == "F":
            im[up(band) > 0] = (48, 48, 56)
        V = np.asarray(fm[k], np.float64)
        for i, c in np.argwhere(side >= 0):
            y, x = V[i, c]                                  # (row, col) components
            if np.hypot(x, y) < 0.03:
                continue
            h = 0.45 * cell
            col = (255, 255, 255) if k == "F" and band[i, c] else pal[int(side[i, c])]
            cx, cy = (c + 0.5) * cell, (i + 0.5) * cell
            cv2.arrowedLine(im, (q(cx - h * x), q(cy - h * y)), (q(cx + h * x), q(cy + h * y)), col, 1, cv2.LINE_AA, 4, 0.35)
        cv2.drawContours(im, hull, -1, (90, 90, 96), 1, cv2.LINE_AA)
        a, b = side[:, :-1], side[:, 1:]
        for i, c in np.argwhere((a >= 0) & (b >= 0) & (a != b)):
            cv2.line(im, ((c + 1) * cell, i * cell), ((c + 1) * cell, (i + 1) * cell), (255, 255, 255), 2)
        a, b = side[:-1], side[1:]
        for i, c in np.argwhere((a >= 0) & (b >= 0) & (a != b)):
            cv2.line(im, (c * cell, (i + 1) * cell), ((c + 1) * cell, (i + 1) * cell), (255, 255, 255), 2)
        out.append(im)
    return tuple(out)


def _deg(x):
    return "-" if x is None else f"{x:.1f} deg"


def measure(P, source, root_uv, mask, region, cell=CELL, reach=REACH):
    """the angle across the seam of a fused hair's own root-direction field (all its strands, as one hair)"""
    F, n = field(P, root_uv, reach, cell)
    side = np.where(_cells(region, cell, "max") > 0, (_cells(mask, cell) >= 0.5).astype(np.int8), -1).astype(np.int8)
    return seam_angle(F, side, (n > 0) & (np.linalg.norm(F, axis=-1) >= MIN_LEN))
