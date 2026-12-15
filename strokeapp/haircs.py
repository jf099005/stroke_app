"""The baseline "base(haircs)": the hairstyle blending of HairCS (Lu et al., "HairCS: Reconstructing Strand-Based Hair from
Hair Cards", sec. 6.1; ../HairCS.pdf), written from the paper (its code is not public).

    target = the base hair, candidate = the hair that provides the region
    1. both hairs as guides + dense strands that each belong to one guide
    2. the scalp in eight semantic regions: K-means on the smoothed, left-right symmetric scalp normals, the clusters off
       the midline split into left / right by face-graph connected components; a guide is in the region of its root
    3. rules r_target <- r_candidate: the target's guides in r are removed, the candidate's guides in r imported
    4. orientation filter: an imported guide whose root tangent has cosine < TAU with that of its K_NN nearest
       target-side guides (on the scalp) is removed
    5. dense strands from the guides that are left, by the paper's own downstream stages (sec. 4.4 - 4.5: wrappers, their
       relaxation, synthesis, strand relaxation; strokeapp.haircs_synth). Every strand of the result is new, also
       outside the replaced regions. full=False ("base(haircs-cut)"): the shortcut described below

    reg, names = regions()                                   # (256, 256) int8 region of every scalp texel (-1 = no scalp)
    r = run(P_t, uv_t, P_c, uv_c, sel)                       # sel (256, 256) bool: the scalp to replace
    sel, info = rules(mask, hair_region)                     # a drawn mask -> whole semantic regions ("base(haircs-mask)"
                                                             # skips this: sel = the mask, the rest is the same)

What differs from the paper, and why:
- Its input is hair cards; here the hairs are dense strands already. Guides (its sec. 4.1-4.3) = N_GUIDE wisps per hair
  (strokeapp.wisps: root + PCA k-means), each guide = the strand closest to its wisp's mean; N_GUIDE is our choice (the
  paper: hundreds of cards with 1 or 3 guides each, + 200 extra).
- Its user names the regions; here they are read off the drawn mask: a region at least COVER covered is replaced (none
  that much covered: the one with most of the mask).
- "consistent with those of its k nearest neighbors": the paper gives no formula; here the cosine to their mean tangent.
- The dense roots: the paper scatters them uniformly; here they are the input strands' roots (target's outside the replaced
  region, candidate's inside), so that the hairlines and the strand count stay those of the inputs.
- full=False: dense strands are not rebuilt: a guide that is left
  keeps its own original strands. Only the scalp that lost its guides is grown again, from the nearest guide left (as its
  Voronoi wrappers would take that area over), by the rotation-minimizing transport of its eq. 16-18, each
  with the shape of a random strand of that guide's wisp (the guide's own shape for all makes flat slabs, which the paper's
  relaxation would break up). No wrapper relaxation, so wisps of the two hairs may intersect.
Nothing of this app's is added (no head repair: the strands through the head are only counted).
"""
from __future__ import annotations

import threading

import numpy as np

RES = 256
K_NN, TAU = 8, 0.7              # the paper's k and tau_ori
N_GUIDE = 500
COVER = 0.5
SAMPLES = 32                    # the paper's samples per guide: the root tangent is the first of its 31 segments
N_CLUSTER = 6                   # before the split: 4 on the midline + 2 pairs = 8 regions
SMOOTH = 10                     # smoothing sweeps of the vertex normals
HOLE = 0.002                    # m: a root farther than this from every strand left is uncovered
NAMES = ("frontal", "vertex", "parietal", "occipital", "left frontal", "right frontal", "left temporal", "right temporal")
NAMES_ZH = ("前額", "頭頂", "頂後", "枕部", "左前額", "右前額", "左顳", "右顳")
_REG = None
_LOCK = threading.Lock()


# ---------------------------------------------------------------- the semantic regions
def _kmeans(X, w, k, seed, iters=100):
    """weighted k-means++ / Lloyd -> (labels, inertia)"""
    rng = np.random.default_rng(seed)
    C = X[[rng.choice(len(X), p=w / w.sum())]]
    for _ in range(k - 1):
        d = ((X[:, None] - C[None]) ** 2).sum(-1).min(1) * w
        C = np.concatenate([C, X[[rng.choice(len(X), p=d / d.sum())]]])
    for _ in range(iters):
        j = ((X[:, None] - C[None]) ** 2).sum(-1).argmin(1)
        new = np.stack([np.average(X[j == i], axis=0, weights=w[j == i]) if (j == i).any() else C[i] for i in range(k)])
        if np.abs(new - C).max() < 1e-9:
            break
        C = new
    d = ((X[:, None] - C[None]) ** 2).sum(-1)
    return d.argmin(1), float((d.min(1) * w).sum())


def _components(lab, adj, area, min_frac=0.02):
    """the clusters' face-graph connected components; one smaller than min_frac of the scalp joins the neighbor it has
    most edges with -> (F,) component ids"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    lab = lab.copy()
    for _ in range(50):
        e = adj[lab[adj[:, 0]] == lab[adj[:, 1]]]
        comp = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(lab),) * 2), directed=False)[1]
        a = np.bincount(comp, area)
        small = [c for c in np.argsort(a) if a[c] < min_frac * area.sum()]
        for c in small:
            ij = np.concatenate([adj, adj[:, ::-1]])
            nb = lab[ij[(comp[ij[:, 0]] == c) & (comp[ij[:, 1]] != c), 1]]
            if len(nb):
                lab[comp == c] = np.bincount(nb).argmax()
                break
        else:
            return comp
    return comp


def face_regions():
    """(F,) region (index into NAMES) of every face of the DiffLocks scalp mesh (symmetric in x; +x = the person's left, y up,
    +z = front)"""
    from strokeapp import raster
    m = raster.scalp_mesh()
    V, F = m["verts"].astype(np.float64), m["faces"]
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])            # length = 2 x area
    area = np.linalg.norm(fn, axis=1) / 2
    cen = V[F].mean(1)
    if ((cen - V.mean(0)) * fn).sum() < 0:
        fn = -fn
    vn = np.zeros_like(V)
    for i in range(3):
        np.add.at(vn, F[:, i], fn)
    unit = lambda x: x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)     # noqa: E731
    vn = unit(vn)
    E = np.unique(np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0)
    for _ in range(SMOOTH):
        s = vn.copy()
        np.add.at(s, E[:, 0], vn[E[:, 1]])
        np.add.at(s, E[:, 1], vn[E[:, 0]])
        vn = unit(s)
    X = unit(vn[F].mean(1))
    X[:, 0] = np.abs(X[:, 0])                                                   # symmetric: left = right
    ed = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
    fi = np.tile(np.arange(len(F)), 3)
    o = np.lexsort(ed.T)
    same = (ed[o][1:] == ed[o][:-1]).all(1)
    adj = np.stack([fi[o][:-1][same], fi[o][1:][same]], 1)
    best = None
    for seed in range(60):                  # the best clustering that gives 4 regions on the midline and 2 pairs
        lab, inertia = _kmeans(X, area, N_CLUSTER, seed)
        if best is not None and inertia >= best[0] - 1e-12:
            continue
        comp = _components(lab, adj, area)
        a = np.bincount(comp, area)
        c = np.stack([np.bincount(comp, area * cen[:, i]) / a for i in range(3)], 1)
        mid = np.flatnonzero(np.abs(c[:, 0]) < 0.005)
        left, right = np.flatnonzero(c[:, 0] >= 0.005), np.flatnonzero(c[:, 0] <= -0.005)
        if len(mid) == 4 and len(left) == len(right) == 2:
            best = inertia, comp, c, mid, left, right
    if best is None:
        raise RuntimeError("HairCS regions: no clustering with 4 midline regions and 2 pairs")
    _, comp, c, mid, left, right = best
    # along the midline from the front over the top to the back (angle around the scalp's center), pairs front to back
    ang = np.arctan2(c[mid, 2] - cen[:, 2].mean(), c[mid, 1] - V[:, 1].min())
    order = list(mid[np.argsort(-ang)])
    for pair in zip(*(s[np.argsort(-c[s, 2])] for s in (left, right))):
        order += list(pair)
    out = np.empty(len(a := np.bincount(comp)), np.int64)
    out[np.array(order)] = np.arange(8)
    return out[comp]


def regions():
    """-> (256, 256) int8: the region (index into NAMES) of every texel of the scalp texture, -1 off the scalp; NAMES"""
    global _REG
    with _LOCK:
        if _REG is None:
            from scipy.ndimage import distance_transform_edt
            from strokeapp import fusion, raster
            m, fr = raster.scalp_mesh(), face_regions()
            reg = np.full((RES, RES), -1, np.int8)
            T = m["tex"] * RES - 0.5                                            # texel centers at integers
            for f, r in zip(m["faces"], fr):
                t = T[f]
                lo, hi = np.maximum(np.floor(t.min(0)), 0).astype(int), np.minimum(np.ceil(t.max(0)), RES - 1).astype(int)
                M = np.array([t[1] - t[0], t[2] - t[0]]).T
                if (hi < lo).any() or abs(np.linalg.det(M)) < 1e-12:
                    continue
                rr, cc = np.mgrid[lo[0]:hi[0] + 1, lo[1]:hi[1] + 1]
                w = np.linalg.solve(M, (np.stack([rr.ravel(), cc.ravel()], 1) - t[0]).T).T
                ok = (w >= -1e-6).all(1) & (w.sum(1) <= 1 + 1e-6)
                reg[rr.ravel()[ok], cc.ravel()[ok]] = r
            valid = fusion.scalp_maps(RES)["valid"]
            ir, ic = distance_transform_edt(reg < 0, return_distances=False, return_indices=True)
            _REG = np.where(valid, reg[ir, ic], -1).astype(np.int8)
    return _REG, NAMES


def rules(mask, hair):
    """a drawn mask -> the rules r <- r: the regions at least COVER covered by it (of their texels in hair, (256, 256)
    bool, the scalp with roots), or the one with most of it -> (256, 256) bool: their scalp, info"""
    reg, _ = regions()
    mask, hair = np.asarray(mask, bool), np.asarray(hair, bool) & (reg >= 0)
    n = np.bincount(reg[hair], minlength=8)
    k = np.bincount(reg[hair & mask], minlength=8)
    cover = k / np.maximum(n, 1)
    sel = np.flatnonzero(cover >= COVER)
    if not len(sel) and k.any():
        sel = np.array([k.argmax()])
    info = dict(regions=[NAMES[i] for i in sel], regions_zh=[NAMES_ZH[i] for i in sel],
                cover={NAMES[i]: round(float(cover[i]), 3) for i in range(8)})
    return np.isin(reg, sel), info


# ---------------------------------------------------------------- guides
def _texel(uv):
    return np.clip(np.floor(np.asarray(uv) * RES).astype(np.int64), 0, RES - 1)


def guides(P, n=N_GUIDE, seed=0):
    """dense strands -> (w (S,) guide of every strand, g (G,) the strand that is each guide)"""
    import torch
    from strokeapp import wisps
    with torch.no_grad():
        X = wisps.features(P)
        w = wisps.kmeans(X, n, seed=seed)
        _, w = torch.unique(w, return_inverse=True)
        k = int(w.max()) + 1
        c = torch.zeros(k, X.shape[1], dtype=torch.float64, device=X.device).index_add_(0, w, X.double())
        c = c / torch.bincount(w, minlength=k)[:, None]
        d = ((X.double() - c[w]) ** 2).sum(1).cpu().numpy()
        w = w.cpu().numpy()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    o = np.lexsort((d, w))
    return w, o[np.searchsorted(w[o], np.arange(k))]


def root_tangent(P):
    """(G, 3) unit: from the root to 1 / (SAMPLES - 1) of the strand's length"""
    P = np.asarray(P, np.float64)
    s = np.concatenate([np.zeros((len(P), 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), 1)], 1)
    q = np.array([[np.interp(L[-1] / (SAMPLES - 1), L, p[:, a]) for a in range(3)] for L, p in zip(s, P)]).reshape(-1, 3)
    t = q - P[:, 0]
    return t / (np.linalg.norm(t, axis=1, keepdims=True) + 1e-12)


def compatible(root_i, tan_i, root_t, tan_t):
    """the orientation filter -> (keep (I,) bool, cosine (I,)): imported guides against the target's remaining ones"""
    if not len(root_i) or not len(root_t):
        return np.ones(len(root_i), bool), np.ones(len(root_i))
    from scipy.spatial import cKDTree
    k = min(K_NN, len(root_t))
    j = cKDTree(root_t).query(root_i, k=k)[1].reshape(len(root_i), k)
    m = tan_t[j].mean(1)
    cos = (tan_i * m).sum(1) / (np.linalg.norm(m, axis=1) + 1e-12)
    return cos >= TAU, cos


def transport(G, d0):
    """a strand next to each guide (or strand): G (N, P, 3), d0 (N, 3) the offset at the root, carried along the guide by the smallest
    rotation between consecutive segments (eq. 16-18) -> (N, P, 3)"""
    G = np.asarray(G, np.float64)
    T = np.diff(G, axis=1)
    L = np.linalg.norm(T, axis=2, keepdims=True)
    T = T / np.maximum(L, 1e-12)
    d = np.asarray(d0, np.float64).copy()
    out = np.empty_like(G)
    out[:, 0] = G[:, 0] + d
    for k in range(G.shape[1] - 1):
        if k:
            a, b = T[:, k - 1], T[:, k]
            v, c = np.cross(a, b), (a * b).sum(1, keepdims=True)
            ok = (L[:, k - 1, 0] > 1e-12) & (L[:, k, 0] > 1e-12) & (c[:, 0] > -0.999)
            vd = np.cross(v, d)
            d = np.where(ok[:, None], d + vd + np.cross(v, vd) / np.maximum(1 + c, 1e-3), d)
        out[:, k + 1] = G[:, k + 1] + d
    return out.astype(np.float32)


# ---------------------------------------------------------------- the blending
def run(Pt, uvt, Pc, uvc, sel, sel_c=None, n_guide=(N_GUIDE, N_GUIDE), full=True, say=None):
    """target strands Pt (S, P, 3) / uvt and candidate strands Pc / uvc; sel (256, 256) bool = r_target, sel_c =
    r_candidate (None = the same: the candidate is already where it goes); n_guide: guides of the target, of the candidate;
    full: sec. 4.4 - 4.5 (else the shortcut); say(stage, fraction): its progress
    -> dict(positions (N, P, 3), root_uv, side (N,) bool: True = from the candidate, keep_t, keep_c (bool per input strand:
    the strands whose guide is left), grown (N,) bool = the regrown strands (last; full: none), info)"""
    from scipy.spatial import cKDTree
    from strokeapp import fusion, headfix
    sel = np.asarray(sel, bool)
    sel_c = sel if sel_c is None else np.asarray(sel_c, bool)
    tt, tc = _texel(uvt), _texel(uvc)
    info = dict(k=K_NN, tau=TAU)
    none = np.zeros(0, np.int64)
    wt, gt = guides(Pt, n_guide[0]) if len(Pt) else (none, none)
    wc, gc = guides(Pc, n_guide[1]) if len(Pc) else (none, none)
    # the rules, per guide by its root
    kt = ~sel[tt[gt, 0], tt[gt, 1]]
    imp = sel_c[tc[gc, 0], tc[gc, 1]]
    # the orientation filter, against the target guides that stay
    ic = np.flatnonzero(imp)
    ok, cos = compatible(Pc[gc[ic], 0], root_tangent(Pc[gc[ic]]), Pt[gt[kt], 0], root_tangent(Pt[gt[kt]]))
    kc = np.zeros(len(gc), bool)
    kc[ic[ok]] = True
    keep_t, keep_c = kt[wt], kc[wc]
    # the uncovered scalp: roots of removed strands with no strand left around them, where the new hair has hair: the rejected
    # guides' own strands first, then the target's removed ones (not where the candidate is bald: that stays bald)
    P, uv = np.concatenate([Pt[keep_t], Pc[keep_c]]), np.concatenate([uvt[keep_t], uvc[keep_c]])
    side = np.concatenate([np.zeros(int(keep_t.sum()), bool), np.ones(int(keep_c.sum()), bool)])
    G = np.concatenate([Pt[gt[kt]], Pc[gc[kc]]])
    gs = np.concatenate([np.zeros(int(kt.sum()), bool), np.ones(int(kc.sum()), bool)])
    n0, grown_r, grown_uv = len(P), [], []
    if full and len(G):
        from strokeapp import haircs_synth
        # the dense roots, and which way each one's own strand leaves (only if its guide is left: that finds the parting)
        it, ic_ = ~sel[tt[:, 0], tt[:, 1]], sel_c[tc[:, 0], tc[:, 1]]
        roots, uv = np.concatenate([Pt[it, 0], Pc[ic_, 0]]), np.concatenate([uvt[it], uvc[ic_]])
        q = max(round(Pt.shape[1] / (SAMPLES - 1)), 1)
        rt = np.concatenate([(Pt[it, q] - Pt[it, 0]) * keep_t[it, None], (Pc[ic_, q] - Pc[ic_, 0]) * keep_c[ic_, None]])
        rt = rt / (np.linalg.norm(rt, axis=1, keepdims=True) + 1e-12)
        gu = _texel(np.concatenate([uvt[gt[kt]], uvc[gc[kc]]]))
        normals = fusion.scalp_maps(RES)["frame"][gu[:, 0], gu[:, 1]][..., 2]
        P, own, synth, _ = haircs_synth.synthesize(G, normals, P, roots, rt, Pt.shape[1], say)
        side, n0 = gs[own], len(P)
        info["synth"] = synth
    elif len(P):
        bald = sel & ~fusion.region_of(uvc) if len(uvc) else sel
        rej = np.zeros(len(gc), bool)
        rej[ic[~ok]] = True
        cand = [(Pc[rej[wc], 0], uvc[rej[wc]]), (Pt[~keep_t, 0], uvt[~keep_t])]
        cand[1] = tuple(x[~bald[tuple(_texel(cand[1][1]).T)]] for x in cand[1])
        R = P[:, 0]
        for r, u in cand:
            far = cKDTree(R).query(r)[0] > HOLE if len(r) else np.zeros(0, bool)
            grown_r.append(r[far])
            grown_uv.append(u[far])
            R = np.concatenate([R, r[far]])
        r, u = np.concatenate(grown_r), np.concatenate(grown_uv)
        if len(r):
            h = cKDTree(G[:, 0]).query(r)[1]
            # a random strand of that guide's wisp as the shape (all from the one guide: flat slabs of identical strands)
            gid = np.concatenate([np.flatnonzero(kt), len(gt) + np.flatnonzero(kc)])
            ws = np.concatenate([wt[keep_t], len(gt) + wc[keep_c]])                  # the guide of every strand of P
            o = np.argsort(ws, kind="stable")
            lo, hi = np.searchsorted(ws[o], gid[h]), np.searchsorted(ws[o], gid[h], side="right")
            j = o[lo + (np.random.default_rng(0).random(len(h)) * (hi - lo)).astype(np.int64)]
            new = np.concatenate([transport(P[j[i:i + 10000]], r[i:i + 10000] - P[j[i:i + 10000], 0]) for i in range(0, len(r), 10000)])
            P, uv, side = np.concatenate([P, new]), np.concatenate([uv, u]), np.concatenate([side, gs[h]])
    info.update(guides=[len(gt), len(gc)], guides_removed=int((~kt).sum()), guides_imported=int(imp.sum()),
                guides_rejected=int((~ok).sum()), cos_median=float(np.median(cos)) if len(cos) else None, grown=len(P) - n0,
                through_head=int((headfix.depth(P) > headfix.DEEP).sum()) if len(P) else 0)
    return dict(positions=P.astype(np.float32), root_uv=uv.astype(np.float32), side=side, keep_t=keep_t, keep_c=keep_c,
                grown=np.arange(len(P)) >= n0, info=info)
