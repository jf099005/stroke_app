"""Bare scalp left by a fusion (e.g. the refine's FM gives a texel to A where A has no strand, B's are cut there) ->
new strands, as the last step after every other one (refine, latent blend, rescue, Perm).

    out = fill(P, source, root_uv, ref, pre=, mix=, rescued=)

A hole: texels of ref (where an input hair had roots: the scalp that should have hair) whose 3x3 window has fewer
than LOW of the roots per texel the hair around has (Gaussian SIGMA, the holes left out), in pieces of at least
MIN_TEXELS. Each hole texel is topped up to that density (stochastic rounding), at random places in the texel, on the scalp mesh
(fusion.scalp_maps).

The flow over the holes: the fused hair's root-direction field (seamflow.field, cells of CELL texels: the mean unit
direction of the strands rooted there, in the scalp texture's (row, col) chart), the cells with hole texels solved for
from the rest (seamflow.SMOOTHERS, `guide`: direction = the smoothest unit vector field, Knoeppel et al. 2013; poisson /
laplace), V = its unit value at the new root's cell.

Their shapes (space latent, the default: `_latent`): the neighbors below are encoded with the DiffLocks strand VAE,
the start latent is the best-weighted neighbor's (base best; mean = the weighted mean, smooths curls and braids away),
edited by gradient descent through the decoder so the strand runs along the hair's 3D orientation field without
leaving the hair mass (edit field), decoded at the new root. space 3d: the weighted average below in 3D.

The neighbor weights: of the K nearest roots' strands (3D distance) with X_j = the strand's unit root direction (seamflow.strand_dirs),
weighted as the latent blend picks a hair (seamflow relu): w_j = d_j^-POWER * max(V . X_j, 0), normalized -- a neighbor
combed the other way than the flow at the hole does not count; all 0 (no neighbor along V, or V undefined): 1 / d^POWER
alone (counted in info.fallback). The weighted average is taken in each strand's own scalp frame (row / col / normal at
its root texel) and put in the new root's frame, so the shape follows the head's curvature; then pushed out of the head
(headfix). Source (color) and mix: the same weights' vote / mean.

The strands before the post-steps (pre) get the new roots as zero-length strands: they show the hole there.
"""
from __future__ import annotations

import time

import numpy as np

RES = 256
K = 16                  # nearest strands considered (the flow term drops those combed the other way)
POWER = 2.0             # weights 1 / d^POWER
MIN_TEXELS = 4          # smaller holes are left (noise at the hair's edge)
SIGMA = 6.0             # texels: the hair's density around a hole
LOW = 0.35              # a texel is bare below this share of that density (3x3 window)
GUIDE = "direction"     # seamflow smoother that fills the flow over the holes (None: no flow term)
CHUNK = 2000            # new strands interpolated at once
SPACE = "latent"        # where the neighbors are averaged: latent (the DiffLocks strand VAE) / 3d (points, scalp frames)
EDIT = "field"          # latent edit: field (along the hair's 3D orientation, the default) / grad (root direction toward the
                        # 2D flow, through the decoder) / linear (a latent direction) / none (LOG [21])
STEPS = 60              # grad: Adam steps
LR = 0.05               # grad: step size (latent units)
BASE = "best"           # latent start: best (the neighbor with the largest weight: its own detail, curl / braid) / mean
COS_OK = 0.9            # only strands that leave the root less aligned with the flow than this are edited
LAM_SHAPE = 0.0         # grad: hold on the decoded strand's shape relative to its root direction (beyond REACH; 1 was
                        # unstable on the braid case, LOG [21])
FIELD_LAM = 2.0         # field: hold on the start latent (0.5 smooths curls away, LOG [21])
LAM_Z = 0.05            # grad / linear: hold on the interpolated latent (per dimension, in the neighbors' std)
REACH = 0.03            # m: the strand's direction = root -> the point this far along it (as seamflow)
N_FIT = 20000           # linear: strands of the hair the latent direction is fitted on


def _texels(uv):
    return np.clip(np.floor(np.asarray(uv) * RES).astype(np.int64), 0, RES - 1)


def _counts(root_uv):
    t = _texels(root_uv)
    c = np.zeros((RES, RES))
    np.add.at(c, (t[:, 0], t[:, 1]), 1)
    return c


def holes(root_uv, ref):
    """-> (holes (256, 256) bool, roots per texel now (256, 256), expected (256, 256) float)"""
    from scipy.ndimage import gaussian_filter, label, uniform_filter
    c, ref = _counts(root_uv), np.asarray(ref, bool)
    loc = uniform_filter(c, 3, mode="constant") / np.maximum(uniform_filter(ref.astype(float), 3, mode="constant"), 1e-6)

    def around(good):
        g = good.astype(float)
        return gaussian_filter(c * g, SIGMA) / np.maximum(gaussian_filter(g, SIGMA), 1e-6)

    bare = ref & (loc < LOW * around(ref))                    # first with the holes in (too low), then without
    dens = around(ref & ~bare)
    bare = ref & (loc < LOW * dens)
    lab, n = label(bare)
    size = np.bincount(lab.ravel(), minlength=n + 1)
    hole = bare & (size[lab] >= MIN_TEXELS) & (lab > 0)
    return hole, c, dens


def flow_field(P, root_uv, hole, ref, guide=GUIDE):
    """the fused hair's root-direction field with the hole cells solved for -> (G, G, 2) unit field (0: undefined),
    info"""
    from strokeapp import seamflow as sf
    cell = sf.CELL
    F0, n = sf.field(P, root_uv, sf.REACH, cell)
    dom = sf._cells(ref, cell, "max") > 0
    unknown = (sf._cells(hole, cell, "max") > 0) & dom
    side = np.where(dom, unknown, -1).astype(np.int8)         # (the hole as its own "hair": a seam around it, so the
                                                              # direction smoother's seam distance is finite)
    has = dom & (n > 0) & (np.linalg.norm(F0, axis=-1) >= sf.MIN_LEN) & ~unknown
    o = sf.opts({"guide": guide})
    F, _ = sf.SMOOTHERS[guide](F0, side, has, unknown, o)
    nF = np.linalg.norm(F, axis=-1)
    V = np.where((nF >= sf.MIN_LEN * 0.5)[..., None], F / (nF[..., None] + 1e-12), 0.0)
    return V, dict(guide=guide, cells=int(unknown.sum()), undefined=int((unknown & (nF < sf.MIN_LEN * 0.5)).sum()))


FIELD_STRIDE = 4        # field edit: every 4th point of the hair's strands is a sample of its 3D orientation field
FIELD_ROOTS = 0.04      # m: the orientation field is sampled on the strands rooted this close to a new root
FIELD_NEAR = 0.005      # m: a decoded point farther than this from the hair is pulled toward it (field edit)
LAM_NEAR = 1.0          # field edit: weight of that pull (per cm beyond FIELD_NEAR)


def _orient(P, stride=FIELD_STRIDE, seed=0):
    """the hair's 3D orientation field as samples: points (every stride-th) and their unit tangents"""
    from scipy.spatial import cKDTree
    X = np.asarray(P[:, ::stride], np.float32)
    T = np.diff(np.asarray(P, np.float32), axis=1)[:, ::stride]
    X = X[:, :T.shape[1]].reshape(-1, 3)
    T = T.reshape(-1, 3)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    return cKDTree(X), X, T


def _latent(P, j, w, root, F_new, Vn, edit=EDIT, steps=STEPS, lr=LR, lam=None, base=BASE, cos_ok=COS_OK,
            lam_shape=LAM_SHAPE, seed=0):
    """the new strands in the strand VAE's latent space: z0 = sum_j w_j z_j (base mean) or the z_j of the largest w_j
    (base best: an average of curly / braided strands is a smooth strand, one of them keeps its detail); z_j = the
    encoded neighbors, a latent is relative to its root's TBN frame, so no frame transport is needed; then edited so that the decoded strand leaves
    the root along the flow V (Vn (n, 2) in the scalp_maps (row, col) chart, 0 = no target):
      grad    min_z  mean(1 - cos(d(z), v)) + lam mean(((z - z0) / std)^2) + lam_shape S(z), d(z) = root -> the point
              REACH along the decoded strand, in the tangent plane, v = V in world (Adam, `steps`); S = the mean squared
              change (cm^2) of the strand beyond REACH after rotating z0's decoding about the normal by the angle the
              root direction turned (the strand turns as a whole instead of only its first REACH bending: no flyaways)
      field   min_z  mean_p (1 - (t_p . o(x_p))^2) + LAM_NEAR mean_p max(|x_p - h(x_p)| - FIELD_NEAR, 0) (cm)
              + lam mean(((z - z0) / std)^2): every point x_p of the decoded strand along the hair's own 3D orientation
              field o (the tangent of the nearest existing hair point h(x_p), as a line: either sign) and not off the
              hair mass; the whole strand is the target, not only its root direction (all strands are edited)
      only strands with cos(d(z0), v) < cos_ok are edited (grad, linear: the others are already along the flow)
      linear  d(z) ~ A z + b fitted (ridge) on N_FIT encoded strands of the hair, in TBN coordinates; z = z0 + D with
              the smallest Sigma^-1 norm D such that A (z0 + D) + b = |d(z0)| v (Sigma = the latents' covariance + lam I:
              the edit moves along the directions the data varies in; the InterFaceGAN-style linear edit)
      none    z0 decoded
    -> (Y (n, 256, 3), info)"""
    import torch
    from strokeapp import latent as lt
    if lam is None:
        lam = FIELD_LAM if edit == "field" else LAM_Z
    c = lt.codec()
    dev = c.dev
    t0 = time.time()
    uj, inv = np.unique(j, return_inverse=True)
    inv = inv.reshape(j.shape)
    with torch.no_grad():
        Z = c.encode(lt._points(P[uj], lt.N_VAE))                                   # (u, 64)
        if base == "best":
            z0 = Z[torch.from_numpy(inv[np.arange(len(inv)), w.argmax(1)]).to(dev)]
        else:
            z0 = (torch.from_numpy(w).float().to(dev)[..., None] * Z[torch.from_numpy(inv).to(dev)]).sum(1)
    std = Z.std(0) + 1e-6
    tbn_np, _ = c.root_tbn(root)
    tbn, R = torch.from_numpy(tbn_np).to(dev), torch.from_numpy(root.astype(np.float32)).to(dev)
    Fn = torch.from_numpy(F_new.astype(np.float32)).to(dev)
    nrm = Fn[:, :, 2]
    Vt = torch.from_numpy(np.asarray(Vn, np.float32)).to(dev)
    v = Fn[:, :, 0] * Vt[:, :1] + Fn[:, :, 1] * Vt[:, 1:]                                    # (n, 3) target in world
    has = torch.linalg.norm(v, dim=1) > 0.5                                    # (the flow is defined there)
    ar = torch.arange(len(root), device=dev)

    def decode(z):
        return torch.cat([c.decode_torch(z[i:i + CHUNK], tbn[i:i + CHUNK], R[i:i + CHUNK]) for i in range(0, len(z), CHUNK)])

    with torch.no_grad():
        Y0 = decode(z0)
        cum = torch.cumsum(torch.linalg.norm(Y0[:, 1:] - Y0[:, :-1], dim=-1), 1)
        hit = cum >= REACH
        mi = torch.where(hit.any(1), hit.int().argmax(1) + 1, torch.full_like(ar, Y0.shape[1] - 1))

    def cosine(Y):
        d = Y[ar, mi] - Y[:, 0]
        d = d - (d * nrm).sum(-1, keepdim=True) * nrm
        return (d * v).sum(-1) / (torch.linalg.norm(d, dim=-1) + 1e-9)

    with torch.no_grad():
        c00 = cosine(Y0)
    has = has & (c00 < cos_ok)                                                   # edited: misaligned ones only

    def turned(Y):
        """z0's decoding rotated about the normal (Rodrigues) so its root direction is Y's"""
        def tdir(X):
            d = X[ar, mi] - X[:, 0]
            d = d - (d * nrm).sum(-1, keepdim=True) * nrm
            return d / (torch.linalg.norm(d, dim=-1, keepdim=True) + 1e-9)
        a, b = tdir(Y0), tdir(Y)
        cs = (a * b).sum(-1, keepdim=True)
        sn = (torch.cross(a, b, dim=-1) * nrm).sum(-1, keepdim=True)
        X = Y0 - Y0[:, :1]
        kx = torch.cross(nrm[:, None].expand_as(X), X, dim=-1)
        kd = (X * nrm[:, None]).sum(-1, keepdim=True) * nrm[:, None]
        return Y0[:, :1] + X * cs[:, None] + kx * sn[:, None] + kd * (1 - cs[:, None])

    z = z0
    if edit == "linear" and bool(has.any()):
        with torch.no_grad():
            rng = np.random.default_rng(seed)
            s = rng.choice(len(P), min(N_FIT, len(P)), replace=False)
            Zf = c.encode(lt._points(P[s], lt.N_VAE))
            loc = torch.cat([c.codec.decoder(Zf[i:i + CHUNK], None, c.norm)["strand_positions"].float()
                             for i in range(0, len(Zf), CHUNK)])                       # (f, 256, 3) TBN coordinates
            cl = torch.cumsum(torch.linalg.norm(loc[:, 1:] - loc[:, :-1], dim=-1), 1)
            h2 = cl >= REACH
            m2 = torch.where(h2.any(1), h2.int().argmax(1) + 1, torch.full((len(loc),), loc.shape[1] - 1, device=dev))
            D = (loc[torch.arange(len(loc), device=dev), m2] - loc[:, 0])[:, [0, 2]]  # tangent components (-t, b)
            mu = Zf.mean(0)
            X = torch.cat([Zf - mu, torch.ones(len(Zf), 1, device=dev)], 1)
            Wt = torch.linalg.solve(X.T @ X + 1e-3 * torch.eye(X.shape[1], device=dev), X.T @ D)   # (65, 2)
            A, b = Wt[:-1].T, Wt[-1]                                                 # d ~ A (z - mu) + b
            Sig = torch.cov((Zf - mu).T) + lam * torch.diag(std ** 2)
            # target in TBN coordinates: world = M loc, M = tbn[:, :, [0, 2, 1]] with column 0 negated
            M = tbn[:, :, [0, 2, 1]].clone()
            M[..., 0] = -M[..., 0]
            vl = torch.einsum("sji,sj->si", M, v)[:, [0, 2]]
            d0 = A @ (z0 - mu).T + b[:, None]                                         # (2, n)
            goal = torch.linalg.norm(d0, dim=0, keepdim=True) * vl.T
            G = A @ Sig @ A.T
            z = z0 + ((Sig @ A.T) @ torch.linalg.solve(G, goal - d0)).T * has[:, None]
            info_fit = dict(edited=int(has.sum()))
            r2 = 1 - ((D - (A @ (Zf - mu).T + b[:, None]).T) ** 2).sum() / ((D - D.mean(0)) ** 2).sum()
        info_fit["r2"] = round(float(r2), 3)
    elif edit == "field":
        from scipy.spatial import cKDTree
        near = sorted(set().union(*cKDTree(P[:, 0]).query_ball_point(root, FIELD_ROOTS)))
        tree, Xs, Ts = _orient(P[near])
        zz = z0.clone().requires_grad_(True)
        opt = torch.optim.Adam([zz], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            Y = decode(zz)[:, 1::2]
            with torch.no_grad():
                q = Y.detach().reshape(-1, 3).cpu().numpy()
                dist, ix = tree.query(q)
                o = torch.from_numpy(Ts[ix]).to(dev).reshape(Y.shape)
                h = torch.from_numpy(Xs[ix]).to(dev).reshape(Y.shape)
            t = Y[:, 1:] - Y[:, :-1]
            t = t / (torch.linalg.norm(t, dim=-1, keepdim=True) + 1e-9)
            align = (1 - (t * o[:, :-1]).sum(-1) ** 2).mean(1)
            near = (torch.linalg.norm(Y - h, dim=-1) - FIELD_NEAR).clamp(min=0).mean(1) * 100
            loss = (align + LAM_NEAR * near).mean() + lam * (((zz - z0) / std) ** 2).mean()
            loss.backward()
            opt.step()
        z = zz.detach()
        info_fit = dict(edited=len(z))
    elif edit == "grad" and bool(has.any()):
        torch.manual_seed(seed)
        zz = z0.clone().requires_grad_(True)
        opt = torch.optim.Adam([zz], lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            Y = decode(zz)
            hf = has.float()
            far = (torch.arange(Y.shape[1], device=dev)[None] > mi[:, None]).float()
            shape = ((((Y - turned(Y).detach()) * 100) ** 2).sum(-1) * far).sum(1) / far.sum(1).clamp(min=1)
            loss = (((1 - cosine(Y)) + lam_shape * shape) * hf).sum() / hf.sum() + \
                lam * ((((zz - z0) / std) ** 2).mean(1) * hf).sum() / hf.sum()
            loss.backward()
            opt.step()
        z = torch.where(has[:, None], zz.detach(), z0)
        info_fit = dict(edited=int(has.sum()))
    else:
        info_fit = {}
    with torch.no_grad():
        Y = decode(z)
        c0, c1 = cosine(Y0), cosine(Y)
        dz = (((z - z0) / std) ** 2).mean(1).sqrt()
        out = Y.cpu().numpy()
    torch.cuda.empty_cache()
    hn = (torch.linalg.norm(v, dim=1) > 0.5).cpu().numpy()
    q = lambda x: [round(float(v), 3) for v in np.percentile(x.cpu().numpy()[hn], [10, 50])] if hn.any() else None  # noqa: E731
    return out, dict(edit=edit, base=base, cos_before=q(c0), cos_after=q(c1), dz=round(float(dz.mean()), 3),
                     ms=round(1000 * (time.time() - t0)), **info_fit)


def fill(P, source, root_uv, ref, pre=None, mix=None, rescued=None, k=K, power=POWER, guide=GUIDE, space=SPACE, edit=EDIT,
         base=BASE, edit_kw=None, seed=0, log=print):
    """P (N, S, 3), source (N,) int, root_uv (N, 2), ref (256, 256) bool; pre (N, S, 3) or None (then P is the "before"),
    mix (N,) / (N, m) or None, rescued (N,) bool or None -> dict(positions, positions_pre, source, root_uv, mix, rescued,
    info); unchanged arrays (and info n = 0) when there is no hole"""
    t0 = time.time()
    hole, now, dens = holes(root_uv, ref)
    info = dict(n=0, texels=int(hole.sum()), ms=0)
    out = dict(positions=P, positions_pre=pre, source=source, root_uv=root_uv, mix=mix, rescued=rescued, info=info)
    rng = np.random.default_rng(seed)
    hr, hc = np.nonzero(hole)
    want = np.maximum(dens[hr, hc] - now[hr, hc], 0)
    cnt = np.floor(want + rng.random(len(want))).astype(np.int64)           # stochastic rounding
    if not cnt.sum() or len(P) < k:
        log(f"hole fill: {info['texels']} bare texels -> nothing added")
        return out
    from scipy.ndimage import label, map_coordinates
    from scipy.spatial import cKDTree
    from strokeapp import fusion, headfix
    r, c = np.repeat(hr, cnt), np.repeat(hc, cnt)
    uv = (np.stack([r, c], 1) + rng.random((len(r), 2))) / RES
    m = fusion.scalp_maps()
    x = (uv * RES - 0.5).T
    root = np.stack([map_coordinates(m["pos"][..., i], x, order=1, mode="nearest") for i in range(3)], 1)
    F_new = m["frame"][r, c]                                                 # (n, 3, 3), columns = row, col, normal
    tn = _texels(root_uv)
    d, j = cKDTree(P[:, 0]).query(root, k)
    w = 1.0 / np.maximum(d, 1e-5) ** power                                  # the original weight
    finfo, fallback, Vn = None, np.zeros(len(r), bool), np.zeros((len(r), 2))
    if guide:
        from strokeapp import seamflow as sf
        V, finfo = flow_field(P, root_uv, hole, ref, guide)
        Vn = V[r // sf.CELL, c // sf.CELL]                                   # (n, 2) the flow at the new root
        uj, inv = np.unique(j, return_inverse=True)
        X, _ = sf.strand_dirs(P[uj], root_uv[uj], sf.REACH)
        X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
        cos = np.einsum("nkc,nc->nk", X[inv.reshape(j.shape)], Vn)
        wf = w * np.maximum(cos, 0)                                          # ReLU: combed against the flow -> 0
        fallback = wf.sum(1) <= 0
        w = np.where(fallback[:, None], w, wf)
    w /= w.sum(1, keepdims=True)
    linfo = None
    if space == "latent":
        from strokeapp import latent as lt
        Y, linfo = _latent(P, j, w, root, F_new, Vn, edit, base=base, seed=seed, **(edit_kw or {}))
        Y = lt._points(Y, P.shape[1])
    else:
        Y = np.empty((len(r), P.shape[1], 3), np.float32)
        for a in range(0, len(r), CHUNK):
            b = slice(a, a + CHUNK)
            jj = j[b]
            F_nb = m["frame"][tn[jj, 0], tn[jj, 1]]                              # (n, k, 3, 3)
            off = P[jj] - P[jj][:, :, :1]                                        # (n, k, S, 3)
            loc = np.einsum("nksi,nkij->nksj", off, F_nb)                        # in each neighbor's frame
            L = np.einsum("nk,nksj->nsj", w[b], loc)
            Y[b] = root[b, None] + np.einsum("nsj,nij->nsi", L, F_new[b])
    Y[:, 0] = root
    Y, n_pushed = headfix.push_out(Y)
    # source: the weights' vote; mix: their mean
    src = np.asarray(source)
    labs = np.unique(src)
    votes = np.stack([(w * (src[j] == v)).sum(1) for v in labs], 1)
    s_new = labs[votes.argmax(1)].astype(src.dtype)
    n = len(Y)
    out.update(positions=np.concatenate([np.asarray(P, np.float32), Y]),
               source=np.concatenate([src, s_new]),
               root_uv=np.concatenate([np.asarray(root_uv, np.float32), uv.astype(np.float32)]))
    base = P if pre is None else pre
    out["positions_pre"] = np.concatenate([np.asarray(base, np.float32), np.repeat(root[:, None].astype(np.float32), P.shape[1], 1)])
    if mix is not None:
        mx = np.asarray(mix)
        out["mix"] = np.concatenate([mx, np.einsum("nk,nk...->n...", w, mx[j]).astype(mx.dtype)])
    if rescued is not None:
        out["rescued"] = np.concatenate([rescued, np.zeros(n, bool)])
    lab, n_holes = label(hole)
    L_nb = np.linalg.norm(np.diff(P[j], axis=2), axis=-1).sum(-1)            # neighbors' lengths vs the new strands'
    L_y = np.linalg.norm(np.diff(Y, axis=1), axis=-1).sum(-1)
    info.update(n=int(n), holes=int(n_holes), pushed=int(n_pushed), flow=finfo, space=space, latent=linfo, fallback=int(fallback.sum()),
                used=float(np.mean((w > 0).sum(1))), source=[int((s_new == v).sum()) for v in labs],
                length_ratio=float(np.median(L_y / np.maximum((w * L_nb).sum(1), 1e-9))), ms=round(1000 * (time.time() - t0)))
    log(f"hole fill: {n_holes} holes, {info['texels']} texels -> {n} strands (of {k} nearest, 1/d^{power:g}"
        + (f" * relu(flow . dir) ({guide}; {info['used']:.1f} used on average, {info['fallback']} without an aligned one)" if guide else "")
        + (f"; latent {linfo['base']} + {linfo['edit']}: cos(dir, flow) p10/p50 {linfo['cos_before']} -> {linfo['cos_after']}, |dz| {linfo['dz']} std" if linfo else "")
        + f"; length ratio "
        f"{info['length_ratio']:.2f}, {n_pushed} pushed out of the head, {info['ms']} ms)")
    return out


def ref_drag(hair_b_uv, mask0):
    """the scalp that should have hair after a drag fusion: B's roots and the placed regions"""
    t = _texels(hair_b_uv)
    ref = np.zeros((RES, RES), bool)
    ref[t[:, 0], t[:, 1]] = True
    return _close(ref | np.asarray(mask0, bool))


def ref_of(*uvs):
    """texels with a root of any of the hairs"""
    ref = np.zeros((RES, RES), bool)
    for uv in uvs:
        if uv is not None:
            t = _texels(uv)
            ref[t[:, 0], t[:, 1]] = True
    return _close(ref)


def _close(ref):
    """root occupancy (2-3 roots per texel) -> the area, without the single empty texels between roots"""
    from scipy.ndimage import binary_closing
    return binary_closing(ref, np.ones((3, 3), bool), border_value=0) | ref
