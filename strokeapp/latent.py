"""Gaussian-mask blending of the two hairs in DiffLocks' strand latent space, as a post-step of a fusion: the method of
../NCKU_3D_hair_reconstruction/inference/img2hair_kung_mul2.py (scalp_texture_blending)

    T = (1 - M) * T_0 + M * T_1        T_i: (64, 256, 256) scalp texture of strand latents, M: the blurred fusion mask

There T_i come from the diffusion model; here the hairs are strands, so they are encoded first (the strand VAE's
encoder), blended, and decoded back to 3D (its decoder).

    P2, info = blend(P, side, root_uv, heads, mask, region, sigma)

Differences to img2hair_kung_mul2.py, because this runs on a finished fusion:
* the roots stay (no resampling from a blended density map), so source / root_uv / the mask still hold;
* a strand's own side is its own latent, the other side the other hair's texture at its root texel (for DiffLocks hairs
  the own latent is the texel's: all strands of a texel share one);
* the blur is normalized over the root region: without it the hairline (outside = 0) would count as a seam;
* strands the blur does not reach (M exactly 0 / 1; the kernel ends at 2 sigma) are not touched, so they have no VAE
  round-trip error (~0.06 cm for DiffLocks hairs, ~0.3 cm for braids);
* no hairline alignment (align_hairline_by_shifting);
* a blend of two shapes may run through the head: the changed strands are repaired as after Perm (strokeapp.headfix).
Encoder, TBN, hole filling and decoder: fusion_refine/prior/difflocks_prior.py (imported, without its diffusion model).
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time

import numpy as np

RES = 256
N_VAE = 256                      # points per strand in the VAE
SIGMA = 9.0                      # texels, img2hair_kung_mul2.BLUR_SIGMA_VALUE
CHUNK = 2000                     # strands decoded at once (~1.3 GB of GPU memory)
_CODEC = None
_LOCK = threading.Lock()


def codec():
    """the strand VAE (encoder + decoder) with DiffLocksPrior's texture functions, kept loaded (~7 MB)"""
    global _CODEC
    with _LOCK:
        if _CODEC is None:
            from strokeapp import fusion
            fusion.fp()                                      # benchmark/, inference/ on sys.path
            repo = os.path.join(fusion.WORKSPACE, "NCKU_3D_hair_reconstruction")
            if repo not in sys.path:
                sys.path.append(repo)                        # models/, modules/, utils/, data_loader/
            import torch
            from data_loader.dataloader import DEFAULT_BODY_DATA_DIR, DiffLocksDataset
            from fusion_refine.prior.difflocks_prior import CKPT_CODEC, CONFIG, DiffLocksPrior
            from models.strand_codec import StrandCodec

            class Codec(DiffLocksPrior):
                def __init__(self, dev="cuda"):              # as DiffLocksPrior's, without the 9.7 GB diffusion model
                    self.dev = dev
                    self.sigma_data = json.load(open(CONFIG))["model"]["sigma_data"]   # the density channel's scale
                    self.codec = StrandCodec(do_vae=False, decode_type="dir", scale_init=30.0, nr_verts_per_strand=N_VAE,
                                             nr_values_to_decode=N_VAE - 1, dim_per_value_decoded=3).to(dev)
                    self.codec.load_state_dict(torch.load(CKPT_CODEC, map_location=dev, weights_only=True))
                    self.codec.eval()
                    self.norm = DiffLocksDataset.get_normalization_data(device=dev)
                    self.scalp_trimesh, self.scalp = DiffLocksDataset.compute_scalp_data(
                        os.path.join(DEFAULT_BODY_DATA_DIR, "scalp.ply"))
            _CODEC = Codec()
        return _CODEC


def _points(P, n):
    """strands with n points (the VAE's 256; unchanged when they have them)"""
    if P.shape[1] == n:
        return np.ascontiguousarray(P, np.float32)
    from strokeapp import perm
    return perm._resample_fast(P, n).astype(np.float32)


def soft_mask(mask, region, sigma):
    """the mask blurred as img2hair_kung_mul2.load_and_resize_mask (sigma in texels, kernel 4 sigma + 1), normalized over
    the region -> (256, 256) float32 in [0, 1]"""
    import torch
    import torchvision.transforms.functional as TF
    k = int(sigma * 4 + 1)
    k += k % 2 == 0
    reg = np.asarray(region, bool) | np.asarray(mask, bool)
    x = torch.from_numpy(np.stack([np.asarray(mask, bool), reg]).astype(np.float64))[None]
    b = TF.gaussian_blur(x, [k, k], [float(sigma)] * 2)[0].numpy()
    m = np.where(reg, b[0] / np.maximum(b[1], 1e-12), 0.0)
    m[m < 1e-6], m[m > 1 - 1e-6] = 0, 1                      # rounding: exactly 0 / 1 where the kernel sees one side only
    return m.astype(np.float32)


def _texels(root_uv):
    return np.clip(np.floor(np.asarray(root_uv) * RES).astype(np.int64), 0, RES - 1)


def split(latent):
    """the app's latent option -> (sigma or None, seam-flow options or None): a number = the Gaussian mask's sigma only
    (as before), a dict(sigma=, flow=dict(mode, band, guide, ...)) = seam-flow weights (strokeapp.seamflow), times the
    Gaussian mask's when sigma is set"""
    if isinstance(latent, dict):
        return latent.get("sigma") or None, latent.get("flow")
    return latent or None, None


def space(latent):
    """the merge space (strokeapp.strandspace.opts: dict(space, detail)); a number = the DiffLocks VAE, as before"""
    from strokeapp import strandspace
    return strandspace.opts(**({k: latent.get(k) for k in ("space", "detail")} if isinstance(latent, dict) else {}))


def reach(latent):
    """texels from the seam the blend can change strands (A's strands this far around a dragged region are needed)"""
    sigma, flow = split(latent)
    r = 2 * sigma if sigma else 0
    if flow is not None:
        from strokeapp import seamflow
        r = max(r, seamflow.reach_texels(flow))
    return r


def describe(latent):
    """for stats: dict(sigma, flow)"""
    sigma, flow = split(latent)
    out = dict(sigma=sigma, **space(latent))
    if flow is not None:
        from strokeapp import seamflow
        out["flow"] = seamflow.opts(flow)
    return out


def blend(P, side, root_uv, heads, mask, region, sigma=SIGMA, log=print, flow=None, space="difflocks", detail="own", protect=None):
    """P (N, K, 3) the fused strands, side (N,) bool: True = from the hair where mask is 1; root_uv (N, 2);
    heads: [(positions, root_uv)] of both hairs before the cut, [mask 0's, mask 1's]; mask / region (256, 256) bool;
    flow: None = the Gaussian mask's weights (1 - M, M), else seamflow options: the seam-smoothed flow's weights (times the
    Gaussian mask's if sigma, else alone), normalized to sum 1;
    space: where a strand is merged with the other hair's (strokeapp.strandspace.SPACES): difflocks = the strand VAE's latent
    (the other hair's: its latent texture at the root texel), else rotate / backbone / perm with the other hair's strand
    of the nearest root (within MAX_OTHER; none: unchanged), detail: own / mix (backbone, perm); align_mean / align_flow:
    as difflocks, both strands turned to one root direction before the average (strokeapp.alignmix)
    protect: None, or (N,) in [0, 1]: the other hair's weight is multiplied by 1 - protect (1 = the strand is not changed)
    -> (positions (N, K, 3), info)"""
    t0 = time.time()
    side, K = np.asarray(side, bool), P.shape[1]
    rc = _texels(root_uv)
    M = m1 = None
    if sigma:
        M = soft_mask(mask, region, sigma)
        m1 = M[rc[:, 0], rc[:, 1]]
    info = dict(sigma=float(sigma or 0), n=int(len(P)), n_changed=0, ms=0)
    if space != "difflocks":
        info.update(space=space, detail=detail)
    if flow is None:
        w = np.where(side, 1 - m1, m1)                        # weight of the other hair
    else:
        from strokeapp import seamflow
        W, finfo, fmaps = seamflow.weights(side, root_uv, heads, mask, region, m1, log=log, **flow)
        info["_field"] = {k: fmaps[k] for k in ("F0", "F", "side", "band")}   # (fusion._post takes it out of the info)
        own, other = W[np.arange(len(W)), side.astype(int)], W[np.arange(len(W)), (~side).astype(int)]
        w = np.where(other > 0, other / np.maximum(own + other, 1e-12), 0.0).astype(np.float32)
        info["flow"] = finfo
    keep = None if protect is None else np.asarray(protect, np.float32)
    if keep is not None:
        w = w * (1 - keep)
    az, turned = None, np.zeros(len(w), bool)                 # align_flow: also strands of the own hair only are turned
    from strokeapp import alignmix
    if space == "align_flow" and flow is not None:
        az = seamflow.azimuths(fmaps, side, root_uv)
        turned = (w <= 0) & (own > 0) & az[3][:, 0] & (np.abs(alignmix.wrap(az[0] - az[1])) > alignmix.MIN_TURN)
        if keep is not None:
            turned &= keep < 1
    idx = np.flatnonzero((w > 0) | turned)
    if not len(idx) or any(not len(h[0]) for h in heads):
        log("latent blend: no seam -> unchanged")
        return P, info
    if space in alignmix.SPACES:
        Y = _aligned(P, idx, side, w, root_uv, heads, az, keep, info)
    elif space != "difflocks":
        Y, idx, n_far = _merge_other(P, idx, side, w, root_uv, heads, space, detail)
        info["no_other"] = n_far
        if not len(idx):
            log("latent blend: no strand of the other hair near enough -> unchanged")
            return P, info
    else:
        Y = _vae(P, idx, side, w, rc, heads)
    out = np.array(P, np.float32)
    Y = _points(Y, K)
    Y[:, 0] = P[idx, 0]
    from strokeapp import headfix
    before = int((headfix.depth(Y) > headfix.DEEP).sum())
    Y, _ = headfix.replace_through(Y, P[idx])
    Y, _ = headfix.push_out(Y)
    out[idx] = Y
    info.update(n_changed=int(len(idx)), through_head=[before, int((headfix.depth(Y) > headfix.DEEP).sum())], ms=round(1000 * (time.time() - t0)))
    if flow is not None:
        from strokeapp import seamflow
        info["flow"]["seam_angle_hair"] = [seamflow.measure(Q, side, root_uv, mask, region) for Q in (P, out)]
        log("latent blend: the fused hair's own seam angle %s -> %s" % tuple(seamflow._deg(a) for a in info["flow"]["seam_angle_hair"]))
    log(f"latent blend: sigma {sigma or 0:g}{'' if flow is None else ' + seam flow'}, {space}"
        f"{'' if space not in ('backbone', 'perm') else '/' + detail}, {len(idx)} of {len(P)} strands changed, "
        f"through the head {before} -> {info['through_head'][1]} ({info['ms']} ms)")
    return out, info


MAX_OTHER = 0.01                 # m: the other hair's strand used is the one with the nearest root, at most this far


def _merge_other(P, idx, side, w, root_uv, heads, space, detail):
    """strandspace.merge of the strands idx with the other hair's nearest-root strand -> (merged (n, N, 3), idx of those
    merged, number without another strand near enough)"""
    from scipy.spatial import cKDTree
    from strokeapp import fusion, perm, strandspace
    n = strandspace.N
    X = perm._resample_fast(P[idx], n)
    Y = np.empty_like(X)
    ok = np.zeros(len(idx), bool)
    for i, (Ph, _) in enumerate(heads):
        s = np.flatnonzero(side[idx] != bool(i))                    # strands whose other hair is heads[i]
        if not len(s) or not len(Ph):
            continue
        Ph = np.asarray(Ph)
        d, j = cKDTree(Ph[:, 0]).query(X[s, 0])
        Y[s] = perm._resample_fast(Ph[j], n)
        Y[s] += X[s, :1] - Y[s, :1]
        ok[s] = d <= MAX_OTHER
    F = fusion.scalp_maps()["frame"][tuple(_texels(root_uv[idx]).T)]
    Z = strandspace.merge(space, X[ok], Y[ok], w[idx][ok], F[ok], detail)
    return Z, idx[ok], int((~ok).sum())


def _other(c, side, rc, heads):
    """(n, 64) the other hair's latent texture at the strands' root texels (side, rc: of these strands)"""
    import torch
    z = torch.zeros((len(side), 64), device=c.dev)
    r, col = (torch.from_numpy(rc[:, i]).to(c.dev) for i in range(2))
    for i, (Ph, uv) in enumerate(heads):
        s = torch.from_numpy(side != bool(i)).to(c.dev)               # strands of the other hair
        if not bool(s.any()):
            continue
        sel = c.pick_index(_texels(uv))                                # one strand per texel, as the training data
        T, _ = c.hair_to_texture(_points(np.asarray(Ph)[sel], N_VAE), np.asarray(uv)[sel])
        z[s] = T[:64, r[s], col[s]].T
    return z


def _decode(c, z, roots, tbn=None):
    import torch
    tbn = torch.from_numpy(c.root_tbn(roots)[0] if tbn is None else tbn).to(c.dev)
    root = torch.from_numpy(roots).to(c.dev)
    return torch.cat([c.decode_torch(z[i:i + CHUNK], tbn[i:i + CHUNK], root[i:i + CHUNK]) for i in range(0, len(z), CHUNK)]).cpu().numpy()


def _vae(P, idx, side, w, rc, heads):
    """the DiffLocks strand VAE: (1 - w) z_own + w (the other hair's latent texture at the root texel) -> decoded (n, 256, 3)"""
    import torch
    c = codec()
    X = _points(P[idx], N_VAE)
    try:
        with torch.no_grad():
            z = c.encode(X, chunk=CHUNK * 4)
            wt = torch.from_numpy(w[idx]).to(c.dev)[:, None]
            return _decode(c, (1 - wt) * z + wt * _other(c, side[idx], rc[idx], heads), X[:, 0])
    finally:
        torch.cuda.empty_cache()


def _aligned(P, idx, side, w, root_uv, heads, az, protect, info):
    """as _vae, both strands turned to one root direction first (strokeapp.alignmix); az: seamflow.azimuths (flow target) or
    None (mean); strands with w = 0 are only turned -> (n, 256, 3). info["align"]: the turns"""
    import torch
    from strokeapp import alignmix as al, fusion
    c, rc = codec(), _texels(root_uv[idx])
    X, w = _points(P[idx], N_VAE).astype(np.float64), w[idx].astype(np.float64)
    fr = fusion.scalp_maps()["frame"][rc[:, 0], rc[:, 1]]
    n, m = fr[:, :, 2], np.flatnonzero(w > 0)
    try:
        with torch.no_grad():
            Y = X.copy()
            if len(m):
                tbn = c.root_tbn(X[m, 0].astype(np.float32))[0]
                Y[m] = _decode(c, _other(c, side[idx][m], rc[m], heads), X[m, 0].astype(np.float32), tbn)
            ax, ay, field = al.azimuth(X, fr), al.azimuth(Y, fr), None
            if az is not None:
                V, fx, fy, ok = (a[idx] for a in az)
                field = V, fx, np.where(w > 0, fy, fx), ok[:, 0] & (ok[:, 1] | (w <= 0))
            a, b = al.turns(ax, ay, w, field)
            before = al.wrap(ay - ax)
            psi = (1 - w) * a + w * b
            if field is not None:                                     # the common turn: at most MAX_TURN, a protected strand less of it
                k = psi if al.MAX_TURN is None else np.clip(psi, -al.MAX_TURN, al.MAX_TURN)
                k = psi - k * (1 if protect is None else 1 - protect[idx])
                a, b, psi = a - k, b - k, psi - k
            Z = al.turn(X, n, a)
            if len(m):
                zx = c.encode(Z[m].astype(np.float32), chunk=CHUNK * 4)
                zy = c.encode(al.turn(Y[m], n[m], b[m]).astype(np.float32), chunk=CHUNK * 4)
                wt = torch.from_numpy(w[m].astype(np.float32)).to(c.dev)[:, None]
                Z[m] = _decode(c, (1 - wt) * zx + wt * zy, X[m, 0].astype(np.float32), tbn)
            Z = al.fade(Z, n, psi, al.BEND)
    finally:
        torch.cuda.empty_cache()
    deg = lambda x: round(float(np.rad2deg(np.median(np.abs(x)))), 1) if len(x) else 0.0  # noqa: E731
    info["align"] = dict(target="mean" if az is None else "flow", bend=al.BEND, n_only_turned=int(len(idx) - len(m)),
                         between=deg(before[m]), turn=deg(psi),
                         n_cut=int((np.abs(psi) > al.MAX_TURN - 1e-6).sum()) if al.MAX_TURN and field is not None else 0)
    return Z.astype(np.float32)
