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


def blend(P, side, root_uv, heads, mask, region, sigma=SIGMA, log=print):
    """P (N, K, 3) the fused strands, side (N,) bool: True = from the hair where mask is 1; root_uv (N, 2);
    heads: [(positions, root_uv)] of both hairs before the cut, [mask 0's, mask 1's]; mask / region (256, 256) bool
    -> (positions (N, K, 3), info)"""
    import torch
    t0 = time.time()
    side, K = np.asarray(side, bool), P.shape[1]
    M = soft_mask(mask, region, sigma)
    rc = _texels(root_uv)
    m1 = M[rc[:, 0], rc[:, 1]]
    w = np.where(side, 1 - m1, m1)                            # weight of the other hair
    idx = np.flatnonzero(w > 0)
    info = dict(sigma=float(sigma), n=int(len(P)), n_changed=0, ms=0)
    if not len(idx) or any(not len(h[0]) for h in heads):
        log("latent blend: no seam -> unchanged")
        return P, info
    c = codec()
    X = _points(P[idx], N_VAE)
    try:
        with torch.no_grad():
            z = c.encode(X, chunk=CHUNK * 4)
            mix = z.clone()
            r, col = (torch.from_numpy(rc[idx, i]).to(c.dev) for i in range(2))
            wt = torch.from_numpy(w[idx]).to(c.dev)[:, None]
            for i, (Ph, uv) in enumerate(heads):
                s = torch.from_numpy(side[idx] != bool(i)).to(c.dev)          # strands of the other hair
                if not bool(s.any()):
                    continue
                sel = c.pick_index(_texels(uv))                                # one strand per texel, as the training data
                T, _ = c.hair_to_texture(_points(np.asarray(Ph)[sel], N_VAE), np.asarray(uv)[sel])
                mix[s] = (1 - wt[s]) * z[s] + wt[s] * T[:64, r[s], col[s]].T
            tbn = torch.from_numpy(c.root_tbn(X[:, 0])[0]).to(c.dev)
            root = torch.from_numpy(X[:, 0]).to(c.dev)
            Y = torch.cat([c.decode_torch(mix[i:i + CHUNK], tbn[i:i + CHUNK], root[i:i + CHUNK])
                           for i in range(0, len(idx), CHUNK)]).cpu().numpy()
    finally:
        torch.cuda.empty_cache()
    out = np.array(P, np.float32)
    Y = _points(Y, K)
    Y[:, 0] = P[idx, 0]
    from strokeapp import headfix
    before = int((headfix.depth(Y) > headfix.DEEP).sum())
    Y, _ = headfix.replace_through(Y, P[idx])
    Y, _ = headfix.push_out(Y)
    out[idx] = Y
    info.update(n_changed=int(len(idx)), through_head=[before, int((headfix.depth(Y) > headfix.DEEP).sum())], ms=round(1000 * (time.time() - t0)))
    log(f"latent blend: sigma {sigma:g}, {len(idx)} of {len(P)} strands changed, "
        f"through the head {before} -> {info['through_head'][1]} ({info['ms']} ms)")
    return out, info
