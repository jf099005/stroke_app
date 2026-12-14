"""The baseline "base(kung)": the fusion of ../NCKU_3D_hair_reconstruction/inference/img2hair_kung_mul2.py (run_kung), run
with this app's fusion mask. Its own functions are called (imported, not modified, not re-implemented), with run_kung's
arguments and in its order:

    align_hairline_by_shifting(shift_pixels=20, soften_sigma=3, noise_std=0.08)
    scalp_texture_blending     T = (1 - M) T_0 + M T_1, latents and density; M = the mask blurred with sigma 9
    sample_strands_from_scalp_with_density(nr_chunks=50, upsample_multiplier=3)   (as its Decode_to_3D_hair)

So every strand of the result is new: roots sampled from the blended density, decoded from the blended texture. Nothing
of this app's is added (no mask normalization at the hairline, no head repair).

    r = run(T0, T1, mask)      # T (65, 256, 256) torch, mask (256, 256) bool, 1 = T1
    T, kind = texture(hair)    # a hair's scalp texture

What cannot be the same: there T_0 / T_1 come from two photos through the diffusion model. A DiffLocks hair folder keeps
exactly that texture (scalp_texture.npz), used as it is; any other hair (HairCS, dataset GT, moved strands on /drag) is
encoded with the strand VAE (kind = "encoded"). The random numbers are seeded, so the same input gives the same result.
"""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import types

import numpy as np
from PIL import Image

from strokeapp import latent

RES = 256
SIGMA = 9.0                     # scalp_texture_blending's BLUR_SIGMA_VALUE (fixed there; only for display here)
TEX_TOL = 1e-3                  # m: scalp_texture.npz belongs to the strands when it decodes to them within this
_LOCK = threading.Lock()
_MOD = None


def module():
    """img2hair_kung_mul2 (its import switches autograd off for the thread: restored)"""
    global _MOD
    with _LOCK:
        if _MOD is None:
            import torch
            latent.codec()                                       # models/, utils/, data_loader/ on sys.path
            from strokeapp import fusion
            d = os.path.join(fusion.WORKSPACE, "NCKU_3D_hair_reconstruction", "inference")
            if d not in sys.path:
                sys.path.append(d)
            g = torch.is_grad_enabled()
            try:
                import img2hair_kung_mul2 as m
            finally:
                torch.set_grad_enabled(g)
            _MOD = m
        return _MOD


def encode(positions, root_uv):
    """strands -> (65, 256, 256) scalp texture as the diffusion model's output (latents + density)"""
    import torch
    c = latent.codec()
    uv = np.asarray(root_uv)
    sel = c.pick_index(latent._texels(uv))                       # one strand per texel, as the training data
    with torch.no_grad():
        T, _ = c.hair_to_texture(latent._points(np.asarray(positions)[sel], latent.N_VAE), uv[sel])
    return T.float()


def texture(hair):
    """-> ((65, 256, 256) torch, "diffusion" = the folder's own scalp_texture.npz | "encoded")"""
    import torch
    c = latent.codec()
    f = os.path.join(os.path.dirname(hair.info.get("file") or ""), "scalp_texture.npz")
    if hair.info.get("file") and os.path.exists(f) and hair.positions.shape[1] == latent.N_VAE:
        x = np.load(f)["scalp_texture"].astype(np.float32)
        if x.shape == (1, 65, RES, RES):
            i = np.linspace(0, len(hair.positions) - 1, 200).astype(np.int64)
            rc = latent._texels(hair.root_uv[i])
            T = torch.from_numpy(x[0]).to(c.dev)
            P = c.decode(T[:64, rc[:, 0], rc[:, 1]].T, hair.root_uv[i])
            if np.abs(P - hair.positions[i]).max() < TEX_TOL:
                return T, "diffusion"
    return encode(hair.positions, hair.root_uv), "encoded"


def clip_density(T, T0, area):
    """T with density 0 outside T0's hair (density > 0.5) and area (256, 256) bool"""
    import torch
    keep = (T0[-1] > 0) | torch.from_numpy(np.asarray(area, bool)).to(T.device)
    T = T.clone()
    T[-1][~keep] = -latent.codec().sigma_data                    # density d is stored as (d - 0.5) * 2 sigma_data
    return T


def run(T0, T1, mask, seed=0):
    """-> dict(positions (N, 256, 3), root_uv (N, 2), weight (N,) = the blurred mask at each root = T_1's share,
    M (256, 256) the blurred mask)"""
    import torch
    k, c = module(), latent.codec()
    d = types.SimpleNamespace(model_config=dict(sigma_data=c.sigma_data))      # all the blending reads of DiffLocksInference
    flat = [torch.full((1, 3, RES, RES), v, device=c.dev) for v in (0.0, 1.0)]  # color maps 0 / 1: blended = the blurred mask
    try:
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(seed)
            os.makedirs(os.path.join(tmp, "masks"))                             # as run_kung: it writes its mask there
            mp = os.path.join(tmp, "mask.png")                                  # it reads the mask from a file
            Image.fromarray(np.asarray(mask, bool).astype(np.uint8) * 255).save(mp)
            Ts = k.align_hairline_by_shifting([T0[None], T1[None]], None, shift_pixels=20, soften_sigma=3.0, noise_std=0.08)
            tex, dens, M = k.scalp_texture_blending(Ts, flat, [mp], tmp, d)
            P, _, uv = k.sample_strands_from_scalp_with_density(
                tex, dens, c.codec, normalization_dict=c.norm, scalp_mesh_data=c.scalp,
                tbn_space_to_world_func=k.tbn_space_to_world, nr_chunks=50, upsample_multiplier=3)
            P, uv, M = (np.asarray(x.detach().cpu().numpy(), np.float32) for x in (P, uv, M[0, 0]))
    finally:
        torch.cuda.empty_cache()
    rc = latent._texels(uv)
    return dict(positions=P, root_uv=uv, weight=M[rc[:, 0], rc[:, 1]], M=M)
