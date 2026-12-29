"""Spaces in which a strand is merged with the other hair's strand at its root (strokeapp.latent.blend), next to the
DiffLocks strand VAE: the growth direction kept apart from the rest of the strand where the space allows it.

    Z = merge(space, X, Y, w, frame, detail="own")       # X own strands, Y the other hair's (rooted at X's roots), w (S,)

SPACES (w = the other hair's share, from the Gaussian mask / seamflow's weights):
  difflocks  the DiffLocks strand VAE (latent.blend's own path, not here): (1 - w) z_own + w z_other, one 64-d latent
  align_mean, align_flow  the same latent, but both strands first turned about the scalp normal to one root direction
             (the weighted middle / the seam-smoothed flow) and encoded again (strokeapp.alignmix; not here either)
  rotate     the own strand turned rigidly about the scalp normal at its root by w x (the other's growth direction - its own,
             in the tangent plane): the shape is kept, only the growth direction changes (a baseline)
  backbone   coarse backbone + local residual (HairGPT, Luo et al. 2026, eq. 2-4; Perm's canonical space phi is the same
             idea): backbone = the segment vectors low-passed to K_GEO DCT coefficients and integrated; residual
             r_j = F_j^T (p_j - c_j) / sigma_j in a parallel-transport frame F_j along the backbone (started from the scalp
             normal, so both hairs' frames agree), sigma_j the local segment length -> invariant to the strand's rotation
             and scale, exact. Merge: the backbone's unit segment directions slerped by w (opposite directions do not
             cancel), its segment lengths lerped; the residual the own one (detail = own: curl / wave kept) or lerped (mix)
  perm       Perm's strand codec (frequency-domain PCA, 64 coefficients, ../perm/src/models/strand_codec.py, in Perm's head
             coordinates): the first RAW = 10 (Perm's guide channels, low frequency) lerped by w, the other 54 the own ones
             (detail = own) or lerped too (mix). Linear: no separation of direction and shape beyond the frequency split;
             strands pass through the 64-coefficient PCA (its reconstruction error stays even where w is small)

Strands are resampled to N points by arc length (both to the same N, root first) and back by the caller.
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np

SPACES = ("difflocks", "align_mean", "align_flow", "rotate", "backbone", "perm")
DETAILS = ("own", "mix")
N = 100                          # points per strand in rotate / backbone / perm (Perm's)
K_GEO = 4                        # DCT coefficients of the backbone (HairGPT's K_geo)
REACH = 0.03                     # m: growth direction = root -> this far along the strand (as seamflow)
RAW = 10                         # Perm's guide (low-rank) coefficients
HERE = os.path.dirname(os.path.abspath(__file__))
CODEC = os.path.join(os.path.dirname(HERE), "data", "app", "perm_codec.npz")
_PC = None


def opts(space=None, detail=None):
    space, detail = space or "difflocks", detail or "own"
    if space not in SPACES:
        raise ValueError(f"space: one of {SPACES}")
    if detail not in DETAILS:
        raise ValueError(f"detail: one of {DETAILS}")
    return dict(space=space, detail=detail)


# ---------------------------------------------------------------- helpers
def _unit(v, eps=1e-12):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + eps)


def _rotate(v, axis, ang):
    """Rodrigues: v (..., 3) about unit axis (..., 3) by ang (...)"""
    c, s = np.cos(ang)[..., None], np.sin(ang)[..., None]
    return v * c + np.cross(axis, v) * s + axis * (axis * v).sum(-1, keepdims=True) * (1 - c)


def _slerp(a, b, w, fallback):
    """unit a, b (..., 3), w (...) in [0, 1]; opposite vectors turn about the fallback axis (unit, perpendicular to a)"""
    d = np.clip((a * b).sum(-1), -1, 1)
    th = np.arccos(d)
    ax = np.cross(a, b)
    n = np.linalg.norm(ax, axis=-1, keepdims=True)
    ax = np.where(n > 1e-6, ax / np.maximum(n, 1e-12), fallback)
    return _rotate(a, ax, w * th)


def _perp(v, n):
    """unit vector perpendicular to v (..., 3), as close to n as possible (n parallel to v: any perpendicular)"""
    p = n - (n * v).sum(-1, keepdims=True) * v
    alt = np.cross(v, np.where(np.abs(v[..., :1]) < 0.9, [1.0, 0, 0], [0, 1.0, 0]))
    return _unit(np.where(np.linalg.norm(p, axis=-1, keepdims=True) > 1e-6, p, alt))


def growth(P, reach=REACH):
    """(S, 3) unit direction root -> the point `reach` along each strand"""
    seg = np.linalg.norm(np.diff(P, axis=1), axis=-1)
    cum = np.cumsum(seg, 1)
    j = np.where((cum >= reach).any(1), (cum >= reach).argmax(1) + 1, P.shape[1] - 1)
    return _unit(P[np.arange(len(P)), j] - P[:, 0])


# ---------------------------------------------------------------- rotate
def _merge_rotate(X, Y, w, frame):
    n = frame[:, :, 2]
    a = [np.arctan2(*(np.einsum("sji,sj->si", frame, growth(Q))[:, [1, 0]].T)) for Q in (X, Y)]   # angle in (row, col)
    d = (a[1] - a[0] + np.pi) % (2 * np.pi) - np.pi
    return X[:, :1] + _rotate(X - X[:, :1], n[:, None], (w * d)[:, None])


# ---------------------------------------------------------------- backbone (HairGPT eq. 2-4)
def _frames(c, n0):
    """parallel-transport frames along the backbone points c (S, N, 3), started with n0 (S, 3) -> F (S, N, 3, 3) columns
    (tangent, normal, binormal), sigma (S, N)"""
    seg = np.diff(c, axis=1)
    L = np.linalg.norm(seg, axis=-1)
    t = _unit(seg)
    for j in range(1, t.shape[1]):                                  # zero-length segments: the previous tangent
        z = L[:, j] < 1e-9
        t[z, j] = t[z, j - 1]
    t = np.concatenate([t, t[:, -1:]], 1)                           # per point: its outgoing segment (last: incoming)
    nv = np.empty_like(t)
    nv[:, 0] = _perp(t[:, 0], n0)
    for j in range(1, t.shape[1]):
        a, b = t[:, j - 1], t[:, j]
        ax = np.cross(a, b)
        s = np.linalg.norm(ax, axis=-1)
        ang = np.arctan2(s, (a * b).sum(-1))
        v = np.where((s > 1e-9)[:, None], _rotate(nv[:, j - 1], ax / np.maximum(s, 1e-12)[:, None], ang), nv[:, j - 1])
        nv[:, j] = _perp(b, v)
    F = np.stack([t, nv, np.cross(t, nv)], -1)
    sig = np.empty(L.shape[:1] + (L.shape[1] + 1,))
    sig[:, 1:-1] = 0.5 * (L[:, :-1] + L[:, 1:])
    sig[:, 0], sig[:, -1] = L[:, 0], L[:, -1]
    return F, np.maximum(sig, 1e-9)


def decompose(P, n0, k=K_GEO):
    """P (S, N, 3) -> backbone segment vectors (S, N - 1, 3), residual (S, N, 3) (HairGPT eq. 2-4)"""
    from scipy.fft import dct, idct
    V = np.diff(P, axis=1)
    C = dct(V, axis=1, norm="ortho")
    C[:, k:] = 0
    v = idct(C, axis=1, norm="ortho")
    c = compose_backbone(P[:, 0], v)
    F, sig = _frames(c, n0)
    r = np.einsum("snji,snj->sni", F, P - c) / sig[..., None]
    return v, r


def compose_backbone(root, v):
    return np.concatenate([root[:, None], root[:, None] + np.cumsum(v, 1)], 1)


def recompose(root, v, r, n0):
    c = compose_backbone(root, v)
    F, sig = _frames(c, n0)
    return c + np.einsum("snij,snj->sni", F, r * sig[..., None])


def _merge_backbone(X, Y, w, frame, detail):
    n0 = frame[:, :, 2]
    vx, rx = decompose(X, n0)
    vy, ry = decompose(Y, n0)
    lx, ly = np.linalg.norm(vx, axis=-1), np.linalg.norm(vy, axis=-1)
    ux, uy = _unit(vx), _unit(vy)
    W = w[:, None]
    u = _slerp(ux, uy, np.broadcast_to(W, lx.shape), np.broadcast_to(n0[:, None], ux.shape))
    v = u * ((1 - W) * lx + W * ly)[..., None]
    r = rx if detail == "own" else (1 - W[..., None]) * rx + W[..., None] * ry
    return recompose(X[:, 0], v, r, n0)


# ---------------------------------------------------------------- perm
def perm_codec():
    """Perm's strand codec (mean_shape (50, 6), blend_shapes (64, 50, 6)), taken once from its checkpoint (in a process with
    only ../perm/src on the path, as strokeapp.perm_worker) and cached in data/app/perm_codec.npz"""
    global _PC
    if _PC is None:
        if not os.path.isfile(CODEC):
            from strokeapp import perm
            os.makedirs(os.path.dirname(CODEC), exist_ok=True)
            code = ("import sys, types, numpy as np; sys.path.insert(0, '.'); sys.modules.setdefault('requests', types.ModuleType('requests'))\n"
                    "import dnnlib, legacy\n"
                    "f = dnnlib.util.open_url('../hair_models/perm_v1.0/vae-res-texture.pkl')\n"
                    "G = legacy.load_network_pkl(f)['G']; c = G.strand_codec\n"
                    f"np.savez({CODEC!r}, mean_shape=c.mean_shape[0].numpy(), blend_shapes=c.blend_shapes.numpy(), raw=G.raw_channels)\n")
            subprocess.run([sys.executable, "-c", code], cwd=os.path.join(perm.PERM, "src"), check=True,
                           env=dict(os.environ, PYTHONPATH=""), stdout=subprocess.DEVNULL)
        d = np.load(CODEC)
        _PC = d["mean_shape"].astype(np.float64), d["blend_shapes"].astype(np.float64)
    return _PC


def perm_encode(rel):
    """rel (S, 99, 3) points after the root, relative to it, in Perm's coordinates -> (S, 64)"""
    mean, B = perm_codec()
    f = np.fft.rfft(rel, n=N - 1, axis=1, norm="ortho")
    x = np.concatenate([f.real, f.imag], -1) - mean
    return x.reshape(len(x), -1) @ B.reshape(len(B), -1).T


def perm_decode(coeff):
    mean, B = perm_codec()
    x = mean + (coeff @ B.reshape(len(B), -1)).reshape(len(coeff), *mean.shape)
    return np.fft.irfft(x[..., :3] + 1j * x[..., 3:], n=N - 1, axis=1, norm="ortho")


def _merge_perm(X, Y, w, detail):
    from strokeapp import perm
    s, R, _ = perm.align()
    cx, cy = (perm_encode((Q[:, 1:] - Q[:, :1]) * s @ R.T) for Q in (X, Y))
    W = w[:, None]
    c = (1 - W) * cx + W * cy
    if detail == "own":
        c[:, RAW:] = cx[:, RAW:]
    rel = perm_decode(c) @ R / s
    return np.concatenate([X[:, :1], X[:, :1] + rel], 1)


# ---------------------------------------------------------------- entry
def merge(space, X, Y, w, frame, detail="own"):
    """X, Y (S, N, 3) own / other strands, both rooted at X's roots; w (S,) the other's share; frame (S, 3, 3) the scalp
    frame at the roots (columns: row direction, col direction, normal) -> (S, N, 3)"""
    X, Y, w = np.asarray(X, np.float64), np.asarray(Y, np.float64), np.asarray(w, np.float64)
    if space == "rotate":
        return _merge_rotate(X, Y, w, frame)
    if space == "backbone":
        return _merge_backbone(X, Y, w, frame, detail)
    if space == "perm":
        return _merge_perm(X, Y, w, detail)
    raise ValueError(f"merge: space {space}")
