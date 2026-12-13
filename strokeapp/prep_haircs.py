"""HairCS special hairstyles (braid / ponytail / bun / twintails / double bun) as app hair folders.

Source: HairCS/special_picks/difflocks/<name>.npz (key P (S, 64, 3) float16), already converted to the DiffLocks frame
(scalp-first similarity + piecewise warp, roots on DiffLocks scalp.ply; see HairCS/alignment/convert_all.py).
Each folder gets what hairsrc.load needs:
    strands.npz   positions (S, 256, 3) float16 (resampled by arc length: the model inputs index 256-point strands), root_uv (S, 2) scalp-texture (row, col) / 256, root_normal (S, 3)
    front.png     Blender mono render (stroke_highlight render_mono settings: optical_rgb, one base color)
    crop.json     synthetic = true, source = front.png  (hairsrc crops it with the synthetic box)

    bash run.sh ... is not needed:  PYTHONPATH as run.sh, then  python -m strokeapp.prep_haircs [--only braid_00299] [--force]
Resumable (a folder with crop.json is done). Renders on the GPU (~1-2 min each).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import numpy as np
from scipy.spatial import cKDTree

from strokeapp import hairsrc, raster

SRC = "/media/kyh/新增磁碟區/P76154862/HairCS/special_picks"
OUT = os.path.join(hairsrc.APP_DATA, "haircs_special")
BASE_RGB = (0.17, 0.104, 0.057)        # brown, a render_mono base color


def _closest_on_tri(p, a, b, c):
    """closest point on triangles (Ericson 5.1.5) -> barycentrics (..., 3); p, a, b, c (..., 3)"""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    den = va + vb + vc
    v, w = vb / (den + 1e-30), vc / (den + 1e-30)
    bc = np.stack([1 - v - w, v, w], -1)
    done = np.zeros(d1.shape, bool)

    def put(m, x):
        nonlocal done
        m = m & ~done
        bc[m] = x[m] if np.ndim(x) > 1 else x
        done |= m
    put((d1 <= 0) & (d2 <= 0), np.array([1.0, 0, 0]))
    put((d3 >= 0) & (d4 <= d3), np.array([0, 1.0, 0]))
    put((d6 >= 0) & (d5 <= d6), np.array([0, 0, 1.0]))
    t = d1 / (d1 - d3 + 1e-30)
    put((vc <= 0) & (d1 >= 0) & (d3 <= 0), np.stack([1 - t, t, 0 * t], -1))
    t = d2 / (d2 - d6 + 1e-30)
    put((vb <= 0) & (d2 >= 0) & (d6 <= 0), np.stack([1 - t, 0 * t, t], -1))
    t = (d4 - d3) / ((d4 - d3) + (d5 - d6) + 1e-30)
    put((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0), np.stack([0 * t, 1 - t, t], -1))
    return bc


def scalp_attrs(roots, k=12):
    """roots (S, 3) -> root_uv (S, 2) in the scalp texture layout, outward root_normal (S, 3), distance (S,)"""
    m = raster.scalp_mesh()
    V, Fc, tex = m["verts"].astype(np.float64), m["faces"], m["tex"]
    _, cand = cKDTree(V[Fc].mean(1)).query(roots, k)
    A, B, C = (V[Fc[cand, i]] for i in range(3))
    p = roots[:, None, :]
    bc = _closest_on_tri(p, A, B, C)
    q = bc[..., :1] * A + bc[..., 1:2] * B + bc[..., 2:] * C
    j = ((q - p) ** 2).sum(-1).argmin(1)
    r = np.arange(len(roots))
    f, bc, q = Fc[cand[r, j]], bc[r, j], q[r, j]
    uv = (tex[f] * bc[..., None]).sum(1)
    n = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    out = q - V.mean(0)                                   # orient outward (scalp is a cap over the head)
    n *= np.sign((n * out).sum(1, keepdims=True) + 1e-12)
    return uv.astype(np.float32), n.astype(np.float32), np.linalg.norm(q - roots, axis=1)


def resample(P, n=256):
    """(S, p, 3) -> (S, n, 3), uniform in arc length along each strand"""
    seg = np.linalg.norm(np.diff(P, axis=1), axis=2)
    s = np.concatenate([np.zeros((len(P), 1)), np.cumsum(seg, 1)], 1)
    s /= np.maximum(s[:, -1:], 1e-12)
    t = np.linspace(0.0, 1.0, n)
    j = np.clip(np.stack([np.searchsorted(r, t, side="right") - 1 for r in s]), 0, P.shape[1] - 2)
    r = np.arange(len(P))[:, None]
    w = ((t[None] - s[r, j]) / np.maximum(s[r, j + 1] - s[r, j], 1e-12)).clip(0, 1)[..., None]
    return (1 - w) * P[r, j] + w * P[r, j + 1]


def render_meta():
    """median DiffLocks hair radius (optical_rgb only reads hair_profile_radius)"""
    fs = sorted(glob.glob(os.path.join(hairsrc.DATASET, "generated_hairstyles", "*", "metadata.json")))[:200]
    return dict(hair_profile_radius=float(np.median([json.load(open(f))["hair_profile_radius"] for f in fs])))


def prep_one(name, meta, force=False):
    from highlighting.generate_from_3D_models.strands_editing import pipeline as pl
    d = os.path.join(OUT, name)
    if os.path.exists(os.path.join(d, "crop.json")) and not force:
        return "done"
    os.makedirs(d, exist_ok=True)
    P = np.load(os.path.join(SRC, "difflocks", name + ".npz"))["P"].astype(np.float64)
    uv, nrm, dist = scalp_attrs(P[:, 0])
    P = resample(P).astype(np.float16)
    np.savez(os.path.join(d, "strands.npz"), positions=P, root_uv=uv, root_normal=nrm)
    cols = np.broadcast_to(np.float32(BASE_RGB), (len(P), 3)).copy()
    t0, err = time.time(), None
    for dev in (None, "CUDA"):                  # as render_mono: OptiX sometimes crashes on hair
        try:
            pl.render(d, P, np.zeros(len(P), bool), uv, nrm, "optical_rgb", meta, colors=cols, multiview=False,
                      seed=0, device=dev)
            err = None
            break
        except Exception as e:  # noqa: BLE001
            err = str(e)
    for f in ("template.npz", "_hair.npz"):
        if os.path.exists(os.path.join(d, f)):
            os.remove(os.path.join(d, f))
    if err:
        return "FAILED " + err
    json.dump(dict(source=os.path.join(d, "front.png"), synthetic=True, landmarks=None, n_strands=int(len(P)),
                   origin="HairCS " + name + " (special_picks, DiffLocks frame)", base_rgb=BASE_RGB,
                   hair_radius=meta["hair_profile_radius"], root_dist_mm_max=round(float(dist.max()) * 1000, 2)),
              open(os.path.join(d, "crop.json"), "w"), indent=1)
    return f"ok {time.time() - t0:.0f} s, root->scalp max {dist.max() * 1000:.2f} mm"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="redo folders that are already done")
    ap.add_argument("--only", default=None, help="comma-separated names (default: all in special_picks)")
    a = ap.parse_args()
    names = a.only.split(",") if a.only else sorted(os.path.basename(f)[:-4]
                                                    for f in glob.glob(os.path.join(SRC, "difflocks", "*.npz")))
    meta = render_meta()
    print("hair radius", meta, flush=True)
    for n in names:
        print(n, prep_one(n, meta, a.force), flush=True)


if __name__ == "__main__":
    main()
