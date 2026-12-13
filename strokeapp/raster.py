"""Fast strand preview (no Blender): rasterize a hair once per view into a strand-id map + per-pixel shading, then
recolor it for any labeling in a few ms. Used by the interactive app (strokeapp.app) to show results in real time.

Camera / body / crop = the synthetic render scene (recon.geometry), so the front view (yaw 0) lines up with the
model's crop image. Other views orbit the camera around the hair (yaw about the vertical axis, pitch about x).

    v = view(positions, yaw=30)                 # dict(ids (H, W) int32: strand id, -1 none, -2 body; diff, spec, body)
    rgb = shade(v, albedo_per_strand)           # (H, W, 3) uint8
"""
from __future__ import annotations

import math
import os

import numpy as np

from recon import crop, geometry as geo

NONE_ID, BODY_ID = -1, -2
LIGHT = np.array([-0.35, 0.55, 1.0])
_NB = None


def _numba():
    import numba

    @numba.njit(cache=True, nogil=True)
    def lines(Z, I, T, uvd, cam, ids):
        H, W = Z.shape
        S, P = uvd.shape[0], uvd.shape[1]
        for s in range(S):
            sid = ids[s]
            for i in range(P - 1):
                x0, y0, z0 = uvd[s, i]
                x1, y1, z1 = uvd[s, i + 1]
                if z0 <= 0 or z1 <= 0:
                    continue
                tx = cam[s, i + 1, 0] - cam[s, i, 0]
                ty = cam[s, i + 1, 1] - cam[s, i, 1]
                tz = cam[s, i + 1, 2] - cam[s, i, 2]
                tn = math.sqrt(tx * tx + ty * ty + tz * tz) + 1e-12
                n = int(max(abs(x1 - x0), abs(y1 - y0)) * 1.5) + 1
                for j in range(n + 1):
                    t = j / n
                    px = int(round(x0 + t * (x1 - x0)))
                    py = int(round(y0 + t * (y1 - y0)))
                    if px < 0 or py < 0 or px >= W or py >= H:
                        continue
                    z = z0 + t * (z1 - z0)
                    if z < Z[py, px]:
                        Z[py, px] = z
                        I[py, px] = sid
                        T[py, px, 0] = tx / tn
                        T[py, px, 1] = ty / tn
                        T[py, px, 2] = tz / tn
    return lines


def _rot(yaw, pitch):
    a, b = math.radians(yaw), math.radians(pitch)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return Rx @ Rz


def view(positions, yaw=0.0, pitch=0.0, out=512, n_points=64, body=True, center=None, keep_z=False, camera=None):
    """positions (S, P, 3) dataset_raw -> the hair seen from the front camera orbited by (yaw, pitch) degrees, in
    synthetic crop space (out x out). Strand ids index `positions`.
    camera: (loc, R, k) instead (e.g. stroke.views.camera(yaw), the orbit camera of the training views; yaw / pitch
    are then ignored): the scene is not rotated, the camera moves."""
    from highlighting.generate_from_3D_models.initial_masks_generation import money_piece_filter as mpf
    global _NB
    if _NB is None:
        _NB = _numba()
    sc = geo.scene()
    cam_ = sc["front"] if camera is None else camera
    loc, R, k = cam_
    box = crop.synth_box()
    pi = geo.point_index(min(n_points, positions.shape[1]), positions.shape[1])
    Pw = mpf.hair_world(positions[:, pi], sc)
    c0 = Pw[:, 0].mean(0) if center is None else center
    M = _rot(yaw, pitch) if camera is None else np.eye(3)

    def to_crop(Xw):
        X = (Xw - c0) @ M.T + c0
        uvd = mpf.project(X, cam_, geo.RES)
        uvd[..., :2] = crop.to_crop(uvd[..., :2], box, out)
        return X, uvd

    Z = np.full((out, out), np.inf)
    I = np.full((out, out), NONE_ID, np.int32)
    T = np.zeros((out, out, 3), np.float32)
    if body:
        if mpf._NB is None:
            mpf._NB = mpf._numba()
        L = np.zeros((out, out), np.uint8)
        _, uvb = to_crop(sc["verts"])
        mpf._NB[0](Z, L, uvb, sc["faces"], np.uint8(1))
        I[L == 1] = BODY_ID
    X, uvd = to_crop(Pw)
    cam = ((X - loc) @ R).astype(np.float64)
    _NB(Z, I, T, uvd, cam, np.arange(len(positions), dtype=np.int32))
    # Kajiya-Kay hair shading in camera space (view = +z toward the camera)
    Ld = LIGHT / np.linalg.norm(LIGHT)
    H_ = (Ld + np.array([0, 0, 1.0]))
    H_ /= np.linalg.norm(H_)
    tl = T @ Ld
    th = T @ H_
    diff = np.sqrt(np.clip(1 - tl ** 2, 0, 1)).astype(np.float32)
    spec = (np.sqrt(np.clip(1 - th ** 2, 0, 1)) ** 60).astype(np.float32)
    # body: normal from the depth gradient (depth per pixel scaled to ~pixel units)
    bshade = np.zeros((out, out), np.float32)
    bm = I == BODY_ID
    if bm.any():
        Zb = np.where(np.isfinite(Z), Z, np.nan)
        px_world = np.nanmedian(Zb[bm]) / (k * geo.RES) * box[2] / geo.RES * geo.RES / out
        gy, gx = np.gradient(np.nan_to_num(Zb, nan=np.nanmax(Zb[bm])) / px_world)
        n = np.stack([gx, -gy, np.ones_like(gx)], -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        bshade = np.clip(n @ Ld, 0, 1).astype(np.float32)
    v = dict(ids=I, diff=diff, spec=spec, body=bshade, yaw=yaw, pitch=pitch)
    if keep_z:
        v["Z"] = Z
    return v


# ---------------------------------------------------------------- bald head with the scalp texture (fusion masks)
SCALP_PLY = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                         "NCKU_3D_hair_reconstruction", "data_loader", "difflocks_bodydata", "scalp.ply")
_SCALP = None
_NB_UV = None


def scalp_mesh():
    """DiffLocks scalp mesh (a part of the body mesh): verts (V, 3) in strand coordinates, faces (F, 3), texture
    coordinates (V, 2) = (row, col) / 256 of the scalp texture (texel = ((1 - t) * res, s * res))"""
    global _SCALP
    if _SCALP is None:
        with open(SCALP_PLY, "rb") as f:
            head = b""
            while not head.endswith(b"end_header\n"):
                head += f.readline()
            lines = head.decode().splitlines()
            nv = int(next(x for x in lines if x.startswith("element vertex")).split()[-1])
            nf = int(next(x for x in lines if x.startswith("element face")).split()[-1])
            props = [x.split()[-1] for x in lines if x.startswith("property float")]
            v = np.frombuffer(f.read(nv * 4 * len(props)), "<f4").reshape(nv, len(props))
            fc = np.frombuffer(f.read(nf * 13), np.uint8).reshape(nf, 13)
        assert (fc[:, 0] == 3).all(), "scalp.ply: triangles only"
        faces = fc[:, 1:].copy().view("<u4").reshape(nf, 3).astype(np.int64)
        s_, t_ = v[:, props.index("s")], v[:, props.index("t")]
        _SCALP = dict(verts=np.ascontiguousarray(v[:, :3], np.float32), faces=faces,
                      tex=np.stack([1.0 - t_, s_], 1).astype(np.float64))
    return _SCALP


def _numba_uv():
    import numba

    @numba.njit(cache=True, nogil=True)
    def tris_uv(Z, T, uvd, faces, tex, bias):
        """triangles in front of (or within `bias` behind) the depth buffer Z: per pixel interpolated tex coords
        into T (H, W, 2), -1 elsewhere; Z is not updated (the mesh is drawn as a decal on the body)"""
        H, W = Z.shape
        for f in range(faces.shape[0]):
            a, b, c = faces[f, 0], faces[f, 1], faces[f, 2]
            x0, y0, z0 = uvd[a]
            x1, y1, z1 = uvd[b]
            x2, y2, z2 = uvd[c]
            if z0 <= 0 or z1 <= 0 or z2 <= 0:
                continue
            den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(den) < 1e-12:
                continue
            xa = max(int(math.floor(min(x0, x1, x2))), 0)
            xb = min(int(math.ceil(max(x0, x1, x2))), W - 1)
            ya = max(int(math.floor(min(y0, y1, y2))), 0)
            yb = min(int(math.ceil(max(y0, y1, y2))), H - 1)
            for py in range(ya, yb + 1):
                for px in range(xa, xb + 1):
                    w0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / den
                    w1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / den
                    w2 = 1.0 - w0 - w1
                    if w0 < -1e-6 or w1 < -1e-6 or w2 < -1e-6:
                        continue
                    z = w0 * z0 + w1 * z1 + w2 * z2
                    if z <= Z[py, px] + bias:
                        T[py, px, 0] = w0 * tex[a, 0] + w1 * tex[b, 0] + w2 * tex[c, 0]
                        T[py, px, 1] = w0 * tex[a, 1] + w1 * tex[b, 1] + w2 * tex[c, 1]
    return tris_uv


_CENTER = None


def head_center():
    """world-space rotation center for views of different hairs / the bald head (scalp mesh center)"""
    from highlighting.generate_from_3D_models.initial_masks_generation import money_piece_filter as mpf
    global _CENTER
    if _CENTER is None:
        _CENTER = mpf.hair_world(scalp_mesh()["verts"][None], geo.scene())[0].mean(0)
    return _CENTER


def head_view(yaw=0.0, pitch=0.0, out=512, bias=0.3):
    """the bald body from the orbited front camera (as view()): dict(ids (BODY_ID / NONE_ID), body shading,
    tex (H, W, 2) scalp texture coordinates (row, col) / 256 where the scalp is seen, -1 elsewhere).
    bias: depth tolerance in world units (the scalp mesh lies on the body surface)"""
    from highlighting.generate_from_3D_models.initial_masks_generation import money_piece_filter as mpf
    global _NB_UV
    if _NB_UV is None:
        _NB_UV = _numba_uv()
    m = scalp_mesh()
    v = view(np.zeros((0, 2, 3), np.float32), yaw, pitch, out, center=head_center(), keep_z=True)
    sc = geo.scene()
    M = _rot(yaw, pitch)
    c0 = head_center()
    X = (mpf.hair_world(m["verts"][None], sc)[0] - c0) @ M.T + c0
    uvd = mpf.project(X, sc["front"], geo.RES)
    uvd[..., :2] = crop.to_crop(uvd[..., :2], crop.synth_box(), out)
    T = np.full((out, out, 2), -1.0)
    _NB_UV(v.pop("Z"), T, np.ascontiguousarray(uvd, np.float64), m["faces"], m["tex"], float(bias))
    v["tex"] = T
    return v


def shade_head(v, tex_rgb, alpha=0.85, bg=(236, 236, 240), body_rgb=(0.55, 0.45, 0.38), gamma=2.2):
    """head_view + (256, 256, 3) float linear RGB texture (NaN = no color: skin) -> (H, W, 3) uint8"""
    out = shade(v, np.zeros((0, 3), np.float32), bg, body_rgb, gamma).astype(np.float32) / 255.0
    out = out ** gamma
    T = v["tex"]
    on = T[..., 0] >= 0
    res = tex_rgb.shape[0]
    rc = np.clip(np.floor(T[on] * res).astype(np.int64), 0, res - 1)
    col = tex_rgb[rc[:, 0], rc[:, 1]]
    ok = np.isfinite(col).all(1)
    lit = 0.35 + 0.65 * v["body"][on][:, None]
    px = out[on]
    px[ok] = (1 - alpha) * px[ok] + alpha * col[ok] * lit[ok]
    out[on] = px
    return (np.clip(out, 0, 1) ** (1 / gamma) * 255).astype(np.uint8)


def two_heads(imgs, labels=("A", "B"), keep=0.5):
    """side by side bald-head renders (each (H, W, 3)): the central `keep` of each width, labeled -> (H, W', 3)"""
    import cv2
    out = []
    for im, lab in zip(imgs, labels):
        w = im.shape[1]
        a = int(round(w * (1 - keep) / 2))
        c = np.ascontiguousarray(im[:, a:w - a])
        cv2.putText(c, lab, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (40, 40, 40), 2, cv2.LINE_AA)
        out.append(c)
    return np.concatenate(out, 1)


def strand_jitter(n, seed=0):
    """per-strand brightness variation (so neighboring strands read as strands)"""
    return np.random.default_rng(seed).uniform(0.8, 1.15, n).astype(np.float32)


def shade(v, albedo, bg=(236, 236, 240), body_rgb=(0.55, 0.45, 0.38), gamma=2.2):
    """albedo (S, 3) float linear RGB [0, 1] per strand -> (H, W, 3) uint8 (display gamma); bg in display sRGB"""
    I = v["ids"]
    out = np.empty(I.shape + (3,), np.float32)
    out[:] = (np.float32(bg) / 255.0) ** gamma
    h = I >= 0
    a = albedo[I[h]]
    d, s = v["diff"][h, None], v["spec"][h, None]
    out[h] = a * (0.30 + 0.75 * d) + s * (0.25 + 0.35 * a)
    b = I == BODY_ID
    out[b] = np.float32(body_rgb) * (0.35 + 0.65 * v["body"][b, None])
    return (np.clip(out, 0, 1) ** (1 / gamma) * 255).astype(np.uint8)
