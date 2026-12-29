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
import threading

import numpy as np

from recon import crop, geometry as geo

NONE_ID, BODY_ID = -1, -2
BG = (0, 0, 0)              # background of every rendered view (display sRGB) = the black of the input images
LIGHT = np.array([-0.35, 0.55, 1.0])
_NB = _NB_ZOOM = None
_ZLOCK = threading.Lock()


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


def _numba_zoom():
    import numba

    @numba.njit(cache=True, nogil=True)
    def lines_zoom(Z, I, T, pos, pi, A, b, k, res, bx, by, scale, width):
        """lines() for a small window of the image, straight from the strand points (no per-point arrays: 1e5 strands x
        256 points): camera coords = A p + b, pixel = window (bx, by, scale) of the res image. width: line width in
        pixels, across the line's major axis"""
        H, W = Z.shape
        c = np.empty((2, 3))
        u = np.empty((2, 2))
        for s in range(pos.shape[0]):
            for i in range(len(pi)):
                c[0], u[0] = c[1], u[1]
                p = pos[s, pi[i]]
                for a in range(3):
                    c[1, a] = A[a, 0] * p[0] + A[a, 1] * p[1] + A[a, 2] * p[2] + b[a]
                z1 = -c[1, 2]
                d = z1 if z1 > 1e-9 else 1e-9
                u[1, 0] = ((0.5 + k * c[1, 0] / d) * res - bx) * scale - 0.5
                u[1, 1] = ((0.5 - k * c[1, 1] / d) * res - by) * scale - 0.5
                z0 = -c[0, 2]
                if i == 0 or z0 <= 0 or z1 <= 0:
                    continue
                x0, y0, x1, y1 = u[0, 0], u[0, 1], u[1, 0], u[1, 1]
                if max(x0, x1) < -width or max(y0, y1) < -width or min(x0, x1) > W + width or min(y0, y1) > H + width:
                    continue
                tx, ty, tz = c[1, 0] - c[0, 0], c[1, 1] - c[0, 1], c[1, 2] - c[0, 2]
                tn = math.sqrt(tx * tx + ty * ty + tz * tz) + 1e-12
                steep = abs(y1 - y0) > abs(x1 - x0)
                n = int(max(abs(x1 - x0), abs(y1 - y0)) * 1.5) + 1
                for j in range(n + 1):
                    t = j / n
                    qx = int(round(x0 + t * (x1 - x0)))
                    qy = int(round(y0 + t * (y1 - y0)))
                    z = z0 + t * (z1 - z0)
                    for o in range(width):
                        px = qx + o - width // 2 if steep else qx
                        py = qy if steep else qy + o - width // 2
                        if px < 0 or py < 0 or px >= W or py >= H:
                            continue
                        if z < Z[py, px]:
                            Z[py, px] = z
                            I[py, px] = s
                            T[py, px, 0] = tx / tn
                            T[py, px, 1] = ty / tn
                            T[py, px, 2] = tz / tn
    return lines_zoom


def _rot(yaw, pitch):
    a, b = math.radians(yaw), math.radians(pitch)
    Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
    return Rx @ Rz


def view(positions, yaw=0.0, pitch=0.0, out=512, n_points=64, body=True, center=None, keep_z=False, camera=None,
         win=None, head=None):
    """positions (S, P, 3) dataset_raw -> the hair seen from the front camera orbited by (yaw, pitch) degrees, in
    synthetic crop space (out x out). Strand ids index `positions`.
    camera: (loc, R, k) instead (e.g. stroke.views.camera(yaw), the orbit camera of the training views; yaw / pitch
    are then ignored): the scene is not rotated, the camera moves.
    win: (x, y, zoom): render only the window of size 1 / zoom centered at (x, y) (fractions of the full image), at the
    same output size, with every strand point and lines ~zoom / 2 px wide
    head: "perm" = Perm's head (perm_head) under the hair instead of the DiffLocks body"""
    from highlighting.generate_from_3D_models.initial_masks_generation import money_piece_filter as mpf
    global _NB, _NB_ZOOM
    if _NB is None:
        _NB = _numba()
    if _NB_ZOOM is None:
        _NB_ZOOM = _numba_zoom()
    sc = geo.scene()
    cam_ = sc["front"] if camera is None else camera
    loc, R, k = cam_
    box = crop.synth_box()
    if win is not None:
        x, y, zoom = win
        box = (box[0] + (x - 0.5 / zoom) * box[2], box[1] + (y - 0.5 / zoom) * box[2], box[2] / zoom)
    pi = geo.point_index(min(n_points, positions.shape[1]), positions.shape[1])
    Pw = mpf.hair_world(positions[:, pi if win is None else pi[:1]], sc)        # win: only the roots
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
        verts, faces = (sc["verts"], sc["faces"]) if head is None else perm_head()
        _, uvb = to_crop(verts)
        mpf._NB[0](Z, L, uvb, faces, np.uint8(1))
        I[L == 1] = BODY_ID
    if win is None:
        X, uvd = to_crop(Pw)
        cam = ((X - loc) @ R).astype(np.float64)
        _NB(Z, I, T, uvd, cam, np.arange(len(positions), dtype=np.int32))
    elif len(positions):
        # strand point -> camera coords is affine: read it off the images of the origin and the unit vectors
        E = (mpf.hair_world(np.concatenate([np.zeros((1, 3)), np.eye(3)])[None], sc)[0] - c0) @ M.T + c0
        E = (E - loc) @ R
        _NB_ZOOM(Z, I, T, positions, np.arange(positions.shape[1]), np.ascontiguousarray((E[1:] - E[0]).T), E[0], float(k),
                 float(geo.RES), float(box[0]), float(box[1]), out / box[2], max(1, int(round(win[2] / 2))))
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
        v["Z"], v["box"], v["T"] = Z, box, T                    # T: the strand's unit tangent per pixel (camera coordinates)
    return v


def zoom_view(cache, positions, yaw, pitch, win, center=None, key=None, keep=16, head=None):
    """view(..., win) through a small cache (an OrderedDict owned by the caller, one per set of positions / key):
    recoloring a zoomed view costs nothing"""
    k = (key, head, yaw, pitch, tuple(round(float(x), 5) for x in win))
    v = cache.get(k)
    if v is None:
        v = view(positions, yaw, pitch, center=center, win=win, head=head)
        with _ZLOCK:
            cache[k] = v
            while len(cache) > keep:
                cache.popitem(last=False)
    return v


PITCHES = (-30, 75)        # the pages' pitch range (multiples of 15)


def seam_views(positions, source, n=4, near=0.006, apart=0.03):
    """where the hair of different sources (labels 0, 1, ...) meets: up to n places along the junction of their roots (strands rooted within `near`
    m of a root of another source), at least `apart` m from each other, the longest stretch first, each with the
    view that looks at the scalp there head-on -> ([dict(yaw, pitch, x, y)], number of strands at the junction);
    x, y: the place in that view (center = head_center()), as fractions of the full image"""
    from scipy.cluster.vq import kmeans2
    from scipy.spatial import cKDTree
    from highlighting.generate_from_3D_models.initial_masks_generation import money_piece_filter as mpf
    r = np.asarray(positions[:, 0], np.float64)
    labels = np.unique(source)
    if len(labels) < 2:
        return [], 0
    parts = [(r[source == c], r[source != c]) for c in labels]
    ds = [cKDTree(o).query(a)[0] for a, o in parts]
    s = np.concatenate([a[d < near] for (a, _), d in zip(parts, ds)])
    if not len(s):                       # the regions do not touch: the closest pair of roots
        s = parts[0][0][[int(ds[0].argmin())]]
    k = min(n, len(s))
    cen, lab = kmeans2(s, k, minit="++", seed=0) if k > 1 else (s, np.zeros(1, int))
    places = []
    for i in np.argsort(-np.bincount(lab, minlength=k), kind="stable"):
        if not (lab == i).any():
            continue
        p = s[np.linalg.norm(s - cen[i], axis=1).argmin()]           # on the junction, not inside its curve
        if all(np.linalg.norm(p - q) >= apart for q in places):
            places.append(p)
    sc, c0, box, out = geo.scene(), head_center(), crop.synth_box(), []
    cam = np.asarray(sc["front"][0], np.float64) - c0
    grid = [(y, p) for y in range(-165, 181, 15) for p in range(PITCHES[0], PITCHES[1] + 1, 15)]
    for p in places:
        w = mpf.hair_world(p[None, None], sc)[0, 0] - c0
        yaw, pitch = max(grid, key=lambda g: float((_rot(*g) @ w) @ cam) - 1e-9 * abs(g[0]))
        uv = mpf.project((_rot(yaw, pitch) @ w + c0)[None], sc["front"], geo.RES)[0, :2]
        x, y = (crop.to_crop(uv, box, 1.0) + 0.5)
        out.append(dict(yaw=yaw, pitch=pitch, x=float(x), y=float(y)))
    return out, len(s)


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
_PERM_HEAD = None


def perm_head():
    """Perm's head mesh (../perm/data/head.obj, the USC-HairSalon head) placed where strokeapp.perm's alignment puts the
    DiffLocks hair on it -> (verts (V, 3) world, faces (F, 3)), for view(head="perm")"""
    global _PERM_HEAD
    if _PERM_HEAD is None:
        import trimesh
        from highlighting.generate_from_3D_models.initial_masks_generation import money_piece_filter as mpf
        from strokeapp import perm
        m = trimesh.load(os.path.join(perm.PERM, "data", "head.obj"), process=False)
        s, R, t = perm.align()
        V = ((np.asarray(m.vertices, np.float64) - t) @ R) / s          # Perm -> DiffLocks strand coordinates
        _PERM_HEAD = (np.ascontiguousarray(mpf.hair_world(V[None], geo.scene())[0]),
                      np.ascontiguousarray(m.faces, np.asarray(geo.scene()["faces"]).dtype))
    return _PERM_HEAD



def head_center():
    """world-space rotation center for views of different hairs / the bald head (scalp mesh center)"""
    from highlighting.generate_from_3D_models.initial_masks_generation import money_piece_filter as mpf
    global _CENTER
    if _CENTER is None:
        _CENTER = mpf.hair_world(scalp_mesh()["verts"][None], geo.scene())[0].mean(0)
    return _CENTER


def head_view(yaw=0.0, pitch=0.0, out=512, bias=0.3, win=None):
    """the bald body from the orbited front camera (as view()): dict(ids (BODY_ID / NONE_ID), body shading,
    tex (H, W, 2) scalp texture coordinates (row, col) / 256 where the scalp is seen, -1 elsewhere).
    bias: depth tolerance in world units (the scalp mesh lies on the body surface)"""
    from highlighting.generate_from_3D_models.initial_masks_generation import money_piece_filter as mpf
    global _NB_UV
    if _NB_UV is None:
        _NB_UV = _numba_uv()
    m = scalp_mesh()
    v = view(np.zeros((0, 2, 3), np.float32), yaw, pitch, out, center=head_center(), keep_z=True, win=win)
    sc = geo.scene()
    M = _rot(yaw, pitch)
    c0 = head_center()
    X = (mpf.hair_world(m["verts"][None], sc)[0] - c0) @ M.T + c0
    uvd = mpf.project(X, sc["front"], geo.RES)
    uvd[..., :2] = crop.to_crop(uvd[..., :2], v.pop("box"), out)
    T = np.full((out, out, 2), -1.0)
    _NB_UV(v.pop("Z"), T, np.ascontiguousarray(uvd, np.float64), m["faces"], m["tex"], float(bias))
    v["tex"] = T
    return v


def project(points, yaw, pitch, out=512, win=None):
    """points (..., 3) in strand coordinates -> (..., 2) pixels (x, y) of head_view(yaw, pitch, out, win=win)"""
    from highlighting.generate_from_3D_models.initial_masks_generation import money_piece_filter as mpf
    sc, box, c0 = geo.scene(), crop.synth_box(), head_center()
    if win is not None:                                             # as view()
        x, y, zoom = win
        box = (box[0] + (x - 0.5 / zoom) * box[2], box[1] + (y - 0.5 / zoom) * box[2], box[2] / zoom)
    X = (mpf.hair_world(np.asarray(points, np.float64).reshape(1, -1, 3), sc)[0] - c0) @ _rot(yaw, pitch).T + c0
    return crop.to_crop(mpf.project(X, sc["front"], geo.RES)[..., :2], box, out).reshape(points.shape[:-1] + (2,))


def shade_head(v, tex_rgb, alpha=0.85, bg=BG, body_rgb=(0.55, 0.45, 0.38), gamma=2.2):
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
        cv2.putText(c, lab, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (230, 230, 234), 2, cv2.LINE_AA)
        out.append(c)
    return np.concatenate(out, 1)


def strand_jitter(n, seed=0):
    """per-strand brightness variation (so neighboring strands read as strands)"""
    return np.random.default_rng(seed).uniform(0.8, 1.15, n).astype(np.float32)


def shade(v, albedo, bg=BG, body_rgb=(0.55, 0.45, 0.38), gamma=2.2):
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
