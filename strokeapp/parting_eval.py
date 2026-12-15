"""Compare seam treatments of saved drag fusions (data/app/drag/*): metrics + renders, for strokeapp.parting.

    PYTHONPATH=<as run.sh> python -m strokeapp.parting_eval <saved drag folder> ... [--methods none gauss perm parting ...]
        [--full] [--out data/parting/r1]           # --full: no refine and all strands instead of the saved preset

The saved case is fused again from its strokes' selection (selected_a.npy; older saves: prob_a.npy). Metrics:
    ang50/ang90   deg, root direction of strands < 4 mm apart across the A / B seam, pairs with a parting between them left
                  out (the method's own partings; for the others A's and B's cut at the seam = partings the sources have)
    false         cm of growth line on the seam that neither hair has there: seam pairs > 90 deg apart and diverging, the
                  extent of the runs of such texels, those within 6 mm of A's or B's own (or the joined) parting left out
    bare          % of the hair's outline seen from above (4 views of the top) where the scalp shows through, within 3 cm
                  of the seam
    front_px      % of the front view's hair pixels whose shading changed visibly (> 12 / 255) from `none`
    tip_mm        p95 displacement of the strand ends, over the changed strands
    kink          p95 largest turn over 1 cm, the changed strands (deg); kink0 = the same strands in `none`
    head          strands deeper than 7 mm in the head; n = strands changed
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

from strokeapp import fusion, hairsrc, headfix, parting, raster, rescue_eval
from strokeapp.rescue_eval import kink

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BROWN = np.float32([0.10, 0.045, 0.03])
VIEWS = ((0, 0), (0, 45), (0, 75), (45, 45), (-45, 30), (90, 30))
METHODS = {
    "none": {}, "gauss": dict(latent=9.0), "gauss4": dict(latent=4.0), "perm": dict(perm=dict(band=3.0, warmup=200, steps=800)),
    "haircs": dict(preset=fusion.HAIRCS),
    "smooth": dict(parting=dict(flip=False)), "join": dict(parting=dict(smooth=False)), "parting": dict(parting={}),
    "parting_w": dict(parting=dict(band=0.045, reach=0.08)), "parting_n": dict(parting=dict(band=0.02, reach=0.045)),
    "r1": dict(parting=dict(cap=90.0, back=0.08)),
    "gauss+parting": dict(latent=4.0, parting={}),
}


def load(folder):
    """a saved drag fusion, or the name of a disc case of strokeapp.rescue_eval (no refine, all strands)"""
    if folder in rescue_eval.CASES:
        a, b, where, rad, d, deg = rescue_eval.CASES[folder]
        return dict(a=a, b=b, prob=rescue_eval.pick(hairsrc.load(a), where, rad), d=d, deg=deg, orient="keep", preset="none", max_strands=None)
    m = json.load(open(os.path.join(folder, "meta.json")))
    r = m["regions"][0] if "regions" in m else dict(m["a"], d=m["d"], deg=m["deg"], orient=m["orient"])
    f = os.path.join(folder, "selected_a.npy")
    prob = np.load(f if os.path.isfile(f) else os.path.join(folder, "prob_a.npy")).astype(np.float32)
    return dict(a=r["spec"], b=m["b"]["spec"], prob=prob, d=r["d"], deg=r["deg"], orient=r["orient"], preset=m["preset"],
                max_strands=m["max_strands"])


def pairs(z, lines):
    """strands across the seam < 4 mm apart -> angle (deg), diverging (bool), (row, col), near a parting (bool)"""
    from scipy.spatial import cKDTree
    P, s, uv = z["positions"], z["source"], z["root_uv"]
    F = fusion.scalp_maps()["frame"]
    d, t = parting.root_dirs(P, uv), parting._texel(uv)
    D = np.einsum("sij,sj->si", F[t[:, 0], t[:, 1]], d)
    out = []
    for k in (0, 1):
        i, o = np.flatnonzero(s == k), np.flatnonzero(s != k)
        dist, j = cKDTree(P[o, 0]).query(P[i, 0])
        q = dist < 0.004
        i, j = i[q], o[j[q]]
        e = P[j, 0] - P[i, 0]
        e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-9
        out.append(np.c_[np.degrees(np.arccos(np.clip((D[i] * D[j]).sum(1), -1, 1))), ((D[j] - D[i]) * e).sum(1) > 0.3, uv[i] * 256 - 0.5])
    x = np.concatenate(out)
    near = np.zeros(len(x), bool)
    if lines and len(x):
        near = cKDTree(np.concatenate(lines)).query(x[:, 2:])[0] * parting.texel_size() < 0.006
    return x[:, 0], x[:, 1] > 0, x[:, 2:], near


def bare(z, c):
    """scalp pixels inside the closed hair silhouette near the seam, seen from above"""
    from scipy.spatial import cKDTree
    P, s = z["positions"], z["source"]
    n = d = 0
    hot = cKDTree(P[s == 0, 0]).query(P[:, 0])[0] < 0.03
    hot &= cKDTree(P[s == 1, 0]).query(P[:, 0])[0] < 0.03
    for yaw, pitch in ((0, 75), (0, 45), (45, 45), (-45, 45)):
        ids = raster.view(P, yaw, pitch, center=c)["ids"]
        hair = ids >= 0
        roots = raster.view(P[hot][:, :12], yaw, pitch, center=c)["ids"] >= 0                # the first ~5 %: the seam's surroundings
        zone = cv2.dilate(roots.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        closed = cv2.morphologyEx(hair.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8)) > 0
        n += (closed & zone & (ids == raster.BODY_ID)).sum()
        d += (closed & zone).sum()
    return 100 * n / max(d, 1)


def shade(z, yaw, pitch, c, color=None, win=None):
    a = np.tile(BROWN, (len(z["positions"]), 1)) if color is None else color[z["source"]]
    return raster.shade(raster.view(z["positions"], yaw, pitch, center=c, win=win), a * raster.strand_jitter(len(a))[:, None])


def measure(z0, z, lines, c):
    ang, div, rc, near = pairs(z, lines)
    far = ~near
    out = dict(ang50=float(np.median(ang[far])) if far.any() else None, ang90=float(np.percentile(ang[far], 90)) if far.any() else None)
    bad = np.unique(np.round(rc[(ang > 90) & div & far]).astype(int), axis=0)
    cols = np.zeros((256, 256), np.uint8)
    cols[tuple(bad.T)] = 1
    n, _, box, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(cols, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), connectivity=8)
    ext = np.hypot(box[1:, cv2.CC_STAT_WIDTH], box[1:, cv2.CC_STAT_HEIGHT])
    out["false"] = float(ext[ext >= 4].sum() * parting.texel_size() * 100)
    out["bare"] = float(bare(z, c))
    P0, P = z0["positions"], z["positions"]
    f0, f = shade(z0, 0, 0, c).astype(int), shade(z, 0, 0, c).astype(int)
    v = raster.view(P0, 0, 0, center=c, n_points=64)["ids"]
    out["front_px"] = float(100 * (np.abs(f - f0).max(-1) > 12)[v >= 0].mean())
    if z["origin"] is not None and z0["origin"] is not None and len(P) >= len(P0):              # the strands `none` has too
        key = lambda x: x["origin"].astype(np.int64) * 2 + (x["source"] > 0)                       # noqa: E731
        o = np.argsort(key(z))
        P = P[o[np.searchsorted(key(z)[o], key(z0))]]
        D = np.linalg.norm(P - P0, axis=2)
        ch = D.max(1) > 1e-4
        out["n"] = int(ch.sum())
        if ch.any():
            out["tip_mm"] = float(1000 * np.percentile(D[ch, -1], 95))
            i = np.random.default_rng(0).permutation(np.flatnonzero(ch))[:1500]
            out["kink"], out["kink0"] = float(np.percentile(kink(P[i]), 95)), float(np.percentile(kink(P0[i]), 95))
    out["head"] = int((headfix.depth(z["positions"]) > headfix.DEEP).sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--methods", nargs="*", default=["none", "gauss", "perm", "parting"])
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "data", "parting", "r1"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    c, res = raster.head_center(), {}
    q = lambda *_: None                                                                            # noqa: E731
    for folder in a.folders:
        k = load(folder)
        name = os.path.basename(folder.rstrip("/"))[:15 if os.path.isdir(folder) else None] + ("_full" if a.full else "")
        ha, hb = hairsrc.load(k["a"]), hairsrc.load(k["b"])
        pre = dict(preset="none") if a.full else dict(preset=k["preset"], max_strands=k["max_strands"])
        run = lambda o: fusion.drag_run(ha, k["prob"], hb, k["d"], k["deg"], k["orient"], log=q, **dict(pre, **o))     # noqa: E731
        z0 = run({})
        la = parting.move(parting.find(ha.positions, ha.root_uv), z0["cen"], k["d"], k["deg"])
        lb = parting.find(hb.positions, hb.root_uv)
        s = z0["mask"]
        own = [r for x in la for r, _, _ in parting._cut(x, cv2.dilate(s.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0)]
        own += [r for x in lb for r, _, _ in parting._cut(x, ~s)]
        print(f"{name}: {z0['stats']['kept_a']} A + {z0['stats']['kept_b']} B strands", flush=True)
        rows, zoom = [], []
        places = raster.seam_views(z0["positions"], z0["source"])[0][:4]
        for m in a.methods:
            t = time.time()
            z = z0 if m == "none" else run(METHODS[m])
            sec = time.time() - t
            r = measure(z0, z, (z.get("parting") or {}).get("lines") or own, c)
            r["sec"] = round(sec, 1)
            res[f"{name}/{m}"] = r
            print(f"{name} {m:14s} " + " ".join(f"{i} {v:.2f}" if isinstance(v, float) else f"{i} {v}" for i, v in r.items()), flush=True)
            col = np.float32([[0.05, 0.15, 0.8], [0.8, 0.45, 0.06]])
            for cc in (None, col):
                im = Image.fromarray(np.concatenate([shade(z, y, p, c, cc) for y, p in VIEWS], 1)).resize((6 * 420, 420), Image.LANCZOS)
                ImageDraw.Draw(im).text((6, 4), f"{name} {m}", fill=(255, 255, 255))
                rows.append(np.asarray(im))
            im = Image.fromarray(np.concatenate([shade(z, p["yaw"], p["pitch"], c, None, (p["x"], p["y"], 3.0)) for p in places], 1))
            ImageDraw.Draw(im).text((6, 4), f"{name} {m}", fill=(255, 255, 255))
            zoom.append(np.asarray(im))
            np.savez_compressed(os.path.join(a.out, f"{name}_{m}.npz"), positions=z["positions"].astype(np.float32), source=z["source"], root_uv=z["root_uv"])
        Image.fromarray(np.concatenate(rows)).save(os.path.join(a.out, f"{name}_views.jpg"), quality=92)
        Image.fromarray(np.concatenate(zoom)).save(os.path.join(a.out, f"{name}_zoom.jpg"), quality=92)
    f = os.path.join(a.out, "metrics.json")
    old = json.load(open(f)) if os.path.isfile(f) else {}
    json.dump(dict(old, **res), open(f, "w"), indent=1)


if __name__ == "__main__":
    main()
