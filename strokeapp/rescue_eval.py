"""Compare the ways to keep cut base strands (strokeapp.rescue) on a few drag fusions: metrics + renders.

    PYTHONPATH=<as run.sh> python -m strokeapp.rescue_eval [--cases c1 ...] [--modes none host ...] [--out data/rescue/r1]

Regions are discs on A's scalp (no strokes needed); metrics (per case and mode):
    kept      strands rescued / removed
    hole      the space the cut strands left (their volume outside A's and outside the kept strands'): fraction filled again
    in_A      fraction of the rescued strands' length inside A's hair volume
    float     fraction of the rescued strands whose root is > 5 mm off the scalp
    kink      95th percentile of the rescued strands' largest turn over 1 cm (deg); removed = the same of the strands before
    crowd     max root density (per texel, 5 x 5 mean) in the 2 cm around the region, relative to B's before the cut
    cover     of the pixels that show A without rescue (8 views), the fraction that shows a rescued strand
    head      rescued strands deeper than 7 mm in the head
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from PIL import Image, ImageDraw

from strokeapp import fusion, hairsrc, headfix, raster, rescue

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DL = os.path.join(HERE, "..", "stroke_highlight", "data", "difflocks_mono")
SP = os.path.join(HERE, "data", "haircs_special")
# name: (A, B, where on the scalp [x right, y up, z front as a direction from the scalp center], radius m, d, deg)
CASES = {
    "crown_short": (f"{DL}/nat__dense__rlift_450__case_00012", f"{DL}/money_piece__mp_long_1107b__case_00405", (0, 1, -0.3), 0.05, (0, 0), 0),
    "side_braid": (f"{SP}/braid_00299", f"{DL}/money_piece__mp_long_1107b__case_00405", (1, 0.5, 0), 0.05, (0, 0), 0),
    "back_bun": (f"{SP}/bun_00516", f"{DL}/money_piece__mp_long_1107b__case_00405", (0, 0.6, -1), 0.05, (0, 0), 0),
    "pony": (f"{SP}/ponytail_00082", f"{DL}/nat__money_piece__mp_long_1107__case_00104", (0, 0.8, -1), 0.06, (0, 0), 0),
}


VC = None            # fixed rotation center of the views (world), set in main


def pick(h, where, radius):
    X = h.positions[:, 0]
    S = fusion.scalp_maps()
    V = S["pos"][S["valid"]]
    c = (V.max(0) + V.min(0)) / 2
    w = np.array(where, float)
    U = (V - c) / np.linalg.norm(V - c, axis=1, keepdims=True)
    p = V[np.argmax(U @ (w / np.linalg.norm(w)))]
    return (np.linalg.norm(X - p, axis=1) < radius).astype(np.float32)


def kink(P):
    """(N,) deg: the largest turn between consecutive ~1 cm chords"""
    out = np.zeros(len(P))
    S = rescue.arc(P)
    for i in range(len(P)):
        n = max(int(S[i, -1] / 0.01), 3)
        t = np.linspace(0, S[i, -1], n)
        X = np.stack([np.interp(t, S[i], P[i, :, a]) for a in range(3)], 1)
        d = np.diff(X, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
        out[i] = np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1, 1))).max()
    return out


def measure(z0, z, hb, placed):
    from scipy.ndimage import uniform_filter
    from scipy.spatial import cKDTree
    A, K0 = z0["positions"][z0["source"] == 0], z0["positions"][z0["source"] == 1]
    cut = z0["used"][1]
    Pc = hb.positions[cut]
    R = z["positions"][z["rescued"]]
    ruv = z["root_uv"][z["rescued"]]
    b = rescue.bounds(A, hb.positions, z["positions"])
    va, v0, vc = rescue.Volume(A, *b), rescue.Volume(K0, *b), rescue.Volume(Pc, *b)
    hole = vc.occ & ~va.occ & ~v0.occ
    out = dict(kept=len(R) / max(len(Pc), 1), hole_l=float(hole.sum() * rescue.H ** 3 * 1e3))
    if not len(R):
        return out
    out["hole"] = float((rescue.Volume(R, *b).occ & hole).sum() / max(hole.sum(), 1))
    S = rescue.arc(R)
    out["in_A"] = float((np.diff(S, axis=1) * va.has(R)[:, 1:]).sum() / S[:, -1].sum())
    M = fusion.scalp_maps()
    V = M["pos"][M["valid"]]
    out["float"] = float((cKDTree(V).query(R[:, 0])[0] > 0.005).mean())
    rng = np.random.default_rng(0)
    sub = lambda X: X[rng.choice(len(X), min(len(X), 1500), replace=False)]                     # noqa: E731
    out["kink"] = float(np.percentile(kink(sub(R)), 95))
    out["kink0"] = float(np.percentile(kink(sub(hb.positions[cut][z["rescued_index"]])), 95))

    def dens(uv):
        t = rescue._texel(uv)
        D = np.zeros((256, 256))
        np.add.at(D, (t[:, 0], t[:, 1]), 1)
        return uniform_filter(D, 5)
    ring = M["valid"] & ~placed & (cKDTree(M["pos"][placed]).query(M["pos"].reshape(-1, 3))[0].reshape(256, 256) < 0.02)
    d0 = dens(hb.root_uv)
    d1 = dens(np.concatenate([z0["root_uv"][z0["source"] == 1], ruv]))
    out["crowd"] = float(np.percentile(d1[ring], 99) / max(np.percentile(d0[ring], 99), 1e-9))
    lost, n = 0, 0
    for yaw in range(0, 360, 45):
        v = raster.view(z0["positions"], yaw, 0, center=VC)["ids"]
        w = raster.view(z["positions"], yaw, 0, center=VC)["ids"]
        a = (v >= 0) & (z0["source"][np.maximum(v, 0)] == 0)
        n += a.sum()
        lost += (a & (w >= 0) & z["rescued"][np.maximum(w, 0)]).sum()
    out["cover"] = float(lost / max(n, 1))
    out["head"] = int((headfix.depth(R) > headfix.DEEP).sum())
    return out


def render(z, yaw, pitch=0, color="source", win=None):
    col = np.array([[0.05, 0.15, 0.8], [0.8, 0.45, 0.06], [0.75, 0.03, 0.03]], np.float32)
    k = z["source"].astype(int)
    k[z["rescued"]] = 2
    a = col[k] if color == "source" else np.tile(np.float32([0.16, 0.08, 0.04]), (len(k), 1))
    return raster.shade(raster.view(z["positions"], yaw, pitch, center=VC, win=win), a * raster.strand_jitter(len(k))[:, None])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="*", default=list(CASES))
    ap.add_argument("--modes", nargs="*", default=["none", "full", "trim", "tuck", "under"])
    ap.add_argument("--out", default=os.path.join(HERE, "data", "rescue", "r1"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    global VC
    VC = raster.head_center()
    hairs, res = {}, {}
    for name in a.cases:
        fa, fb, where, rad, d, deg = CASES[name]
        ha, hb = (hairs.setdefault(f, hairsrc.load(f)) for f in (fa, fb))
        prob = pick(ha, where, rad)
        zs = {}
        for m in a.modes:
            t = time.time()
            zs[m] = fusion.drag_run(ha, prob, hb, d, deg, rescue=None if m == "none" else m, log=lambda *_: None)
            zs[m]["sec"] = time.time() - t
            zs[m].setdefault("rescued", np.zeros(len(zs[m]["positions"]), bool))
        z0 = zs[a.modes[0]] if a.modes[0] == "none" else fusion.drag_run(ha, prob, hb, d, deg, log=lambda *_: None)
        # renders: rows = modes, columns = yaw 0 / 90 / 180 / -90 source colors, then the same in one hair color
        rows = []
        for m, z in zs.items():
            r = dict(measure(z0, z, hb, z0["mask0"]), sec=round(z["sec"], 2))
            res[f"{name}/{m}"] = r
            print(f"{name:12s} {m:6s} " + " ".join(f"{k} {v:.3f}" for k, v in r.items()), flush=True)
            row = [render(z, y, color=c) for c in ("source", "brown") for y in (0, 90, 180, -90)]
            im = Image.fromarray(np.concatenate(row, 1)).resize((8 * 300, 300), Image.LANCZOS)
            ImageDraw.Draw(im).text((6, 4), f"{name} {m}", fill=(255, 255, 255))
            rows.append(np.asarray(im))
        Image.fromarray(np.concatenate(rows)).save(os.path.join(a.out, name + ".jpg"), quality=90)
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
