"""4-view preview images of hair files for the file picker (picker.js): front / side / back / side, strand-rasterized
(strokeapp.raster, no Blender), tiled 2 x 2, cached as PNG in data/app/thumbs/ (key = spec + strand file mtime).

    png = thumbs.get(spec)            # bytes; rendered (~1-3 s) and cached the first time
    thumbs.prerender_async(specs)     # background: render the missing ones (app start)

    PYTHONPATH=<as run.sh> python -m strokeapp.thumbs [--force] [--samples]   # pre-render everything offline
"""
from __future__ import annotations

import hashlib
import io
import os
import threading
import time

import cv2
import numpy as np
from PIL import Image

from strokeapp import hairsrc, raster

DIR = os.path.join(hairsrc.APP_DATA, "app", "thumbs")
VERSION = 1                       # bump when the look changes (old files are ignored)
YAWS = ((0, "front"), (90, "yaw 90"), (180, "back"), (-90, "yaw -90"))
SIZE = 224                        # per view (the tile is 2 x SIZE square)
MAX_STRANDS = 60000
N_POINTS = 48
HAIR_RGB = (0.36, 0.22, 0.12)     # display sRGB brown
BG = (40, 42, 50)                 # matches the picker's dark panel
_LOCK = threading.Lock()          # one render at a time (numba compile, memory of ~100 k x 256 x 3 strands)


def _strand_file(spec):
    if spec.startswith("sample:"):
        return None
    p = os.path.abspath(os.path.expanduser(spec))
    return os.path.join(p, "strands.npz") if os.path.isdir(p) else p


def path(spec):
    f = _strand_file(spec)
    m = int(os.path.getmtime(f)) if f and os.path.exists(f) else 0
    key = f"{VERSION}|{spec if spec.startswith('sample:') else os.path.abspath(os.path.expanduser(spec))}|{m}"
    return os.path.join(DIR, hashlib.sha1(key.encode()).hexdigest()[:20] + ".png")


def _positions(spec):
    if spec.startswith("sample:"):
        from recon import data_index as di
        return di.load_hair(hairsrc._row_by_id(spec[len("sample:"):]))["positions"]
    f = _strand_file(spec)
    if not os.path.exists(f):
        raise FileNotFoundError(f)
    return hairsrc._positions(f)


def render(spec):
    """-> (2 SIZE, 2 SIZE, 3) uint8: 4 views of the hair (same orbit as the app's 3D preview)"""
    P = _positions(spec)
    if len(P) > MAX_STRANDS:
        P = P[np.sort(np.random.default_rng(0).choice(len(P), MAX_STRANDS, replace=False))]
    P = np.ascontiguousarray(P, np.float32)
    alb = (np.float32(HAIR_RGB) ** 2.2)[None] * raster.strand_jitter(len(P))[:, None]
    tiles = []
    for yaw, lab in YAWS:
        v = raster.view(P, yaw, 0.0, out=SIZE, n_points=N_POINTS, center=raster.head_center())
        v["spec"] = v["spec"] * 0.3                   # small tiles: full highlights read as noise
        im = np.ascontiguousarray(raster.shade(v, alb, bg=BG, body_rgb=(0.30, 0.26, 0.24)))
        cv2.putText(im, lab, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (170, 172, 182), 1, cv2.LINE_AA)
        tiles.append(im)
    return np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)


def get(spec, force=False):
    """PNG bytes of the spec's 4-view preview (cached)"""
    p = path(spec)
    if not force and os.path.exists(p):
        return open(p, "rb").read()
    with _LOCK:
        if not force and os.path.exists(p):          # rendered by another request meanwhile
            return open(p, "rb").read()
        buf = io.BytesIO()
        Image.fromarray(render(spec)).save(buf, "PNG", optimize=True)
        os.makedirs(DIR, exist_ok=True)
        tmp = p + f".{os.getpid()}.tmp"
        open(tmp, "wb").write(buf.getvalue())
        os.replace(tmp, p)
        return buf.getvalue()


def prerender(specs, force=False, log=print, pause=0.0):
    n = 0
    for s in specs:
        if not force and os.path.exists(path(s)):
            continue
        t = time.time()
        try:
            get(s, force)
            n += 1
            log(f"thumb {s} ({time.time() - t:.1f} s)")
        except Exception as e:  # noqa: BLE001
            log(f"thumb {s} failed: {type(e).__name__}: {e}")
        if pause:
            time.sleep(pause)                         # leave the CPU to interactive requests
    return n


def prerender_async(specs, log=print):
    specs = [s for s in specs if not os.path.exists(path(s))]
    if not specs:
        return None
    log(f"rendering {len(specs)} hair previews in the background ...")
    th = threading.Thread(target=lambda: log(f"hair previews done ({prerender(specs, log=lambda m: None, pause=0.2)} new)"),
                          daemon=True)
    th.start()
    return th


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--samples", action="store_true", help="also the GT samples (sample:<id>, test split)")
    a = ap.parse_args()
    specs = [h["spec"] for h in hairsrc.discover()]
    if a.samples:
        specs += ["sample:" + s for s in hairsrc.samples("test")]
    print(f"{prerender(specs, a.force)} rendered -> {DIR}")


if __name__ == "__main__":
    main()
