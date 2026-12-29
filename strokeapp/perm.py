"""Perm refinement: a fused hairstyle (any combine / preset) projected into Perm's parameter space and decoded
(../perm, He et al., "Perm: A Parametric Representation for Multi-Style 3D Hair Modeling", ICLR 2025).

    P2, info = refine(positions, steps=800, ...)         # (N, P, 3) DiffLocks strand coordinates -> (N, P, 3)

refine(..., source, band): only the strands near the A / B seam (blended, see refine); the projection itself is always
of the whole hair, since the parameters describe a whole hairstyle.

Perm has no collision handling: afterwards strands running through the head are repaired (strokeapp.headfix).

The roots stay where they are (each output strand = Perm's strand decoded at that root, from the parameters fitted
to the whole hairstyle), so source / root_uv of the fused hair still hold.

Coordinates: DiffLocks (meters) -> Perm / USC-HairSalon head (head.obj, ~cm): a similarity transform fitted once by ICP
of the DiffLocks scalp mesh onto Perm's head surface (scale ~98, ~5.6 deg pitch, mean residual ~0.12 cm), cached in
data/app/perm_align.npz. Strands are resampled by arc length to Perm's 100 points and back to P points.

Perm runs in a worker process (strokeapp/perm_worker.py, same python, only ../perm/src on its path), started on first
use and kept (the model stays loaded, ~10 s to start). One job at a time (the app's fusion lock).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import uuid
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORKSPACE = os.path.dirname(os.path.dirname(HERE))
PERM = os.path.join(WORKSPACE, "perm")
DATA = os.path.join(os.path.dirname(HERE), "data", "app")
ALIGN = os.path.join(DATA, "perm_align.npz")
N_PERM = 100                     # points per strand in Perm (root included)
DEFAULTS = dict(warmup=200, steps=800, fit_iters=300, opt_strands=10000, lr=0.1, seed=0)
STAGES = ("perm_fit", "perm_warm", "perm_proj", "perm_dec")
STAGE_NAMES = dict(perm_fit="Perm 貼圖擬合", perm_warm="Perm 投影（θ）", perm_proj="Perm 投影（θ, β）",
                   perm_dec="Perm 解碼")

# worker processes: several fusions (result tabs) may run at once, each projection takes an idle worker; at most
# WORKERS processes (each keeps Perm on the GPU, ~2-4 GB while projecting), more requests wait for one to be free
WORKERS = max(int(os.environ.get("STROKEAPP_PERM_WORKERS", "1")), 1)
_IDLE, _NW = [], 0
_WCOND = threading.Condition()
_ALIGN = None
_LAST = None                     # (key, positions, info) of the last projection
_LLOCK = threading.Lock()
SEAM_CM = 0.5                    # seam_diff: strands rooted this close to the seam


def available():
    return os.path.isfile(os.path.join(PERM, "hair_models", "perm_v1.0", "vae-res-texture.pkl"))


# ---------------------------------------------------------------- coordinates
def align():
    """(s, R, t): x_perm = s * R @ x_difflocks + t"""
    global _ALIGN
    if _ALIGN is not None:
        return _ALIGN
    if os.path.isfile(ALIGN):
        d = np.load(ALIGN)
        _ALIGN = float(d["s"]), d["R"], d["t"]
        return _ALIGN
    import trimesh
    from scipy.spatial import cKDTree
    from strokeapp import raster
    S = raster.scalp_mesh()["verts"].astype(np.float64)
    head = trimesh.load(os.path.join(PERM, "data", "head.obj"))
    P, _ = trimesh.sample.sample_surface_even(head, 200000, seed=0)
    P = P[P[:, 1] > -6]                                        # above the neck
    tree = cKDTree(P)
    r = np.loadtxt(os.path.join(PERM, "data", "roots", "rootPositions_10k.txt"), skiprows=1)[::2]
    s = np.ptp(r[:, 0]) / np.ptp(S[:, 0])
    R, t = np.eye(3), r.mean(0) - s * S.mean(0)
    for _ in range(60):                                        # ICP, Umeyama similarity per step
        _, i = tree.query(s * S @ R.T + t)
        Y = P[i]
        mx, my = S.mean(0), Y.mean(0)
        A, B = S - mx, Y - my
        U, sv, Vt = np.linalg.svd(B.T @ A)
        D = np.eye(3)
        D[2, 2] = np.sign(np.linalg.det(U @ Vt))
        R = U @ D @ Vt
        s = float((sv * np.diag(D)).sum() / (A ** 2).sum())
        t = my - s * mx @ R.T
    res = tree.query(s * S @ R.T + t)[0]
    os.makedirs(DATA, exist_ok=True)
    np.savez(ALIGN, s=s, R=R, t=t, resid=res.mean())
    _ALIGN = s, R, t
    return _ALIGN


def _resample_fast(P, n):
    """(S, K, 3) -> (S, n, 3), uniform in arc length (zero-length strands: the root repeated); one searchsorted over
    all rows (row i shifted by 2 i)"""
    P = np.asarray(P, np.float64)
    S, K, _ = P.shape
    seg = np.linalg.norm(np.diff(P, axis=1), axis=-1)
    cum = np.concatenate([np.zeros((S, 1)), np.cumsum(seg, 1)], 1)
    L = np.maximum(cum[:, -1:], 1e-12)
    u = cum / L                                                                     # (S, K) in [0, 1]
    tq = np.linspace(0, 1, n)
    # per row: index of the segment containing each tq (u is nondecreasing per row)
    off = np.arange(S)[:, None] * 2.0
    j = np.searchsorted((u + off).ravel(), (tq[None] + off).ravel(), side="right").reshape(S, n)
    j = np.clip(j - np.arange(S)[:, None] * K - 1, 0, K - 2)
    u0, u1 = np.take_along_axis(u, j, 1), np.take_along_axis(u, j + 1, 1)
    w = np.where(u1 > u0, (tq[None] - u0) / np.maximum(u1 - u0, 1e-12), 0.0).clip(0, 1)[..., None]
    a = np.take_along_axis(P, j[..., None], 1)
    b = np.take_along_axis(P, (j + 1)[..., None], 1)
    return a + w * (b - a)


# ---------------------------------------------------------------- seam
def seam_dist(positions, source):
    """(N,) distance (cm) of each strand's root to the seam = to the nearest root of another source (inf: one source)"""
    from scipy.spatial import cKDTree
    r, source = np.asarray(positions)[:, 0], np.asarray(source)
    d = np.full(len(r), np.inf)
    labels = np.unique(source)
    for c in labels if len(labels) > 1 else ():
        a = source == c
        d[a] = cKDTree(r[~a]).query(r[a])[0] * 100
    return d


def seam_weight(d, band):
    """how much of Perm's strand is used: 1 up to band / 2 from the seam, smoothly down to 0 at `band` (cm)"""
    x = np.clip(2 - 2 * np.asarray(d) / band, 0, 1)
    return (x * x * (3 - 2 * x)).astype(np.float32)


def seam_diff(positions, source, d):
    """how different the hair is across the seam (cm): strands rooted within SEAM_CM of it vs the nearest strand of the
    another source, mean distance of their points relative to the root"""
    from scipy.spatial import cKDTree
    X, source = np.asarray(positions), np.asarray(source)
    out = []
    for c in np.unique(source):
        i, j = np.flatnonzero((source == c) & (d < SEAM_CM)), np.flatnonzero(source != c)
        if len(i) and len(j):
            j = j[cKDTree(X[j, 0]).query(X[i, 0])[1]]
            A, B = X[i, ::8] - X[i, :1], X[j, ::8] - X[j, :1]
            out.append(np.linalg.norm(A - B, axis=-1).mean(1))
    return float(100 * np.concatenate(out).mean()) if out else 0.0


# ---------------------------------------------------------------- worker
class _Worker:
    def __init__(self):
        env = dict(os.environ, PYTHONPATH="", PYTHONUNBUFFERED="1")
        self.p = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "perm_worker.py")], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=sys.stderr, text=True, bufsize=1, env=env,
                                  cwd=os.path.join(PERM, "src"))
        m = self.read()
        if not m.get("ready"):
            raise RuntimeError(f"perm worker did not start: {m}")

    def alive(self):
        return self.p.poll() is None

    def read(self):
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError("perm worker exited (see the server log)")
            try:
                return json.loads(line)
            except ValueError:
                continue

    def close(self):
        try:
            self.p.kill()
        except OSError:
            pass


def _acquire(prog=None):
    """an idle worker (started when there are fewer than WORKERS); waits while all are busy (stage perm_queue)"""
    global _NW
    with _WCOND:
        while True:
            while _IDLE:
                w = _IDLE.pop()
                if w.alive():
                    return w
                _NW -= 1
            if _NW < WORKERS:
                _NW += 1
                break
            if prog is not None:
                prog.begin("perm_queue")
            _WCOND.wait()
    try:
        if prog is not None:
            prog.begin("perm_load")
        return _Worker()
    except BaseException:
        with _WCOND:
            _NW -= 1
            _WCOND.notify()
        raise


def _release(w, ok):
    """back to the pool; a worker that failed mid-request (its protocol state unknown) is killed"""
    global _NW
    with _WCOND:
        if ok and w.alive():
            _IDLE.append(w)
        else:
            w.close()
            _NW -= 1
        _WCOND.notify()


def refine(positions, prog=None, log=print, source=None, band=None, **opts):
    """project() the whole hair; band (cm, needs source (N,) int): use Perm's strands only near the A / B seam, i.e.
    blend every strand with its original by seam_weight (strands farther than band stay exactly as they were)
    -> (positions (N, P, 3), info)"""
    P = np.asarray(positions, np.float32)
    d = None if source is None else seam_dist(P, source)
    w = None
    if band:
        if d is None:
            raise ValueError("perm: band needs source")
        w = seam_weight(d, band)
        if not (w > 0).any():
            log("perm: no seam (one source only) -> unchanged")
            return P.copy(), dict(band=float(band), n=len(P), n_changed=0, ms=0)
    Y, info = project(P, prog, log, **opts)
    from strokeapp import headfix                                # Perm's strands may run through the head
    i = np.ones(len(P), bool) if w is None else w > 0
    before = float((headfix.depth(Y[i]) > headfix.DEEP).mean())
    Y, _ = headfix.replace_through(Y, P)
    out = P.copy()
    out[i] = Y[i] if w is None else P[i] + w[i, None, None] * (Y[i] - P[i])
    out[i], pushed = headfix.push_out(out[i])
    info["through_head"] = [round(before * i.sum()), int((headfix.depth(out[i]) > headfix.DEEP).sum())]
    log("perm: strands through the head %d -> %d, %d pushed to the surface" % (*info["through_head"], pushed))
    info = dict(info, band=float(band or 0), n_changed=len(P) if w is None else int((w > 0).sum()))
    if d is not None and (d < SEAM_CM).any():
        info["seam_diff_cm"] = [seam_diff(X, source, d) for X in (P, out)]
        log("perm: %s, %d of %d strands changed, seam difference %.2f -> %.2f cm" % (
            f"seam band {band:g} cm" if band else "whole hair", info["n_changed"], len(P), *info["seam_diff_cm"]))
    return out, info


def project(positions, prog=None, log=print, **opts):
    """_project with the last result kept: the same hair and options again (only `band` changed) costs nothing"""
    global _LAST
    import hashlib
    P = np.ascontiguousarray(positions, np.float32)
    o = dict(DEFAULTS, **{k: v for k, v in opts.items() if v is not None})
    key = (hashlib.sha1(P).hexdigest(), P.shape, tuple(sorted(o.items())))
    with _LLOCK:
        last = _LAST
    if last is not None and last[0] == key:
        log("perm: same hair and settings, the last projection is reused")
        return last[1], dict(last[2], ms=0, cached=True)
    Y, info = _project(P, prog, log, **o)
    with _LLOCK:
        _LAST = key, Y, info
    return Y, info


def _project(positions, prog=None, log=print, **opts):
    """positions (N, P, 3) DiffLocks strand coordinates -> (Perm-decoded positions (N, P, 3) float32, info);
    opts: warmup / steps (projection steps: theta only, then theta + beta), fit_iters (texture fit), opt_strands
    (roots used by the projection loss), lr, seed; prog: a fusion.Progress (stages perm_*)"""
    if not available():
        raise RuntimeError(f"Perm checkpoints not found under {PERM}/hair_models/perm_v1.0")
    o = dict(DEFAULTS, **{k: v for k, v in opts.items() if v is not None})
    t0 = time.time()
    P = np.asarray(positions, np.float32)
    N, K = P.shape[:2]
    s, R, t = align()
    X = _resample_fast(P, N_PERM) * s @ R.T + t
    tmp = os.path.join(DATA, "perm_tmp")
    os.makedirs(tmp, exist_ok=True)
    tag = uuid.uuid4().hex[:12]                                  # one pair of files per request (requests may overlap)
    fin, fout = os.path.join(tmp, f"in_{tag}.npz"), os.path.join(tmp, f"out_{tag}.npz")
    np.savez(fin, positions=X.astype(np.float32))
    w, ok = _acquire(prog), False
    try:
        if prog is not None:
            prog.begin("perm_fit")
        w.p.stdin.write(json.dumps(dict(o, **{"in": fin, "out": fout})) + "\n")
        w.p.stdin.flush()
        while True:
            m = w.read()
            if "error" in m:
                ok = True                                        # the worker answered: it is still in step
                raise RuntimeError(f"perm: {m['error']}")
            if m.get("done"):
                info, ok = m["info"], True
                break
            if prog is not None and m.get("stage"):
                prog.begin(m["stage"])
        Y = np.load(fout)["positions"].astype(np.float64)
    finally:
        _release(w, ok)
        for f in (fin, fout):
            try:
                os.remove(f)
            except OSError:
                pass
    Y = ((Y - t) @ R) / s                                       # back to DiffLocks coordinates
    Y = _resample_fast(Y, K)
    Y[:, 0] = P[:, 0]                                            # exact roots (the decoded root is the input root)
    info = dict(info, n=int(N), ms=round(1000 * (time.time() - t0)), **{k: o[k] for k in DEFAULTS})
    log(f"perm: {N} strands, fit {info.get('fit_pos_err_cm', 0):.2f} cm, projection {info.get('proj_pos_err_cm', 0):.2f} cm "
        f"({info['ms']} ms)")
    return Y.astype(np.float32), info
