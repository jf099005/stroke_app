"""Physical pre-check of a hairstyle without simulating it: a saved fusion against its own sources A and B.

    PYTHONPATH=<as run.sh> python -m strokeapp.physcheck <saved fusion folder> ... [--out data/physcheck/r1] [--ell 0.05] [--render]
    PYTHONPATH=<as run.sh> python -m strokeapp.physcheck --selftest

Main quantity, dk: how much more curved than drawn a strand's rest shape has to be to hold the drawn shape under gravity.
Moment balance of an inextensible rod clamped at the root (Kirchhoff, twist neglected):
    dk(s) = | int_s^L (r(u) - r(s)) x g du | / ell^3,     ell = (A / (lambda g))^(1/3) ~ 5 cm (Goldstein et al., PRL 2012)
so a horizontal straight strand of 10 cm needs 0.4 /cm at the root; human hair's own curvature is ~0.4 /cm rms (same paper).
A large dk = the shape sags once an engine takes the drawn shape as the rest shape.
    dk_free   nothing but the root holds the strand (upper bound; overestimates hair lying on the head)
    dk        the load of a point only reaches to the next supported point. Supported = the body, or hair volume stacked on
              it without a gap > 1 cm, is at most 1 cm below. A geometric guess: no friction, no load on the hair below.
Per strand: the largest value along it. Not in here: the residual force of the first step. With the drawn shape as the rest
shape the elastic force is 0 and the residual is gravity, the same for every hairstyle.

Metrics (per group of strands):
    dk50 dk95 dkfree95   percentiles of dk / dk_free (1/cm)
    sag       fraction of strands with dk > DK (1 /cm = 2.5 x the rms curvature of human hair; our choice, not calibrated)
    pen3 pen7 fraction of strands deeper than 3 / 7 mm in the head or body (first 8 mm of the strand not counted)
    pen_max   deepest point (mm)
    kink95    95th percentile of a strand's largest turn between 1 cm chords (deg)
    off5      fraction of roots more than 5 mm off the scalp
    dup       fraction of strands with a zero-length segment; nan = strands that are not finite
    dens99    99th percentile (weighted by hair length) of the hair length density (cm / cm3); whole hairstyles only
    crowd     fraction of the length where the density is above the larger dens99 of A and B (~0.01 = like the sources)
Groups: all = every strand; new = strands that are no exact copy of a strand of A or B (blended, moved, filled in);
near A / near B = for every new strand, the strand of A / B with the nearest root (what grew there in the sources).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ELL = 0.05               # m, gravity-bending length
K = 64                   # points per strand (equal arc length) for dk
DK = 100.0               # 1/m
VOX = 0.005              # m, support and density voxels
GAP = 2                  # voxels: support reaches this far up
TOUCH = 0.005            # m: a voxel this close to the body is the body
ROOT_FREE = 0.008        # m of arc length at the root where being inside the head is allowed (headfix.FREE)
CHUNK = 10000
SHOW = ("dk50", "dk95", "dkfree95", "sag", "pen3", "pen7", "pen_max", "kink95", "off5", "dup", "nan", "dens99", "crowd")


def _arc(P):
    s = np.linalg.norm(np.diff(P, axis=1), axis=-1)
    return np.concatenate([np.zeros((len(P), 1)), np.cumsum(s, 1)], 1)


def resample(P, n):
    """(N, P, 3) -> (N, n, 3) at equal arc length, (N,) length"""
    P = np.asarray(P, np.float64)
    S = _arc(P)
    L = S[:, -1]
    N, M = S.shape
    t = np.linspace(0, 1, n)[None] * L[:, None]
    off = np.arange(N)[:, None] * (L.max(initial=0) + 1.0)
    j = np.searchsorted((S + off).ravel(), (t + off).ravel(), side="right").reshape(N, n) - np.arange(N)[:, None] * M - 1
    j = np.clip(j, 0, M - 2)
    a, b = np.take_along_axis(S, j, 1), np.take_along_axis(S, j + 1, 1)
    w = np.clip((t - a) / np.maximum(b - a, 1e-12), 0, 1)[..., None]
    return np.take_along_axis(P, j[..., None], 1) * (1 - w) + np.take_along_axis(P, j[..., None] + 1, 1) * w, L


def rest_curvature(X, L, sup=None, ell=ELL):
    """(N, n) dk along strands of equally spaced points X; sup (N, n) bool = supported points"""
    N, n = X.shape[:2]
    h = L / (n - 1)
    H = X[..., [0, 2]]                                                               # gravity is -y: only the horizontal arm counts
    I = np.concatenate([np.zeros((N, 1, 2)), np.cumsum((H[:, 1:] + H[:, :-1]) / 2, 1)], 1) * h[:, None, None]
    end = np.full((N, n), n - 1)
    if sup is not None:
        for i in range(n - 2, -1, -1):
            end[:, i] = np.where(sup[:, i + 1], i + 1, end[:, i + 1])
    m = np.take_along_axis(I, end[..., None], 1) - I - ((end - np.arange(n)) * h[:, None])[..., None] * H
    return np.linalg.norm(m, axis=-1) / ell ** 3


# ---------------------------------------------------------------- the body and the hair volume
def body_sd(X):
    """signed distance (m) to the union of the head and the bust, +1 where neither grid reaches"""
    from scipy.ndimage import map_coordinates
    from strokeapp import haircs_synth, headfix
    G, o = headfix.sdf()
    B, bo, bh = haircs_synth.bust()
    q = X.reshape(-1, 3)
    d = np.minimum(map_coordinates(G, ((q - o) / headfix.H).T, order=1, cval=1.0), map_coordinates(B, ((q - bo) / bh).T, order=1, cval=1.0))
    return d.reshape(X.shape[:-1])


class Grid:
    """hair length per voxel (m), and which voxels bear load"""
    def __init__(self, P, lo, hi):
        from scipy.ndimage import gaussian_filter
        self.lo = lo - 3 * VOX
        self.n = np.ceil((hi - self.lo) / VOX).astype(int) + 4
        D = np.zeros(int(np.prod(self.n)))
        for i in range(0, len(P), CHUNK):
            X = P[i:i + CHUNK]
            D += np.bincount(self.flat((X[:, 1:] + X[:, :-1]) / 2).ravel(), weights=np.linalg.norm(np.diff(X, axis=1), axis=-1).ravel(),
                             minlength=len(D))
        self.D = D
        s = gaussian_filter(D.reshape(self.n), 1.0)
        occ = s > 0.1 * np.median(s.ravel()[self.flat(P[::max(len(P) // 5000, 1)])])           # as rescue.Volume
        ax = [self.lo[a] + (np.arange(self.n[a]) + 0.5) * VOX for a in range(3)]
        sup = body_sd(np.stack(np.meshgrid(*ax, indexing="ij"), -1)) < TOUCH
        for j in range(1, self.n[1]):
            sup[:, j] |= occ[:, j] & sup[:, max(j - GAP, 0):j].any(1)
        r = sup.copy()
        for g in range(1, GAP + 1):
            r[:, g:] |= sup[:, :-g]
        self.reach = r.ravel()                                                       # a point in this voxel is supported

    def flat(self, X):
        c = np.clip(np.floor((X - self.lo) / VOX).astype(np.int64), 0, self.n - 1)
        return (c[..., 0] * self.n[1] + c[..., 1]) * self.n[2] + c[..., 2]

    def dens99(self):
        d = np.sort(self.D[self.D > 0])
        return float(d[np.searchsorted(np.cumsum(d), 0.99 * d.sum())])


# ---------------------------------------------------------------- per strand
def kink(P):
    """(N,) deg: the largest turn between consecutive ~1 cm chords"""
    L = _arc(np.asarray(P, np.float64))[:, -1]
    n = np.maximum((L / 0.01).round().astype(int), 3)
    out = np.zeros(len(P))
    for m in np.unique(n):
        k = np.flatnonzero(n == m)
        d = np.diff(resample(P[k], m + 1)[0], axis=1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True) + 1e-12
        out[k] = np.degrees(np.arccos(np.clip((d[:, 1:] * d[:, :-1]).sum(-1), -1, 1))).max(1)
    return out


def strands(P, grid, ell=ELL):
    """per-strand values of a whole hairstyle"""
    from scipy.spatial import cKDTree
    from strokeapp import fusion
    M = fusion.scalp_maps()
    out = dict(nan=~np.isfinite(P).all((1, 2)))
    if out["nan"].any():
        P = np.where(out["nan"][:, None, None], np.float32(0), P)
    r = {k: [] for k in ("dk", "dkfree", "pen", "kink", "dup", "len")}
    for i in range(0, len(P), CHUNK):
        C = P[i:i + CHUNK]
        X, L = resample(C, K)
        r["dkfree"].append(rest_curvature(X, L, None, ell).max(1))
        r["dk"].append(rest_curvature(X, L, grid.reach[grid.flat(X)], ell).max(1))
        d = -body_sd(X)
        d[np.linspace(0, 1, K)[None] * L[:, None] < ROOT_FREE] = 0
        r["pen"].append(np.maximum(d.max(1), 0))
        r["kink"].append(kink(C))
        r["dup"].append((np.abs(np.diff(C, axis=1)).max(-1) == 0).any(1))
        r["len"].append(L)
    out.update({k: np.concatenate(v) for k, v in r.items()})
    out["off"] = cKDTree(M["pos"][M["valid"]]).query(P[:, 0])[0]
    return out


def summary(v, idx=None):
    v = {k: x if idx is None else x[idx] for k, x in v.items()}
    if not len(v["dk"]):
        return dict(n=0)
    p = lambda k, q: float(np.percentile(v[k], q))                                                # noqa: E731
    return dict(n=int(len(v["dk"])), dk50=p("dk", 50) / 100, dk95=p("dk", 95) / 100, dkfree95=p("dkfree", 95) / 100,
                sag=float((v["dk"] > DK).mean()), pen3=float((v["pen"] > 0.003).mean()), pen7=float((v["pen"] > 0.007).mean()),
                pen_max=float(v["pen"].max() * 1e3), kink95=p("kink", 95), off5=float((v["off"] > 0.005).mean()),
                dup=float(v["dup"].mean()), nan=float(v["nan"].mean()))


def keys(P):
    """a hashable key per strand (exact float32 positions)"""
    X = np.ascontiguousarray(P[:, [0, 40, 100, 170, P.shape[1] - 1]].reshape(len(P), -1), np.float32)
    return X.view(f"V{X.shape[1] * 4}").ravel()


def source_specs(folder):
    m = json.load(open(os.path.join(folder, "meta.json")))
    if "regions" in m:
        if any(np.any(r["d"]) or r["deg"] for r in m["regions"]):
            print(f"  {folder}: a region was moved, so 'near A' is not what the new strands come from")
        return list(dict.fromkeys(r["spec"] for r in m["regions"])), m["b"]["spec"]
    return [m["a"]["spec"]], m["b"]["spec"]


def evaluate(folder, ell=ELL):
    """-> (dict(groups), fused strands, their values)"""
    from scipy.spatial import cKDTree
    from strokeapp import hairsrc
    F = np.load(os.path.join(folder, "fused_strands.npz"))["positions"]
    sa, sb = source_specs(folder)
    src = {("A" if len(sa) == 1 else f"A{i + 1}"): s for i, s in enumerate(sa)} | {"B": sb}
    src = {k: hairsrc.load(s).positions.astype(np.float32) for k, s in src.items()}
    ok = [P[np.isfinite(P).all((1, 2))] for P in (F, *src.values())]
    lo, hi = np.min([P.min((0, 1)) for P in ok], 0).astype(float), np.max([P.max((0, 1)) for P in ok], 0).astype(float)
    copy = np.isin(np.array([k.tobytes() for k in keys(F)]), np.array([k.tobytes() for P in src.values() for k in keys(P)]))
    new = np.flatnonzero(~copy)
    out, d99 = {}, {}
    for k, P in src.items():
        g = Grid(P, lo, hi)
        v = strands(P, g, ell)
        d99[k] = g.dens99()
        out[k] = dict(summary(v), dens99=d99[k] / VOX ** 3 / 1e4)
        out["near " + k] = summary(v, cKDTree(P[:, 0]).query(F[new, 0])[1]) if len(new) else dict(n=0)
    g = Grid(F, lo, hi)
    v = strands(F, g, ell)
    ref = max(d99.values())
    out["fused"] = dict(summary(v), dens99=g.dens99() / VOX ** 3 / 1e4, crowd=float(g.D[g.D > ref].sum() / g.D.sum()))
    out["new"] = summary(v, new)
    return out, F, v


def table(name, r):
    order = [k for k in r if k == "B" or (k[0] == "A" and "near" not in k)] + ["fused", "new"] + [k for k in r if k.startswith("near")]
    pc = ("sag", "pen3", "pen7", "off5", "dup", "nan", "crowd")
    rows = [f"### {name}", "", "| group | n | " + " | ".join(k + (" %" if k in pc else "") for k in SHOW) + " |", "|" + "---|" * (len(SHOW) + 2)]
    for k in order:
        c = [("–" if m not in r[k] else f"{100 * r[k][m]:.2f}" if m in pc else f"{r[k][m]:.2f}" if m[:2] == "dk" else f"{r[k][m]:.1f}") for m in SHOW]
        rows.append(f"| {k} | {r[k]['n']} | " + " | ".join(c) + " |")
    return "\n".join(rows) + "\n"


def render(F, v, path):
    """front / side / back / top, strands blue (dk 0) -> red (dk >= 2 DK)"""
    from PIL import Image
    from strokeapp import raster
    t = np.clip(v["dk"] / (2 * DK), 0, 1)[:, None].astype(np.float32)
    col = np.float32([0.08, 0.2, 0.7]) * (1 - t) + np.float32([0.85, 0.05, 0.03]) * t
    col = col * raster.strand_jitter(len(F))[:, None]
    c = raster.head_center()
    ims = [np.asarray(raster.shade(raster.view(F, y, p, center=c), col)) for y, p in ((0, 0), (90, 0), (180, 0), (0, 60))]
    Image.fromarray(np.concatenate(ims, 1)).save(path, quality=90)


# ---------------------------------------------------------------- checks against known answers
def selftest():
    """closed forms, then an elastic rod solved to equilibrium: with the rest curvature raised by dk it must stay as drawn"""
    from scipy.optimize import minimize
    u = np.linspace(0, 1, 256)
    line = lambda L, a: np.stack([u * L * np.cos(a), u * L * np.sin(a), 0 * u], -1)[None]          # noqa: E731
    for L, a, want in ((0.1, 0, 0.4), (0.25, 0, 2.5), (0.1, -np.pi / 2, 0.0), (0.1, np.pi / 3, 0.2)):
        got = rest_curvature(*resample(line(L, a), K)).max() / 100
        print(f"straight {L * 100:.0f} cm at {np.degrees(a):+.0f} deg: dk {got:.4f} /cm, exact {want}")
        assert abs(got - want) < 2e-3
    X, L = resample(line(0.1, 0), K)
    sup = np.zeros((1, K), bool)
    sup[0, 32] = True
    got, want = rest_curvature(X, L, sup).max() / 100, ((0.1 * 32 / 63) ** 2 / 2 / ELL ** 3) / 100
    print(f"horizontal 10 cm supported in the middle: {got:.4f}, exact {want:.4f}")
    assert abs(got - want) < 2e-3
    n = 80
    for name, th in (("horizontal 10 cm", lambda s: 0 * s), ("arch 15 cm", lambda s: 1.2 - 14 * s), ("wave 12 cm", lambda s: -0.4 + 0.8 * np.sin(60 * s))):
        L = float(name.split()[1]) / 100
        h = L / n
        th0 = th((np.arange(n) + 0.5) * h)                                            # segment angles, clamped at segment 0
        X = np.concatenate([[[0, 0]], np.cumsum(h * np.stack([np.cos(th0), np.sin(th0)], 1), 0)])
        w = (n - np.arange(n) - 0.5) * h                                              # weight carried by a segment

        def solve(k0):
            def f(t):
                e = np.diff(t) / h - k0
                gr = w * h * np.cos(t) / ELL ** 3
                gr[1:] += e
                gr[:-1] -= e
                gr[0] = 0
                return (e ** 2).sum() * h / 2 + (w * h * np.sin(t)).sum() / ELL ** 3, gr
            t = minimize(f, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=20000, maxfun=40000, ftol=1e-15, gtol=1e-10)).x
            return np.linalg.norm(np.cumsum(h * np.stack([np.cos(t), np.sin(t)], 1), 0) - X[1:], axis=1).max()
        P3 = np.concatenate([X, np.zeros((n + 1, 1))], 1)[None]
        dk = rest_curvature(P3, np.array([L]))[0]
        x = P3[0, :, 0]
        sign = np.sign([(x[i:] - x[i]).sum() for i in range(1, n)])                   # planar: dk's sign = the arm's
        k = np.diff(th0) / h
        plain, comp = solve(k) * 100, solve(k + sign * dk[1:-1]) * 100
        print(f"{name}: dk max {dk.max() / 100:.2f} /cm; largest displacement: drawn shape as rest {plain:.2f} cm, rest raised by dk {comp:.4f} cm")
        assert comp < 0.05 * plain
    print("ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folders", nargs="*")
    ap.add_argument("--out", default=os.path.join(HERE, "data", "physcheck", "r1"))
    ap.add_argument("--ell", type=float, default=ELL, help="gravity-bending length (m)")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    os.makedirs(a.out, exist_ok=True)
    for f in a.folders:
        t, f = time.time(), os.path.abspath(f)
        name = "__".join(f.split(os.sep)[-2:]) if "drag" in f.split(os.sep) else os.path.basename(f)
        r, F, v = evaluate(f, a.ell)
        json.dump(dict(folder=f, ell=a.ell, groups=r), open(os.path.join(a.out, name + ".json"), "w"), indent=1)
        md = table(name, r)
        open(os.path.join(a.out, name + ".md"), "w").write(md)
        if a.render:
            render(F, v, os.path.join(a.out, name + ".jpg"))
        print(md, f"({time.time() - t:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
