"""Drag fusion of several regions onto the same base, in order: the result of one region is the base of the next, so a
later region covers the earlier ones where they overlap.

    r = run([dict(hair=, prob=, d=, deg=, orient=), ...], hair_b, preset=, max_strands=, latent=, rescue=, perm=)

Each step is fusion.drag_run with the same settings (its refine, latent blend, rescue); only Perm, which works on the whole
hair, runs once at the end (on the seams between all sources). One region = drag_run itself, unchanged.

The result has drag_run's keys with n regions instead of one:
source (N,)     0 .. n - 1 = the region (in fusion order), n = the base (one region: 0 = A, 1 = B, as before)
used            [per region: its hair's strands that are in the result, ..., the base's removed strands]
owner / owner0  (256, 256) int8: the region that holds the texel after / before the refine, -1 = none (mask = owner >= 0)
steps           per region: dict(src, cen, mask, mask0, mask_soft, stats)
mix             base(kung) only: (N, n + 1) share of every source in each strand (one region: (N,) the base's share)
"""
from __future__ import annotations

import time
import types

import numpy as np

from strokeapp import fusion

RES = 256


def _at(mask, root_uv):
    rc = np.clip(np.floor(root_uv * RES).astype(np.int64), 0, RES - 1)
    return mask[rc[:, 0], rc[:, 1]]


def _step(z):
    return dict({k: z[k] for k in ("src", "cen", "mask", "mask0", "mask_soft")}, stats=z["stats"])


def run(regions, hair_b, preset="none", max_strands=None, log=print, prog=None, perm=None, latent=None, rescue=None, viewkeep=None, style=None):
    """style: see fusion.drag_run, applied at every step (a: the whole hair takes the last region's; b: every region the base's);
    viewkeep: None, or dict(beside): regions[k]["views"] = {yaw: stroke}, see fusion.drag_run; strands kept for one region are not
    changed by the later regions' smoothing nor by Perm"""
    n = len(regions)
    if not n:
        raise ValueError("no region to fuse")
    kw = dict(preset=preset, max_strands=max_strands, log=log, prog=prog, latent=latent, rescue=rescue, style=style)
    vk = [None if viewkeep is None else dict(viewkeep, views=x.get("views")) for x in regions]
    args = [(x["hair"], x["prob"], hair_b, x["d"], x["deg"], x["orient"]) for x in regions]
    if n == 1:
        z = fusion.drag_run(*args[0], perm=perm, viewkeep=vk[0], **kw)
        z["owner"], z["owner0"] = (np.where(z[k], 0, -1).astype(np.int8) for k in ("mask", "mask0"))
        z["steps"] = [_step(z)]
        z["stats"].update(kept=[z["stats"]["kept_a"], z["stats"]["kept_b"]], steps=[dict(z["stats"])])
        return z

    t0 = time.time()
    H = hair_b                                                      # what the next region is fused onto, and per strand:
    S = len(H.positions)
    lab, idx = np.full(S, n, np.int8), np.arange(S)                 # its source and its index in that source's hair
    pre, saved = H.positions, np.zeros(S, bool)                     # itself without the latent blends; kept by rescue
    held = np.zeros(S, bool)                                        # kept as it was seen (viewkeep)
    mix = None
    owner, owner0 = np.full((2, RES, RES), -1, np.int8)
    used = [None] * n + [np.zeros(S, bool)]
    moved, steps = [], []
    sfield = None                                                   # the last region's seam-flow field (latent blend)
    for k, x in enumerate(regions):
        if prog is not None:
            prog.step(k)
        log(f"drag fusion: region {k + 1} of {n}")
        z = fusion.drag_run(x["hair"], x["prob"], H, x["d"], x["deg"], x["orient"], viewkeep=vk[k], **kw)
        new = z["source"] == 0
        # shown as used: by root texel (right for resampled / synthesized / left out strands), then the strands that are known
        for j in range(k):
            used[j][moved[j][0][_at(z["mask"], moved[j][1])]] = False
        used[n] |= z["used"][1] if k == 0 else _at(z["mask"], hair_b.root_uv)
        used[k] = z["used"][0].copy()
        moved.append(z["moved"])
        sfield = z.get("seamfield") or sfield
        zpre = z["positions"] if z["positions_pre"] is None else z["positions_pre"]
        o = z["origin"]
        if o is None:                                               # BASES: new strands -> the source at the nearest root
            from scipy.spatial import cKDTree
            o = cKDTree(H.positions[:, 0]).query(z["positions"][:, 0])[1]
            lab, idx, pre, saved = np.where(new, k, lab[o]).astype(np.int8), None, zpre, np.zeros(len(new), bool)
        else:
            old = np.flatnonzero(~new)
            oo = o[old]
            h2 = np.zeros(len(new), bool) if z.get("kept") is None else z["kept"].copy()
            if held.any():
                j = held[oo]
                h2[old[j]] = True
                z["positions"] = z["positions"].copy()
                z["positions"][old[j]] = H.positions[oo[j]]
            held = h2
            p = zpre
            if latent or style:
                keep = (zpre[old] == H.positions[oo]).all((1, 2))   # not touched by this step's refine: its earlier version
                p = zpre.copy()
                p[old[keep]] = pre[oo[keep]]
            l2, i2, s2 = np.full(len(new), k, np.int8), o.copy(), np.zeros(len(new), bool)
            l2[old], i2[old], s2[old] = lab[oo], idx[oo], saved[oo]
            if z.get("rescued") is not None:
                s2 |= z["rescued"]
            lab, idx, pre, saved = l2, i2, p, s2
        if z["mix"] is not None:                                    # (N,): the base's share in this step
            w = np.eye(n + 1, dtype=np.float32)[np.full(len(new), n)] if mix is None else mix[o]
            mix = w * z["mix"][:, None]
            mix[:, k] += 1 - z["mix"]
        owner[z["mask"]], owner0[z["mask0"]] = k, k
        st = _step(z)
        st["stats"] = dict(st["stats"], left=0)
        steps.append(st)
        H = types.SimpleNamespace(positions=z["positions"], root_uv=z["root_uv"], info={})
    if idx is not None:
        for j in range(n):
            if preset == "none":
                used[j][:] = False
            used[j][idx[lab == j]] = True
        if preset == "none":
            used[n][:] = True
        used[n][idx[lab == n]] = False
    P, pinfo = H.positions, None
    if prog is not None:
        prog.step(None)
    if perm is not None and len(P):
        from strokeapp import perm as pm
        go = ~saved & ~held if viewkeep is not None else ~saved
        Q, pinfo = pm.refine(P[go], prog=prog, log=log, source=lab[go], **perm)
        P = P.copy()
        P[go] = Q
    if prog is not None:
        prog.begin("render")
    reg_b = fusion.region_of(hair_b.root_uv)
    frac = lambda o: float(((o >= 0) & reg_b).sum() / max(reg_b.sum(), 1))  # noqa: E731
    kept = np.bincount(lab, minlength=n + 1)
    for k, s in enumerate(steps):
        s["stats"]["left"] = int(kept[k])                           # of this region in the end, after the later ones
    stats = dict(kept=[int(v) for v in kept], kept_a=int(kept[:n].sum()), kept_b=int(kept[n]), n=len(P),
                 moved_out=sum(s["stats"]["moved_out"] for s in steps), mask0_frac=frac(owner0), mask_frac=frac(owner),
                 preset=steps[-1]["stats"]["preset"], steps=[s["stats"] for s in steps], ms=round(1000 * (time.time() - t0)))
    if latent:
        from strokeapp import latent as lt
        stats["latent"] = lt.describe(latent)
    if pinfo is not None:
        stats["perm"] = pinfo
    if style:
        stats["style"] = dict(style)
    log(f"drag fusion of {n} regions: {stats['kept']} strands (the base last, {stats['ms']} ms)")
    out = dict(positions=P, positions_pre=pre if latent or pinfo is not None or style else None, source=lab, root_uv=H.root_uv,
               mask=owner >= 0, mask0=owner0 >= 0, owner=owner, owner0=owner0, maps=None, soft=None, region=reg_b | (owner >= 0),
               regions=[reg_b], used=used, stats=stats, steps=steps, mix=mix, mask_soft=None, seamfield=sfield)
    if rescue:
        out["rescued"] = saved
    return out
