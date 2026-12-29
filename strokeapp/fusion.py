"""Two-hair fusion: the stroke model marks a region on hair A and on hair B (per-strand probability, live.Session),
then A's hairstyle gets that region replaced by B's hair.

The fusion itself is ../NCKU_3D_hair_reconstruction/scribble_fusion/fuse_pair.py (imported, not modified): per head the
mean probability per root texel of the 256 scalp texture -> fusion mask (1 = take B) -> fusion_refine preset or the
mask as is. Only the per-strand probabilities differ: here they come from this app's stroke model.

    r = run(hair_a, prob_a, hair_b, prob_b, combine="a", preset="none")   # or a fusion_refine preset (slow)
    r["positions"] (N, P, 3), r["source"] (N,) 0 = A / 1 = B, r["root_uv"], r["mask"] (256, 256), r["maps"], r["info"]

combine: a = A's region only (B's strokes are not used for the mask; scribble_fusion's default), weighted / mean =
both heads' maps merged (weighted = by per-texel visibility evidence), strands = no scalp mask: A's unmarked strands +
B's marked strands (works without root_uv).

preset "base(kung)" = the baseline of img2hair_kung_mul2.py with the same mask (strokeapp.kung): the result's strands are
all new, source = in the mask or not, r["mix"] (N,) = B's share of each strand, r["mask_soft"] its blurred mask.

preset "base(haircs)" = the baseline of HairCS sec. 6.1 (strokeapp.haircs): run() replaces the whole semantic scalp regions that
the mask covers (r["mask"] = those), drag_run() the placed region; all strands are synthesized again from the guides.
preset "base(haircs-mask)" = base(haircs) on the drawn mask as it is, for a comparison on the same area (drag_run: the same as base(haircs)).
preset "base(haircs-cut)" = the same without that synthesis: the input's own strands, except the regrown ones.

latent (run / drag_run): after the combine / preset, the strands around the seam become a blend of both hairs in the
strand VAE's latent space, weighted by the Gaussian-blurred mask (strokeapp.latent); sigma in texels, None = off.
perm (run / drag_run): after that, the fused hair is projected into Perm's parameter space and decoded
at the same roots, all strands or (perm["band"], cm) only those near the A / B seam (strokeapp.perm; r["positions_pre"] = before the latent blend / projection).
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time

import cv2
import numpy as np

WORKSPACE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIBBLE = os.path.join(WORKSPACE, "NCKU_3D_hair_reconstruction", "scribble_fusion")
COMBINES = ("a", "weighted", "mean", "strands")
KUNG = "base(kung)"               # the baseline: not a refine of the cut, its own fusion with the same mask (strokeapp.kung)
HAIRCS = "base(haircs)"           # the second baseline: template blending by scalp regions and guides (strokeapp.haircs)
HAIRCS_CUT = "base(haircs-cut)"   # the same without its wrappers / strand synthesis: the strands stay the input's own
HAIRCS_MASK = "base(haircs-mask)" # HAIRCS with the drawn mask itself as the region (not whole semantic regions)
HAIRCSS = (HAIRCS, HAIRCS_MASK, HAIRCS_CUT)
PRESETS = ("none", "guard", "guard_slab1", "comb10_slab1", "comb20_slab1", KUNG, *HAIRCSS)
BASES = (KUNG, *HAIRCSS)           # their own fusion: no strand limit, refine, latent blend or rescue
_FP = None
_GRID = None
_GLOCK = threading.Lock()
TIMING = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "app", "fusion_timing.json")


# ---------------------------------------------------------------- progress / time left
# Stage durations are learned from earlier runs (TIMING: per preset and stage, the last [strands, seconds] pairs);
# the estimate for N strands (A + B, after subsampling) takes the runs with the closest strand count, scaled by
# (N / n) ** _EXP (2 x 20 k: ~15 s, 2 x 100 k: ~263 s -> ~1.75). The defaults (seconds at 40 k strands, measured)
# are only for a preset's very first run.
STAGE_NAMES = dict(prep="機率貼圖", memb_a="A 髮絲→格點", memb_b="B 髮絲→格點", edges="交叉邊", fm="FM 精修",
                   comb="梳理", render="結果與預覽")
STAGE_NAMES.update(style="捲度過渡", viewkeep="保留圈選視角造型", kung_tex="A、B 潛在貼圖", kung="base(kung) 混合與解碼", haircs="base(haircs) 導線替換", haircs_wrap="base(haircs) wrapper relaxation", haircs_synth="base(haircs) 髮絲合成", latent="Gaussian mask（VAE）", perm_load="Perm 載入模型", perm_fit="Perm 貼圖擬合", perm_warm="Perm 投影（θ）",
                   perm_proj="Perm 投影（θ, β）", perm_dec="Perm 解碼", perm_queue="Perm 排隊（等其他融合用完）", refine_queue="精修排隊（等其他融合的精修）")
_WAITS = ("perm_queue", "refine_queue")     # waiting for a shared resource: not a duration of the stage itself, never learned
_TLOCK = threading.Lock()    # TIMING is read-modified-written by fusions finishing at the same time
_DEFAULT_S = dict(style=6.0, viewkeep=5.0, prep=0.1, memb_a=4.8, memb_b=4.8, edges=2.8, fm=1.4, comb=1.2, render=0.1, latent=3.0, kung_tex=3.0, kung=5.0, haircs=3.0, haircs_wrap=28.0, haircs_synth=7.0,
                  perm_load=12.0, perm_fit=8.0, perm_dec=2.0)
_PERM_STEP_S = 0.07          # one projection step at opt_strands = 10 k (4060 Ti), for a first estimate
_DEFAULT_N, _EXP = 40000, 1.75
_STAGE_EXP = dict(style=1.0, latent=1.0, haircs=1.0, haircs_wrap=0.0, haircs_synth=1.0, kung_tex=0.0, kung=0.0, perm_load=0.0, perm_fit=1.0, perm_warm=0.0, perm_proj=0.0, perm_dec=1.0)   # perm: by steps, not N
_KEEP = 8


def _plan(preset, perm=None, latent=None, style=None):
    if preset == "none":
        p = ["prep"]
    elif preset == KUNG:
        p, latent = ["prep", "kung_tex", "kung"], None
    elif preset in HAIRCSS:
        p, latent = ["prep", "haircs"] + (["haircs_wrap", "haircs_synth"] if preset != HAIRCS_CUT else []), None
    else:
        p = ["prep", "memb_a", "memb_b", "edges", "fm"] + (["comb"] if preset.startswith("comb") else [])
    if latent:
        p += ["latent"]
    if perm is not None:                     # (perm_load, the first time only, is inserted when it begins)
        p += ["perm_fit"] + (["perm_warm"] if perm.get("warmup") else []) + (["perm_proj"] if perm.get("steps") else [])
        p += ["perm_dec"]
    if style and preset not in BASES:
        p += ["style"]
    return p + ["render"]


def timing_key(preset, perm=None):
    """the TIMING entry: per preset (+ Perm step counts, which set its stage durations)"""
    return preset if perm is None else f"{preset}+perm{perm.get('warmup')}/{perm.get('steps')}/{perm.get('fit_iters')}"


class Progress:
    """sequential stages of one fusion: a stage runs from its begin() to the next begin() / finish() (a stage begun
    again, e.g. the FM of a retention-guard rerun, just goes on); snapshot() gives the current stage, the fraction done
    and the estimated time left (learned durations x strand count, corrected by the time already spent)"""
    def __init__(self, preset, n_strands=0, perm=None, latent=None, repeat=1, style=None):
        """perm: the Perm options (strokeapp.perm.DEFAULTS merged) when the fused hair is projected into Perm after;
        latent: the latent blend's sigma; repeat > 1: that many fusions one after the other (strokeapp.chain: call step(k)
        before each and step(None) before Perm / render), their stages are named "<k>:<stage>" """
        self.preset, self.n = timing_key(preset, perm), max(int(n_strands), 1)
        self.plan, self.repeat, self.k, self.ns = _plan(preset, perm, latent, style), repeat, None, {}
        if repeat > 1:
            one = _plan(preset, None, latent, style)[:-1]
            self.plan = [f"{k}:{st}" for k in range(repeat) for st in one] + _plan("none", perm)[1:]
        self.perm = perm
        self.t0 = time.time()
        self.queued = False                  # waiting for a free fusion slot (app: at most N fusions at once)
        self.done = []                       # [(stage, seconds)]
        self.cur, self.tcur = self.plan[0], self.t0
        self.finished = self.error = None
        self.lock = threading.Lock()
        self.hist = self._load().get(self.preset, {})
        self.names = dict(STAGE_NAMES)      # stage labels (the drag page swaps A / B: its head 0 is B)

    @staticmethod
    def _load():
        try:
            d = json.load(open(TIMING))
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def step(self, k):
        self.k = k

    def wait(self):
        """queued: the fusion has not started (snapshot says so; the time waited is not counted)"""
        with self.lock:
            self.queued = True

    def start(self):
        with self.lock:
            self.queued = False
            self.t0 = self.tcur = time.time()

    def label(self, st):
        k, _, st = st.rpartition(":")
        return (f"區域 {int(k) + 1}/{self.repeat} " if k else "") + self.names.get(st, st)

    def expect(self, st):
        st = st.rpartition(":")[2]
        h = [(n, s) for n, s in self.hist.get(st, []) if n > 0] or [(_DEFAULT_N, self._default(st))]
        d = [abs(np.log(n / self.n)) for n, _ in h]
        ex = _STAGE_EXP.get(st, _EXP)
        near = [s * (self.n / n) ** ex for (n, s), x in zip(h, d) if x <= min(d) + np.log(1.5)]
        return float(np.median(near))

    def _default(self, st):
        p = self.perm or {}
        if st == "perm_warm":
            return _PERM_STEP_S * p.get("warmup", 200)
        if st == "perm_proj":
            return _PERM_STEP_S * p.get("steps", 800)
        if st == "perm_fit":
            return _DEFAULT_S[st] * p.get("fit_iters", 300) / 300
        return _DEFAULT_S.get(st, 1.0)

    def set_n(self, n):
        self.n = self.ns[self.k] = max(int(n), 1)

    def begin(self, st):
        if self.k is not None:
            if st == "render":                       # only once, at the end
                return
            st = f"{self.k}:{st}"
        with self.lock:
            if st == self.cur or self.finished:
                return
            now = time.time()
            self.done.append((self.cur, now - self.tcur))
            if st not in self.plan:
                self.plan.insert(len(self.done), st)
            self.cur, self.tcur = st, now

    def finish(self, error=None):
        with self.lock:
            if self.finished:
                return
            now = time.time()
            self.done.append((self.cur, now - self.tcur))
            self.cur, self.finished, self.error = None, now, error
        if error is None:
            self._save()

    def _save(self):
        with _TLOCK:
            d = self._load()
            p = d.setdefault(self.preset, {})
            for st, sec in self.done:
                k, _, st = st.rpartition(":")
                if st in _WAITS:
                    continue
                p[st] = (p.get(st, []) + [[self.ns.get(int(k), self.n) if k else self.n, round(sec, 3)]])[-_KEEP:]
            try:
                os.makedirs(os.path.dirname(TIMING), exist_ok=True)
                tmp = f"{TIMING}.{threading.get_ident()}"
                json.dump(d, open(tmp, "w"), indent=1)
                os.replace(tmp, TIMING)
            except OSError:
                pass

    def snapshot(self):
        with self.lock:
            now = time.time()
            el = (self.finished or now) - self.t0
            if self.queued:
                return dict(running=True, queued=True, stage=None, label="排隊中：等其他分頁的融合完成", step=0,
                            steps=len(self.plan), frac=0.0, elapsed=round(el, 1), eta=None, learned=bool(self.hist))
            if self.finished:
                return dict(running=False, label="失敗" if self.error else "完成", frac=1.0, elapsed=round(el, 1),
                            eta=0.0, error=self.error)
            if self.n <= 1:                          # strand count not known yet (set_n)
                return dict(running=True, stage=self.cur, label=self.label(self.cur), step=1,
                            steps=len(self.plan), frac=0.0, elapsed=round(el, 1), eta=None, learned=bool(self.hist))
            names = {s for s, _ in self.done} | {self.cur}
            e, t = self.expect(self.cur), now - self.tcur
            left = max(e - t, 0.15 * t)          # overdue: take it as ~87 % done and keep counting
            left += sum(self.expect(s) for s in self.plan if s not in names)
            return dict(running=True, stage=self.cur, label=self.label(self.cur),
                        step=self.plan.index(self.cur) + 1, steps=len(self.plan), frac=el / max(el + left, 1e-6),
                        elapsed=round(el, 1), eta=round(left, 1), learned=bool(self.hist))


_TL = threading.local()  # per thread (= per fusion; several may run at once): .prog = its Progress, .memb = calls seen
_HOOKED = False
_HLOCK = threading.Lock()
# fusion_refine.adaptive.patched_core swaps hair_algorithms' joint_contour.core functions for the duration of a refine
# (module attributes, with that refine's lam / filters): two refines at once would run with each other's -> one at a
# time; the rest of a fusion (stage 1, baselines, latent, Perm, hole filling, previews) runs alongside
_RLOCK = threading.Lock()


def _hook():
    """wrap the refine steps (module attributes, the code itself unchanged) so they report their stage to the calling thread's Progress (_TL.prog)"""
    global _HOOKED
    with _HLOCK:
        if not _HOOKED:
            _wrap_all()
            _HOOKED = True


def _wrap_all():
    import hair_algorithms.joint_contour.core as core
    from fusion_refine import fast_membership, presets, slab_edges

    def wrap(mod, name, stage):
        f = getattr(mod, name)

        def g(*a, **k):
            p = getattr(_TL, "prog", None)
            if p is not None:
                p.begin(stage() if callable(stage) else stage)
            return f(*a, **k)
        setattr(mod, name, g)

    def memb():
        _TL.memb = getattr(_TL, "memb", 0) + 1
        return "memb_a" if _TL.memb % 2 else "memb_b"
    wrap(fast_membership, "fast_strand_cell_membership", memb)
    wrap(slab_edges, "slab_projection_edges", "edges")
    wrap(core, "joint_projection_edges", "edges")
    wrap(core, "joint_fm_refine", "fm")
    wrap(presets, "comb", "comb")


def fp():
    """scribble_fusion.fuse_pair (its _paths puts benchmark/ and inference/ on sys.path)"""
    global _FP
    if _FP is None:
        if SCRIBBLE not in sys.path:
            sys.path.insert(0, SCRIBBLE)
        import fuse_pair
        _FP = fuse_pair
    return _FP


def _grid():
    global _GRID
    with _GLOCK:
        if _GRID is None:
            fp()
            import _paths
            import img2hair_tsai_1 as tsai
            _GRID = tsai.ScalpGrid.from_dataset(256, _paths.DATASET)
    return _GRID


def _fuse(heads, mask, preset, prog=None):
    """fuse_pair.fuse with the scalp grid cached (it is rebuilt per call there) -> keep, positions, info, refined mask"""
    f = fp()
    if preset == "none":
        return (*f.fuse(heads, mask, "none"), mask)
    import _paths
    import img2hair_tsai_1 as tsai
    from fusion_refine import presets
    grid = _grid()
    _hook()
    if not _RLOCK.acquire(blocking=False):
        if prog is not None:
            prog.begin("refine_queue")
        _RLOCK.acquire()
    _TL.prog, _TL.memb = prog, 0
    try:
        r = presets.refine(heads, mask.astype(np.int16), preset, grid, _paths.DATASET, tsai.JOINT_FM_KWARGS)
    finally:
        _TL.prog = None
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()             # the refine leaves up to ~8 GB cached: Perm (its own process) needs it
        _RLOCK.release()
    return r["keep"], r["positions"], r["info"], r["mask"]


def _visible(positions):
    """(S,) bool: strand has a point on the front surface (as fuse_pair.strand_prob with_vis)"""
    from recon import crop, geometry as geo, prep
    Z, _ = geo.zbuffer(positions, np.zeros(len(positions), bool))
    _, _, gap = prep.strand_inputs(positions, Z, crop.synth_box(), np.arange(len(positions)))
    return (gap <= geo.VIS_TOL).any(1)


class _Sub:
    """a random subset of a hair's strands (positions / root_uv), fixed seed"""
    def __init__(self, h, n, seed):
        self.idx = np.sort(np.random.default_rng(seed).choice(len(h.positions), n, replace=False))
        self.positions = np.ascontiguousarray(h.positions[self.idx])
        self.root_uv = None if h.root_uv is None else h.root_uv[self.idx]


def run(hair_a, prob_a, hair_b, prob_b, combine="a", preset="none", threshold=0.5, max_strands=None, log=print,
        prog=None, perm=None, latent=None, one_region=False, viewkeep=None, style=None):
    """one_region: the stage-1 mask keeps its largest connected piece only (merged A / B masks, subsampled hairs;
    "prob" of live.Session.predict_multi(one_region) is in one piece already, for merged masks give its "prob_all");
    max_strands: subsample each head to at most this many strands first (refine presets take ~4 min on 2 x 100 k);
    prog: a Progress (stages begin here; the caller finishes it); perm: None, or options for strokeapp.perm.refine =
    the fused hair (after the combine / preset) projected into Perm's parameter space and decoded, same roots;
    latent: sigma (texels) of the Gaussian-mask blend in the strand VAE's latent space before that, None = off; or
    dict(sigma=, flow=) for the seam-smoothed flow's weights (strokeapp.latent.split, strokeapp.seamflow);
    style: None, or strokeapp.curlstyle.opts ("smooth" / "a" / "b"): after latent / perm, the curl (radius, wavelength) made continuous
    across the seam or taken from one hair everywhere; the haircut stays (not with BASES);
    viewkeep: None, or dict(views_a, views_b = {yaw: stroke}, beside): after latent / perm / style, B's strands in the region that are seen
    in the views it was marked in get their shape back (../view_keep; r["kept"] (N,) = those strands)"""
    t0 = time.time()
    if combine not in COMBINES:
        raise ValueError(f"combine: one of {COMBINES}")
    if preset not in PRESETS:
        raise ValueError(f"preset: one of {PRESETS}")
    base = preset in BASES
    if base:
        if combine == "strands":
            raise ValueError(f"{preset} needs a scalp mask: combine = strands has none")
        max_strands = latent = style = None        # kung: strands resampled from the density, its own Gaussian mask
    hairs, probs = [hair_a, hair_b], [np.asarray(prob_a, np.float32), np.asarray(prob_b, np.float32)]
    if max_strands and combine != "strands":      # strands: no refine, no mask
        for i in range(2):
            if len(hairs[i].positions) > max_strands:
                sub = _Sub(hairs[i], int(max_strands), i)
                hairs[i], probs[i] = sub, probs[i][sub.idx]
    if prog is not None:
        prog.set_n(sum(len(h.positions) for h in hairs))
        prog.begin("prep")
    has_uv = all(h.root_uv is not None for h in hairs)
    f = fp()
    maps = soft = region = regions = mask0 = mask = None
    if has_uv:
        import common                                       # NCKU benchmark/common (on sys.path through fuse_pair)
        maps = [f.tex_prob(h.root_uv, p) for h, p in zip(hairs, probs)]
        region = common.hair_region([h.root_uv for h in hairs])
        regions = [common.hair_region([h.root_uv]) for h in hairs]     # each head's own root region, for display
        soft = [f.combine([m], region, r=0)[1] for m in maps]          # NaN-filled per-head maps, for display
    if combine == "strands":
        keep = [probs[0] < threshold, probs[1] >= threshold]
        pos = [h.positions for h in hairs]
        info = {}
    else:
        for n, h in zip("AB", hairs):
            if h.root_uv is None:
                raise ValueError(f"hair {n} has no root_uv (strand file without it): use combine = strands")
        if combine == "a":
            mask0, _ = f.combine(maps[:1], region)
        else:
            ws = [f.evidence(h.root_uv, _visible(h.positions)) for h in hairs] if combine == "weighted" else None
            mask0, _ = f.combine(maps, region, weights=ws)
        if one_region:
            from strokeapp import region as rg
            mask0 = rg.largest(mask0)
        if not mask0.any():
            log("fusion: empty mask (nothing of A marked) -> the result is A")
        heads = [dict(positions=h.positions, root_uv=h.root_uv) for h in hairs]
        t1 = time.time()
        keep, pos, info, mask = _fuse(heads, mask0, "none" if base else preset, prog)    # stage 1 mask0 -> stage 2 (refine) mask
        mask = np.asarray(mask, bool) & region
        info = dict(info, ms_fuse=round(1000 * (time.time() - t1)))
    P = np.concatenate([p[k] for p, k in zip(pos, keep)]).astype(np.float32)
    src = np.concatenate([np.full(int(k.sum()), i, np.int8) for i, k in enumerate(keep)])
    ruv = None
    if has_uv:
        ruv = np.concatenate([h.root_uv[k] for h, k in zip(hairs, keep)]).astype(np.float32)
        if mask is None:                    # strands: the result's mask = the source of most strands per root texel
            mask = f.combine([f.tex_prob(ruv, src.astype(np.float32))], region, r=0)[0]
    kz = hz = None
    if preset in HAIRCSS:
        from strokeapp import haircs
        mask, rinfo = (mask0, {}) if preset == HAIRCS_MASK else haircs.rules(mask0, region)
        hz = _haircs(hair_a.positions, hair_a.root_uv, hair_b.positions, hair_b.root_uv, mask, None, prog, log,
                     full=preset != HAIRCS_CUT)
        hz["info"].update(rinfo)
        mask = mask & region
        P, ruv, src, keep = hz["positions"], hz["root_uv"], hz["side"].astype(np.int8), [hz["keep_t"], hz["keep_c"]]
    elif base:
        kz = _kung([lambda _, h=h: _ktexture(h) for h in hairs], mask, prog, log)
        P, ruv, src = kz["positions"], kz["root_uv"], kz["side"].astype(np.int8)
    if latent and not has_uv:
        raise ValueError("Gaussian mask: both hairs need root_uv")
    if style and not has_uv:
        raise ValueError("style: both hairs need root_uv")
    P, P0, perm_info, latent_info, style_info, sfield = _post(P, src, perm, prog, log, latent, src == 1, ruv,
                                                              [(p, h.root_uv) for p, h in zip(pos, hairs)], mask, region, style)
    if sfield is not None:
        sfield["hair"] = (0, 1)                           # side h -> source (0 = A, 1 = B)
    kept, vinfo = None, None
    if viewkeep is not None and P0 is not None and not base:
        def share():                                # A's strokes: on the fused hair (what stands in the marked place); B's: on B
            from viewkeep import core
            c = _seen(core, P0, viewkeep.get("views_a"), src == 1)
            if viewkeep.get("views_b"):
                kb = np.flatnonzero(keep[1]) if hairs[1] is hair_b else hairs[1].idx[keep[1]]
                sel = np.zeros(len(hair_b.positions), bool)
                sel[kb] = True
                c[src == 1] = np.maximum(c[src == 1], _seen(core, hair_b.positions, viewkeep["views_b"], sel)[kb])
            return c
        P, kept, vinfo = _viewkeep(P0, P, src == 1, share, viewkeep, prog, log)
    if prog is not None:
        prog.begin("render")
    stats = dict(kept_a=int((src == 0).sum()), kept_b=int((src == 1).sum()), n=int(len(P)), preset=preset,
                 mask_frac=(float(mask.sum() / max(region.sum(), 1)) if mask is not None else None),
                 mask0_frac=(float(mask0.sum() / max(region.sum(), 1)) if mask0 is not None else None),
                 ms=round(1000 * (time.time() - t0)))
    if perm_info is not None:
        stats["perm"] = perm_info
    if latent_info is not None:
        stats["latent"] = latent_info
    if style_info is not None:
        stats["style"] = style_info
    if vinfo is not None:
        stats["viewkeep"] = vinfo
    lam = (info or {}).get("fm", {}).get("lam") if isinstance(info, dict) else None
    if lam is not None:
        stats["lam"] = float(lam)
    log(f"fusion {combine}/{preset}: A {stats['kept_a']} + B {stats['kept_b']} strands ({stats['ms']} ms)")
    # used: per input hair (S,) bool over all its strands, for display: A's strands that are replaced, B's that are
    # taken (with a subsample, the strands left out follow the fusion mask at their root texel)
    used = []
    for i, (h, hk, k) in enumerate(zip((hair_a, hair_b), hairs, keep)):
        u = k if i else ~k
        if hk is not h and mask is not None:
            rc = np.clip(np.floor(h.root_uv * 256).astype(np.int64), 0, 255)
            uf = mask[rc[:, 0], rc[:, 1]].copy()
            uf[hk.idx] = u
            u = uf
        used.append(u)
    return dict(seamfield=sfield, positions=P, positions_pre=P0, source=src, root_uv=ruv, mask=mask, mask0=mask0, maps=maps, soft=soft,
                region=region, regions=regions, used=used, stats=_kstats(stats, kz, hz), info=info, kept=kept,
                mix=None if kz is None else kz["weight"], mask_soft=None if kz is None else kz["M"])


def _ktexture(hair):
    from strokeapp import kung
    return kung.texture(hair)


def _kung(textures, mask, prog, log):
    """base(kung) on [base, donor] textures (functions -> (texture, kind)) with mask (1 = donor; a
    function gets the textures before it): strokeapp.kung.run's
    result + side (N,) bool: rooted in the mask (which hair a strand counts as: every strand is a blend), info"""
    from strokeapp import headfix, kung
    t0 = time.time()
    if prog is not None:
        prog.begin("kung_tex")
    T0, k0 = textures[0]([])
    T1, k1 = textures[1]([T0])
    if prog is not None:
        prog.begin("kung")
    r = kung.run(T0, T1, mask)
    rc = np.clip(np.floor(r["root_uv"] * 256).astype(np.int64), 0, 255)
    r["side"] = np.asarray(mask, bool)[rc[:, 0], rc[:, 1]]
    m = r["weight"]
    r["info"] = dict(sigma=kung.SIGMA, textures=[k0, k1], blended=int(((m > 0.01) & (m < 0.99)).sum()), max_weight=float(m.max(initial=0)),
                     through_head=int((headfix.depth(r["positions"]) > headfix.DEEP).sum()), ms=round(1000 * (time.time() - t0)))
    log(f"base(kung): {len(m)} strands, textures {k0} / {k1} ({r['info']['ms']} ms)")
    return r


def _haircs(Pt, uvt, Pc, uvc, sel, sel_c, prog, log, frac=1.0, full=True):
    """base(haircs): strokeapp.haircs.run (target, candidate, r_target, r_candidate);
    frac: the share of its hair that the candidate is (its guides are as fine as the whole hair's)"""
    from strokeapp import haircs
    t0 = time.time()
    if prog is not None:
        prog.begin("haircs")
    r = haircs.run(Pt, uvt, Pc, uvc, sel, sel_c, (haircs.N_GUIDE, max(round(haircs.N_GUIDE * frac), 1)), full,
                   None if prog is None else lambda st, _: prog.begin("haircs_" + st))
    r["info"]["ms"] = round(1000 * (time.time() - t0))
    log(f"base(haircs): {r['info']}")
    return r


def _kstats(stats, kz, hz=None):
    return dict(stats, **({} if kz is None else dict(kung=kz["info"])), **({} if hz is None else dict(haircs=hz["info"])))


def _post(P, source, perm, prog, log, sigma, side, root_uv, heads, mask, region, style=None):
    """the post-steps: the latent blend (sigma, strokeapp.latent.blend's arguments), then Perm, then the curl style
    (strokeapp.curlstyle; a / b = heads[0] / heads[1])
    -> (positions, positions before them or None, Perm info or None, latent info or None, style info or None, the seam flow's
    field or None: dict(F0, F, side, band) of strokeapp.seamflow on its cells, side h = heads[h]'s hair, before any strand is decoded)"""
    P0, linfo, pinfo, sinfo, field = P, None, None, None, None
    if sigma and len(P):
        from strokeapp import latent
        if prog is not None:
            prog.begin("latent")
        sg, flow = latent.split(sigma)                       # a number: the Gaussian mask; a dict: + the seam-smoothed flow
        P, linfo = latent.blend(P, side, root_uv, heads, mask, region, sg, log=log, flow=flow, **latent.space(sigma))
        field = linfo.pop("_field", None)
    if perm is not None and len(P):
        from strokeapp import perm as pm
        P, pinfo = pm.refine(P, prog=prog, log=log, source=source, **perm)
    if style and len(P):                                     # last: the steps before it flatten curls
        from strokeapp import curlstyle
        if prog is not None:
            prog.begin("style")
        P, sinfo = curlstyle.apply(P, side, root_uv, heads, mask, region, log=log, **style)
    return P, (None if linfo is None and pinfo is None and sinfo is None else P0), pinfo, linfo, sinfo, field


def _seen(core, hair, views, sel):
    """(S,) how much each strand of sel is seen under the strokes (viewkeep.core.evidence, max over points and views)"""
    c = np.zeros(len(hair), np.float32)
    if views and sel.any():
        for e in core.evidence(hair, views, sel).values():
            c = np.maximum(c, e.max(1))
    return c


def _viewkeep(P0, P, own, share, opt, prog, log):
    """../view_keep: P0 / P before / after the smoothing, own (N,) the marked hair's strands, share() -> (N,) how much each is seen
    where it was marked -> (positions, kept (N,) bool, info)"""
    from viewkeep import core
    t0 = time.time()
    if prog is not None:
        prog.begin("viewkeep")
    c = share()
    if opt.get("space"):                             # edited in a strand latent space (perm: Perm's PCA), only decoded
        from viewkeep import latent_edit
        X, info = latent_edit.apply(P0, P, own, c, space=opt["space"], residual=True, beside=bool(opt.get("beside", True)))
        log(f"view keep ({opt['space']} latent): {info}")
    else:                                            # root bend on the strands' points
        X, info = core.apply(P0, P, own, c, beside=bool(opt.get("beside", True)), log=log)
    return X, own & (c > 0.5), dict(info, ms=round(1000 * (time.time() - t0)))


def _magma(v):
    c = cv2.applyColorMap((np.clip(np.nan_to_num(v), 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)[..., ::-1]
    return (c / 255.0) ** 2.2


def head_textures(z, show="mask", col_a=(0.05, 0.15, 0.8), col_b=(0.8, 0.12, 0.03), unused=(0.3, 0.3, 0.3)):
    """[A, B] (256, 256, 3) linear RGB for raster.shade_head (NaN = skin), each over its own root region:
    show = mask (final, after refine) / mask0 (stage 1): A's head = kept (A color) / replaced by B (B color), B's head
    = taken (B color) / unused (gray); prob = each head's own probability (magma)"""
    if z.get("regions") is None:
        raise ValueError("no scalp texture: the hairs have no root_uv")
    out = []
    for i, reg in enumerate(z["regions"]):
        tex = np.full((256, 256, 3), np.nan)
        if show in ("mask", "mask0"):
            m = z["mask"] if show == "mask" or z.get("mask0") is None else z["mask0"]
            tex[reg & m] = col_b
            tex[reg & ~m] = unused if i else col_a
        elif show == "prob":
            tex[reg] = _magma(z["soft"][i])[reg]
        else:
            raise ValueError("show: mask / mask0 / prob")
        out.append(tex)
    return out


def selection_texture(root_uv, values, hl_rgb, base_rgb):
    """one hair: (S,) values in [0, 1] (e.g. highlighted or not) -> per root texel mean, filled over the hair's
    root region, as a blend base -> highlight color (linear RGB; NaN outside the region)"""
    f = fp()
    import common
    reg = common.hair_region([root_uv])
    m = f.combine([f.tex_prob(root_uv, np.asarray(values, np.float64))], reg, r=0)[1]
    a = np.clip(np.nan_to_num(m), 0, 1)[..., None]
    tex = np.full((256, 256, 3), np.nan)
    tex[reg] = ((1 - a) * np.float64(base_rgb) + a * np.float64(hl_rgb))[reg]
    return tex


def mask_sheet(r, size=192):
    """[A map | B map | stage 1 mask | final (refined) mask] of the 256 scalp texture as one RGB image (gray = no root, dark = none)"""
    def tile(m, binary=False):
        if m is None:
            t = np.full((256, 256, 3), 40, np.uint8)
        elif binary:
            t = np.where(m[..., None], [230, 60, 40], [70, 70, 70]).astype(np.uint8)
        else:
            v = np.nan_to_num(m, nan=-1)
            c = cv2.applyColorMap((np.clip(v, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)[..., ::-1]
            t = np.where((v < 0)[..., None], 40, c).astype(np.uint8)
        return cv2.resize(t, (size, size), interpolation=cv2.INTER_NEAREST)
    maps = r.get("maps") or [None, None]
    tiles = [tile(maps[0]), tile(maps[1]), tile(r.get("mask0"), True), tile(r.get("mask"), True)]
    sep = np.full((size, 4, 3), 21, np.uint8)
    return np.concatenate([x for t in tiles for x in (t, sep)][:-1], 1)


# ---------------------------------------------------------------- drag fusion (/drag): move A's region over B's scalp
# A's region (the root texels of the strands the model marks on A) is dragged (translated + rotated) on the 256 scalp
# texture; the strands rooted in it move with it (each in its local scalp frame) and B keeps every strand rooted outside
# the placed region (B's mask = the complement of the placed region).
_SCALP_MAPS = None


def scalp_maps(res=256):
    """per texel of the scalp texture: 3D position on the DiffLocks scalp mesh (strand coordinates) and an orthonormal
    frame (res, res, 3, 3) whose columns are (row direction, col direction, outward normal) -> dict(pos, frame, valid)
    (texels the mesh does not cover take the nearest covered texel's values; valid = covered)"""
    global _SCALP_MAPS
    if _SCALP_MAPS is not None:
        return _SCALP_MAPS
    from scipy.ndimage import distance_transform_edt
    from strokeapp import raster
    m = raster.scalp_mesh()
    V, F, T = m["verts"].astype(np.float64), m["faces"], m["tex"] * res - 0.5     # texel centers at integer coords
    pos = np.full((res, res, 3), np.nan)
    for f in F:
        t, p = T[f], V[f]
        r0, r1 = int(np.floor(t[:, 0].min())), int(np.ceil(t[:, 0].max()))
        c0, c1 = int(np.floor(t[:, 1].min())), int(np.ceil(t[:, 1].max()))
        r0, c0, r1, c1 = max(r0, 0), max(c0, 0), min(r1, res - 1), min(c1, res - 1)
        if r1 < r0 or c1 < c0:
            continue
        rr, cc = np.mgrid[r0:r1 + 1, c0:c1 + 1]
        q = np.stack([rr.ravel(), cc.ravel()], 1).astype(np.float64)
        a, b, c = t
        M = np.array([b - a, c - a]).T
        if abs(np.linalg.det(M)) < 1e-12:
            continue
        w = np.linalg.solve(M, (q - a).T).T                    # barycentric (w1, w2)
        ok = (w >= -1e-6).all(1) & (w.sum(1) <= 1 + 1e-6)
        if ok.any():
            w = w[ok]
            pos[rr.ravel()[ok], cc.ravel()[ok]] = (1 - w.sum(1))[:, None] * p[0] + w[:, :1] * p[1] + w[:, 1:] * p[2]
    valid = np.isfinite(pos[..., 0])
    _, (ir, ic) = distance_transform_edt(~valid, return_indices=True)
    pos = pos[ir, ic]
    dr = np.gradient(pos, axis=0)
    dc = np.gradient(pos, axis=1)
    n = np.cross(dr, dc)
    out = pos - pos[valid].mean(0)                           # orient the normal away from the scalp's center
    n *= np.where((n * out).sum(-1, keepdims=True) < 0, -1.0, 1.0)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
    e_r = dr - (dr * n).sum(-1, keepdims=True) * n
    e_r /= np.linalg.norm(e_r, axis=-1, keepdims=True) + 1e-12
    e_c = np.cross(n, e_r)
    e_c *= np.where((e_c * dc).sum(-1, keepdims=True) < 0, -1.0, 1.0)   # keep the texture's col direction
    frame = np.stack([e_r, e_c, n], -1)
    good = valid & (np.abs(np.einsum("...ji,...jk->...ik", frame, frame) - np.eye(3)).max((-2, -1)) < 1e-3)
    _, (ir, ic) = distance_transform_edt(~good, return_indices=True)     # degenerate (texture edge): nearest good
    _SCALP_MAPS = dict(pos=pos, frame=frame[ir, ic], valid=valid)
    return _SCALP_MAPS


def texel_size():
    """median distance between neighboring texels on the scalp (m)"""
    S = scalp_maps()
    v = S["valid"][:, 1:] & S["valid"][:, :-1]
    return float(np.median(np.linalg.norm(np.diff(S["pos"], axis=1), axis=-1)[v]))


def region_of(root_uv):
    f = fp()
    import common
    return common.hair_region([root_uv])


def drag_source(hair_a, prob_a):
    """A's region on the scalp texture: (256, 256) bool mask (the mean probability per root texel >= 0.5, smoothed, in A's
    root region, as the fusion page's mask) and its centroid (row, col) in texels"""
    if hair_a.root_uv is None:
        raise ValueError("hair A has no root_uv: drag fusion needs scalp coordinates")
    f = fp()
    m, _ = f.combine([f.tex_prob(hair_a.root_uv, np.asarray(prob_a, np.float64))], region_of(hair_a.root_uv))
    rc = np.argwhere(m)
    cen = rc.mean(0) if len(rc) else np.array([127.5, 127.5])
    return m, cen


def _rot(deg):
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def place(mask, cen, d, deg, res=256):
    """mask moved on the texture: u' = cen + R(deg) (u - cen) + d (texels, (row, col)) -> (res, res) bool"""
    rr, cc = np.mgrid[0:res, 0:res]
    q = np.stack([rr, cc], -1).reshape(-1, 2) - np.asarray(cen) - np.asarray(d)
    u = q @ _rot(deg) + np.asarray(cen)                       # R^T applied to row vectors = q @ R
    u = np.round(u).astype(np.int64)
    ok = (u >= 0).all(1) & (u < res).all(1)
    out = np.zeros(res * res, bool)
    out[ok] = mask[u[ok, 0], u[ok, 1]]
    return out.reshape(res, res)


ORIENTS = ("keep", "scalp")


def moved_uv(root_uv, cen, d, deg, res=256):
    """root_uv (N, 2) carried along with a region dragged by d, deg around cen (place()) -> new root_uv, on the scalp (N,) bool"""
    u = (np.asarray(root_uv, np.float64) * res - 0.5 - cen) @ _rot(deg).T + cen + np.asarray(d, np.float64)
    k = np.round(u).astype(np.int64)
    ok = (k >= 0).all(1) & (k < res).all(1)
    ok[ok] &= scalp_maps(res)["valid"][k[ok, 0], k[ok, 1]]
    return (u + 0.5) / res, ok


def drag_run(hair_a, prob_a, hair_b, d=(0.0, 0.0), deg=0.0, orient="keep", preset="none", max_strands=None,
             log=print, prog=None, perm=None, latent=None, rescue=None, viewkeep=None, style=None):
    """A's region dragged by d (texels, (row, col)) and rotated by deg around its centroid, its strands moved with it;
    B keeps its strands rooted outside the placed region. orient: keep = each strand only translated (root to its new
    scalp point; it keeps its direction, e.g. a braid still hangs down; the rotation turns only the root layout),
    scalp = carried in the local scalp frame (turns with the scalp normal and with the rotation).
    preset: none = cut at the placed region as it is; a fusion_refine preset = refine on head 0 = B, head 1 = the moved
    A strands, mask = the placed region (each head subsampled to max_strands first; prog: a Progress)
    perm, latent: as run() (after the cut / refine)
    rescue: None, or a mode of strokeapp.rescue (MODES): B's removed strands whose rest does not touch A are kept (last, so
    neither the latent blend nor Perm changes them; not with the baselines, BASES). The result then has
    rescued (N,) bool and rescued_index (into B's removed strands)
    style: as run() (a = the moved hair A, b = the base B; strands added by rescue are not changed)
    viewkeep: None, or dict(views = {yaw: stroke on A's drawing view}, beside): after latent / perm, A's moved strands that are seen
    in the views they were marked in get their shape back (../view_keep; r["kept"] (N,) = those strands; not with BASES)
    -> the same keys as run(): mask0 = the placed region, mask = after refine (+ src, cen; origin (N,) = each strand's index
    in hair_a / hair_b, None for BASES: new strands; moved = (A's strand index, root_uv) of every moved strand)"""
    if preset not in PRESETS:
        raise ValueError(f"preset: one of {PRESETS}")
    if orient not in ORIENTS:
        raise ValueError(f"orient: one of {ORIENTS}")
    t0 = time.time()
    base = preset if preset in BASES else None
    if base:
        preset, latent, rescue = "none", None, None
        viewkeep = style = None
    if hair_b.root_uv is None:
        raise ValueError("hair B has no root_uv: drag fusion needs scalp coordinates")
    res = 256
    S = scalp_maps(res)
    src, cen = drag_source(hair_a, prob_a)
    placed = place(src, cen, d, deg, res) & S["valid"]
    # A: strands rooted in the source region -> moved
    ta = np.clip(np.floor(hair_a.root_uv * res).astype(np.int64), 0, res - 1)
    R = _rot(deg)

    def move(sel):
        """A's strands sel (bool) moved: -> positions, root_uv of those still on the scalp, inside (per selected strand)"""
        u0 = hair_a.root_uv[sel].astype(np.float64) * res - 0.5          # continuous texel coords
        u1 = (u0 - cen) @ R.T + cen + np.asarray(d, np.float64)
        k1 = np.round(u1).astype(np.int64)
        inside = (k1 >= 0).all(1) & (k1 < res).all(1)
        inside[inside] &= S["valid"][k1[inside, 0], k1[inside, 1]]
        k0 = np.clip(np.round(u0).astype(np.int64), 0, res - 1)
        P = hair_a.positions[sel].astype(np.float64)
        F0, F1 = S["frame"][k0[:, 0], k0[:, 1]], S["frame"][np.clip(k1[:, 0], 0, res - 1), np.clip(k1[:, 1], 0, res - 1)]
        p0, p1 = S["pos"][k0[:, 0], k0[:, 1]], S["pos"][np.clip(k1[:, 0], 0, res - 1), np.clip(k1[:, 1], 0, res - 1)]
        if orient == "scalp":
            loc = np.einsum("sji,spj->spi", F0, P - p0[:, None])       # local (row, col, normal) coordinates
            loc[..., :2] = loc[..., :2] @ R.T                           # the texture rotation, in the tangent plane
            Pm = p1[:, None] + np.einsum("sij,spj->spi", F1, loc)
        else:
            Pm = P + (p1 - p0)[:, None]
        return Pm[inside].astype(np.float32), ((u1[inside] + 0.5) / res).astype(np.float32), inside

    sel = src[ta[:, 0], ta[:, 1]]
    Pm, ruv_a, inside = move(sel)
    idx_a = np.flatnonzero(sel)[inside]                             # moved strands -> A's strand index
    reg_b = region_of(hair_b.root_uv)
    region, moved_a = reg_b | placed, (idx_a, ruv_a)
    tb = np.clip(np.floor(hair_b.root_uv * res).astype(np.int64), 0, res - 1)
    info, mask, cut_b, rsc = {}, placed, None, None
    heads_l = [(Pm, ruv_a), (hair_b.positions, hair_b.root_uv)]         # both hairs before the cut, for the latent blend
    if latent:                          # + A's strands around its region (as far as the blur reaches), moved along
        from strokeapp import latent as lt
        ring = cv2.dilate(src.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=int(lt.reach(latent)) + 2) > 0
        Pr, ruv_r, _ = move((ring & ~src)[ta[:, 0], ta[:, 1]])
    if prog is not None:
        prog.set_n(len(Pm) + len(hair_b.positions))
        prog.begin("prep")
    if preset == "none":
        # B: strands rooted outside the placed region; A: every moved strand
        keep_b = ~placed[tb[:, 0], tb[:, 1]]
        Pb, ruv_b, kept_a = hair_b.positions[keep_b], hair_b.root_uv[keep_b], np.ones(len(Pm), bool)
        idx_b = np.flatnonzero(keep_b)
        used_b = ~keep_b
        if rescue:
            cut_b = np.flatnonzero(used_b), hair_b.positions[used_b], hair_b.root_uv[used_b]
    else:
        # fusion_refine on head 0 = B (the base), head 1 = the moved A strands, mask (1 = head 1) = the placed region;
        # each head subsampled to max_strands first (as run())
        hb, ha_idx = hair_b, np.arange(len(Pm))
        if max_strands and len(hair_b.positions) > max_strands:
            hb = _Sub(hair_b, int(max_strands), 0)
        if max_strands and len(Pm) > max_strands:
            ha_idx = np.sort(np.random.default_rng(1).choice(len(Pm), int(max_strands), replace=False))
        heads = [dict(positions=np.ascontiguousarray(hb.positions), root_uv=hb.root_uv),
                 dict(positions=np.ascontiguousarray(Pm[ha_idx]), root_uv=ruv_a[ha_idx])]
        if prog is not None:
            prog.set_n(len(heads[0]["positions"]) + len(heads[1]["positions"]))
        if not placed.any():
            log("drag fusion: empty placed region -> the result is B")
        t1 = time.time()
        keep, pos_r, info, mask = _fuse(heads, placed, preset, prog)
        mask = np.asarray(mask, bool) & region
        heads_l = [(np.asarray(pos_r[1]), ruv_a[ha_idx]), (np.asarray(pos_r[0]), hb.root_uv)]
        info = dict(info, ms_fuse=round(1000 * (time.time() - t1)))
        keep_bs, keep_as = np.asarray(keep[0], bool), np.asarray(keep[1], bool)
        Pb, ruv_b = np.asarray(pos_r[0])[keep_bs], hb.root_uv[keep_bs]
        idx_b = np.flatnonzero(keep_bs) if hb is hair_b else hb.idx[keep_bs]
        if rescue:
            cut_b = (np.flatnonzero(~keep_bs) if hb is hair_b else hb.idx[~keep_bs]), np.asarray(pos_r[0])[~keep_bs], hb.root_uv[~keep_bs]
        Pm, ruv_a = np.asarray(pos_r[1])[keep_as], ruv_a[ha_idx][keep_as]
        kept_a = np.zeros(len(idx_a), bool)
        kept_a[ha_idx[keep_as]] = True
        # B's removed strands, for display: the subsample's own result, the strands left out follow the final mask
        used_b = mask[tb[:, 0], tb[:, 1]].copy()
        if hb is not hair_b:
            used_b[hb.idx] = ~keep_bs
        else:
            used_b = ~keep_bs
    pos = np.concatenate([np.asarray(Pm, np.float32), np.asarray(Pb, np.float32)])
    source = np.concatenate([np.zeros(len(Pm), np.int8), np.ones(len(Pb), np.int8)])
    ruv = np.concatenate([np.asarray(ruv_a, np.float32), np.asarray(ruv_b, np.float32)])
    origin = None if base else np.concatenate([idx_a[kept_a], idx_b])
    kz = hz = None
    if base in HAIRCSS:                 # r_target = the placed region, r_candidate = A's region, already moved there
        preset = base
        hz = _haircs(hair_b.positions, hair_b.root_uv, Pm, ruv_a, placed, np.ones((res, res), bool), prog, log,
                     len(Pm) / max(len(hair_a.positions), 1), base != HAIRCS_CUT)
        pos, ruv, source = hz["positions"], hz["root_uv"], (~hz["side"]).astype(np.int8)
        kept_a, used_b = hz["keep_c"], ~hz["keep_t"]
    elif base:                          # the whole hair A moved along = its donor texture (not moved: A's own texture)
        def moved(before):
            if not np.any(d) and not deg:
                return _ktexture(hair_a)
            from strokeapp import kung
            Pk, uvk, _ = move(np.ones(len(hair_a.positions), bool))
            # (the hairline alignment takes the union of both densities: A's own hairline, moved, would put roots on
            # B's face / neck -> A's density only in B's hair and the placed region)
            return kung.clip_density(kung.encode(Pk, uvk), before[0], placed), "encoded"
        preset = KUNG
        kz = _kung([lambda _: _ktexture(hair_b), moved], placed, prog, log)
        pos, ruv, source = kz["positions"], kz["root_uv"], (~kz["side"]).astype(np.int8)
    if latent:                                                            # the region's own strands last: they win a texel
        heads_l[0] = tuple(np.concatenate([r, x]).astype(np.float32) for r, x in zip((Pr, ruv_r), heads_l[0]))
    st = style and dict(style, mode=dict(a="b", b="a").get(style["mode"], style["mode"]))           # _post's heads: [B, A]
    pos, pos0, perm_info, latent_info, style_info, sfield = _post(pos, source, perm, prog, log, latent, source == 0, ruv, heads_l[::-1], mask, region, st)
    if sfield is not None:
        sfield["hair"] = (1, 0)                           # heads reversed: side 0 = B (source 1), side 1 = A (source 0)
    if style_info is not None:                                                # told as the page's A, B
        style_info["mode"] = style["mode"]
        for q in ("R_mm", "lam_cm"):
            if q in style_info:
                style_info[q] = style_info[q][::-1]
    kept = vinfo = None
    if viewkeep is not None and pos0 is not None:
        def share():                                # on A itself, before it was moved
            from viewkeep import core
            took, c = np.zeros(len(hair_a.positions), bool), np.zeros(len(pos), np.float32)
            took[idx_a[kept_a]] = True
            c[source == 0] = _seen(core, hair_a.positions, viewkeep.get("views"), took)[idx_a[kept_a]]
            return c
        pos, kept, vinfo = _viewkeep(pos0, pos, source == 0, share, viewkeep, prog, log)
    if cut_b is not None:
        from strokeapp import rescue as rq
        rsc = rq.rescue(cut_b[1], cut_b[2], pos[source == 0], pos[source == 1], ruv[source == 1], mask, rescue, log=log)
        n_r = len(rsc["index"])
        pos = np.concatenate([pos, rsc["positions"]])
        pos0 = None if pos0 is None else np.concatenate([pos0, rsc["positions"]])      # "before" shows them too
        ruv = np.concatenate([ruv, rsc["root_uv"]])
        source = np.concatenate([source, np.ones(n_r, np.int8)])
        kept = None if kept is None else np.concatenate([kept, np.zeros(n_r, bool)])
        origin = np.concatenate([origin, cut_b[0][rsc["index"]]])
        used_b = used_b.copy()
        used_b[cut_b[0][rsc["index"]]] = False
    if prog is not None:
        prog.begin("render")
    used_a = np.zeros(len(hair_a.positions), bool)
    used_a[idx_a[kept_a]] = True
    stats = dict(kept_a=int((source == 0).sum()), kept_b=int((source == 1).sum()), n=int(len(pos)), moved_out=int((~inside).sum()),
                 mask0_frac=float((placed & reg_b).sum() / max(reg_b.sum(), 1)),
                 mask_frac=float((mask & reg_b).sum() / max(reg_b.sum(), 1)), src_px=int(src.sum()),
                 placed_px=int(placed.sum()), d=[float(x) for x in d], deg=float(deg), orient=orient, preset=preset,
                 ms=round(1000 * (time.time() - t0)))
    if perm_info is not None:
        stats["perm"] = perm_info
    if latent_info is not None:
        stats["latent"] = latent_info
    if style_info is not None:
        stats["style"] = style_info
    if vinfo is not None:
        stats["viewkeep"] = vinfo
    if rsc is not None:
        stats["rescue"] = rsc["info"]
    lam = info.get("fm", {}).get("lam") if isinstance(info.get("fm"), dict) else None
    if lam is not None:
        stats["lam"] = float(lam)
    log(f"drag fusion {preset}: A {stats['kept_a']} moved (+{stats['moved_out']} off the scalp) + B {stats['kept_b']} "
        f"({stats['ms']} ms)")
    extra = {} if rsc is None else dict(rescued=np.arange(len(pos)) >= len(pos) - n_r, rescued_index=rsc["index"])
    return dict(**extra, seamfield=sfield, positions=pos, positions_pre=pos0, source=source, root_uv=ruv, mask=mask, mask0=placed, maps=None, soft=None,
                region=region, regions=[region_of(hair_a.root_uv) | placed, reg_b],
                used=[used_a, used_b], stats=_kstats(stats, kz, hz), info=info, src=src, cen=cen, origin=origin, moved=moved_a, kept=kept,
                mix=None if kz is None else 1 - kz["weight"], mask_soft=None if kz is None else kz["M"])
