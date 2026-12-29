"""Interactive inference on one loaded hair: everything that does not depend on the stroke is computed once per hair
(strand subsample + projection + visibility, propagation weights to all strands, strand-id maps per view), so a new
stroke costs one network forward (~0.1 s for strokelift on a 4060 Ti) + a few ms of recoloring.

    s = Session(hairsrc.load(spec), model)          # model: nn.Module from infer.load_model, or "proj"
    r = s.predict(stroke_mask_512)                   # dict(prob (S,), hl2d, hair2d, stats)
    s.photo(r, hl_rgb)  /  s.labels_overlay(r)  /  s.preview(r, hl_rgb, yaw=30)   -> uint8 images

Drawing from other angles (models trained with stroke_highlight's non-front views, e.g. SV_a / SV_b):
    v = s.draw_view(yaw)                             # image the user draws on at this yaw (orbit camera of the training
                                                     # views): Blender mono render when the sample has one, else raster
    r = s.predict_multi({0: stroke_front, 40: stroke_side})   # per-view strand probs, combined by max (union)
    s.labels_view(r, yaw)                            # predicted labels over that view's image
"""
from __future__ import annotations

import collections
import threading
import time
import zlib

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from recon import crop, geometry as geo, infer as rinf
from stroke import dataset as sds, train as T, views as V
from strokeapp import geosel, raster, region, wisps

HL_OVERLAY, BASE_OVERLAY = np.array([255, 30, 30]), np.array([30, 200, 60])


def srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


@torch.no_grad()
def predict_full(model, it, device="cuda"):
    """-> strand prob (K,), 2D highlight ratio (256^2) and 2D hair prob (256^2) (None, None for proj)"""
    if model == "proj":
        return T.proj_baseline(it), None, None
    b = sds.collate([it])
    b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in b.items()}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        o = model(b)
    sm = torch.softmax(o["seg2d"].float(), 1)
    sm = F.interpolate(sm, size=(256, 256), mode="bilinear", align_corners=False)[0]
    hl = sm[3] / (sm[2] + sm[3]).clamp(min=1e-6)
    return (torch.sigmoid(o["strand_logit"].float())[0].cpu().numpy(), hl.cpu().numpy(),
            (sm[2] + sm[3]).cpu().numpy())


class Session:
    def __init__(self, hair, model, seed=None, log=print):
        t0 = time.time()
        self.hair, self.model = hair, model
        self.lock = threading.Lock()           # network / prediction
        self.vlock = threading.Lock()          # view cache (raster is CPU only: warming views never blocks a stroke)
        P = hair.positions
        seed = zlib.crc32(hair.spec.encode()) if seed is None else seed
        self.item, self.idx, _ = rinf.hair_item(hair.img, P, seed, align=hair.align)
        # propagation of the K predicted strands to every strand: fixed neighbors / weights (geo.propagate)
        from scipy.spatial import cKDTree
        D = P[:, geo.point_index(8, P.shape[1])]
        D = np.concatenate([D[:, 0], D[:, D.shape[1] // 2], D[:, -1]], 1)
        d, j = cKDTree(D[self.idx]).query(D, k=4)
        w = 1.0 / (d + 1e-4)
        self.pj, self.pw = j, (w / w.sum(1, keepdims=True)).astype(np.float32)
        self.views = {}
        self.zviews = collections.OrderedDict()   # zoomed previews (raster.zoom_view)
        self.flow = None                          # (flow.compute, cell_sources, ms) of this hair (the app's flow panel)
        self.pviews = collections.OrderedDict()   # this hair alone on the fusion pages (centered on the head)
        self.dviews = {}                       # yaw -> drawing view (draw_view)
        self.gviews = {}                       # yaw -> the 3D hair's rasterization to draw on (geo_view, sel = geo)
        self.pcache = {}                       # yaw -> (stroke key, network outputs) of the last predict_multi
        self.wcache, self.wlock = {}, threading.Lock()      # wisp count -> wisp id per strand (wisps.cluster)
        self._ruv = None
        self.front = self._front_ids()
        self.jit = raster.strand_jitter(len(P))
        self.base_rgb = self._base_color()
        self.gt_front = None
        if hair.labels is not None:
            self.gt_front = self._labels_front(hair.labels)
        log(f"session ready: {hair.name}  {len(P)} strands  ({time.time() - t0:.1f} s)")

    # ---------------------------------------------------------------- per-hair precomputation
    def view(self, yaw=0.0, pitch=0.0):
        k = (round(yaw / 5) * 5 % 360, round(pitch / 5) * 5)
        with self.vlock:
            v = self.views.get(k)
        if v is None:                  # computed outside the lock: a cached view never waits for one being warmed
            v = raster.view(self.hair.positions, k[0], k[1])
            with self.vlock:
                self.views[k] = v
        return v

    def wisp_ids(self, k):
        """(S,) wisp id of every strand, for about k wisps (strokeapp.wisps; computed once per k, < 1 s)"""
        k = int(k)
        with self.wlock:
            if k not in self.wcache:
                self.wcache[k] = wisps.cluster(self.hair.positions, k)
            return self.wcache[k]

    def part_ids(self, n):
        """(S,) PCA partition of the strands into about n parts (geosel.pca_parts; computed once per n, ~1 s)"""
        k = ("pca", int(n))
        with self.wlock:
            if k not in self.wcache:
                self.wcache[k] = geosel.pca_parts(self.hair.positions, int(n))
            return self.wcache[k]

    def root_uv(self):
        """(S, 2) the strands' roots on the scalp texture; a strand file without root_uv: the closest scalp points"""
        with self.wlock:
            if self._ruv is None:
                self._ruv = self.hair.root_uv
                if self._ruv is None:
                    from strokeapp import prep_haircs
                    self._ruv = prep_haircs.scalp_attrs(self.hair.positions[:, 0].astype(np.float64))[0]
            return self._ruv

    def warm(self, yaws=range(-180, 180, 15), pitches=(0,)):
        """fill the view cache in the background (each view ~0.6 s once)"""
        def run():
            for p in pitches:
                for y in sorted(yaws, key=abs):
                    self.view(y, p)
        t = threading.Thread(target=run, daemon=True)
        t.start()
        return t

    def _front_ids(self):
        """front strand id per pixel in this image's crop (aligned for real photos)"""
        ids = self.view(0, 0)["ids"]
        if self.hair.align is None:
            return ids
        A = self.hair.align            # as recon.infer.warp_labels, for int ids
        n = ids.shape[0]
        M = A.copy()
        M[:, 2] = M[:, 2] * n + 0.5 * (M[:, 0] + M[:, 1]) - 0.5
        return cv2.warpAffine(ids.astype(np.float32), M, (n, n), flags=cv2.INTER_NEAREST,
                              borderValue=raster.NONE_ID).round().astype(np.int32)

    def _labels_front(self, lab):
        L = np.zeros(self.front.shape, np.uint8)
        h = self.front >= 0
        L[self.front == raster.BODY_ID] = geo.BODY
        L[h] = np.where(lab[self.front[h]], geo.HL, geo.BASE)
        return L

    def _base_color(self):
        """the hair's color in the photo (median over the front hair pixels), linear RGB"""
        m = self.front >= 0
        px = self.hair.img[m] if m.sum() > 50 else self.hair.img.reshape(-1, 3)
        return srgb_to_lin(np.median(px, 0) / 255.0).astype(np.float32)

    # ---------------------------------------------------------------- drawing views (non-front angles)
    def blender_yaws(self):
        """yaws with a Blender mono render of this sample (stroke_highlight render_views / prep_views)"""
        row = self.hair.row
        if row is None:
            return []
        from stroke import prep_views as PV
        import glob
        import os
        out = []
        for f in glob.glob(PV.vpath(row, 0, "").replace("@yaw+0", "@yaw*") + ".png"):
            if not f.endswith("_dyed.png"):
                out.append(int(os.path.basename(f).rsplit("@yaw", 1)[1][:-4]))
        return sorted(out)

    def draw_view(self, yaw):
        """yaw 0 = the photo / front crop (self.item). Otherwise dict(img, item, ids, src, ref): the image the user
        draws on from the training views' orbit camera (stroke.views), the model input for it (the same K strands as
        the front, view-relative positions), the strand id map of that camera (labels_view) and the image source:
        'blender' (the sample's mono render of this yaw) or 'raster' (strand rasterization in the photo's hair color:
        not the training domain)"""
        yaw = int(yaw)
        if yaw == 0:
            return dict(img=self.hair.img, item=self.item, ids=self.front, src="photo", ref=self.hair.ref)
        with self.vlock:
            v = self.dviews.get(yaw)
        if v is not None:
            return v
        P = self.hair.positions
        rv = raster.view(P, camera=V.camera(yaw))
        src, ref = "raster", None
        if yaw in self.blender_yaws():
            from stroke import prep_views as PV
            from PIL import Image
            img = np.asarray(Image.open(PV.vpath(self.hair.row, yaw, ".png")).convert("RGB"))
            ref = np.asarray(Image.open(PV.vpath(self.hair.row, yaw, "_dyed.png")).convert("RGB"))
            src = "blender"
        else:
            img = self._raster_img(rv)
            # outside the 512 render frame the training crops are black (the body is cut at the frame)
            (x0, y0), (x1, y1) = crop.to_crop(np.array([[0.0, 0.0], [geo.RES, geo.RES]]) - 0.5, crop.synth_box(), 512)
            img[: max(int(np.ceil(y0)), 0)] = 0
            img[int(y1) + 1:] = 0
            img[:, : max(int(np.ceil(x0)), 0)] = 0
            img[:, int(x1) + 1:] = 0
        Z, _ = V.zbuffer(P, np.zeros(len(P), bool), yaw)
        Pv, uv, gap = V.strand_inputs(P, Z, crop.synth_box(), self.idx, yaw)
        it = dict(self.item)
        it.update(img=torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0,
                  uv=torch.from_numpy(uv.astype(np.float32)), pos=torch.from_numpy(Pv.astype(np.float32)),
                  gap=torch.from_numpy(np.minimum(gap, 60).astype(np.float32)), vis=torch.from_numpy(gap <= geo.VIS_TOL))
        v = dict(img=img, item=it, ids=rv["ids"], src=src, ref=ref)
        with self.vlock:
            self.dviews[yaw] = v
        return v

    def _raster_img(self, rv):
        """a strand rasterization in the photo's hair color, black background"""
        alb = np.broadcast_to(self.base_rgb, (len(self.hair.positions), 3)) * self.jit[:, None]
        return raster.shade(rv, alb.astype(np.float32), bg=(0, 0, 0), body_rgb=(0.85, 0.8, 0.8))

    def geo_view(self, yaw):
        """sel = geo: the 3D hair itself to draw on at yaw (also 0: not the photo), from the drawing views' orbit camera
        (stroke.views.camera), dict(img, ids, src='3d'); the strokes are decided on its strand id map (geosel)"""
        yaw = int(yaw)
        with self.vlock:
            v = self.gviews.get(yaw)
        if v is None:
            rv = raster.view(self.hair.positions, camera=V.camera(yaw))
            v = dict(img=self._raster_img(rv), ids=rv["ids"], src="3d", ref=None)
            with self.vlock:
                self.gviews[yaw] = v
        return v

    def strokes_in_view(self, strokes, sel="net"):
        """{yaw: stroke} as drawn -> on the drawing camera's raster of the 3D hair (stroke.views.camera): only a stroke on a real photo
        (yaw 0, not sel = geo) differs, by the photo's alignment (the inverse of _front_ids)"""
        out = {}
        for y, st in (strokes or {}).items():
            st = np.asarray(st).astype(np.uint8)
            if st.shape != (512, 512):
                st = cv2.resize(st, (512, 512), interpolation=cv2.INTER_NEAREST)
            if int(y) == 0 and sel != "geo" and self.hair.align is not None:
                M, n = self.hair.align.copy(), 512
                M[:, 2] = M[:, 2] * n + 0.5 * (M[:, 0] + M[:, 1]) - 0.5
                st = cv2.warpAffine(st, M, (n, n), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
            if st.any():
                out[int(y)] = st > 0
        return out

    def stroke_view(self, yaw, sel="net"):
        """the image the strokes of yaw are drawn on in this selection mode"""
        return self.geo_view(yaw) if sel == "geo" else self.draw_view(yaw)

    def labels_view(self, r, yaw, sel="net"):
        """predicted labels over the drawing view's image (red = highlight, green = base)"""
        v = self.stroke_view(yaw, sel)
        if int(yaw) == 0 and sel != "geo":
            return self.labels_overlay(r)
        I = v["ids"]
        ov = v["img"].astype(np.float32).copy()
        h = I >= 0
        hl = np.zeros(I.shape, bool)
        hl[h] = r["lab"][I[h]]
        base = h & ~hl
        ov[hl] = 0.4 * ov[hl] + 0.6 * HL_OVERLAY
        ov[base] = 0.75 * ov[base] + 0.25 * BASE_OVERLAY
        return ov.astype(np.uint8)

    # ---------------------------------------------------------------- per stroke
    def predict(self, stroke, threshold=0.5):
        return self.predict_multi({0: stroke}, threshold)

    def predict_multi(self, strokes, threshold=0.5, n_wisps=0, one_region=False, sel="net", n_parts=512):
        """strokes: {yaw: (H, W) bool} drawn on draw_view(yaw). Each non-empty view is one forward; a strand's
        probability is the max over the views (each stroke adds highlight). hl2d / hair2d: the front's if drawn,
        else the first view's.
        n_wisps > 0: the hair is grouped into that many wisps and the selection is decided per wisp, as the majority of
        its strands (wisps.vote); prob is then 0 / 1, prob_raw the network's
        one_region: after that, only one connected area of the scalp stays selected (region.one); prob is 0 elsewhere,
        prob_all the one before that
        sel: net = the stroke network on the drawn images; geo = no network: strokes drawn on geo_view (the 3D hair), strands
        decided by direct projection + PCA partition (geosel, n_parts parts); hl2d / hair2d are then None"""
        t0 = time.time()
        sts = {}
        for yaw, stroke in strokes.items():
            st = np.asarray(stroke, bool)
            if st.shape != (512, 512):
                st = cv2.resize(st.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST).astype(bool)
            if st.any():
                sts[int(yaw)] = st
        if not sts:
            S = len(self.hair.positions)
            return dict(prob=np.zeros(S, np.float32), prob_all=np.zeros(S, np.float32), prob_raw=np.zeros(S, np.float32), lab=np.zeros(S, bool), one_region=bool(one_region), hl2d=None, hair2d=None,
                        sel=sel, stats=dict(ms=0, pred_frac=0.0, empty=True, sel=sel))
        if sel == "geo":
            prob, gstats = geosel.score({y: (self.geo_view(y)["ids"], st) for y, st in sts.items()}, self.part_ids(n_parts))
            return self._finish(prob, None, None, t0, threshold, n_wisps, one_region, sts, sel, gstats)
        p, hl2d, hair2d = None, None, None
        for yaw in sorted(sts, key=abs):
            # a view whose stroke did not change since the last call (same model) is not run again
            it = self.draw_view(yaw)["item"]
            key = (id(self.model), id(it), zlib.crc32(np.packbits(sts[yaw]).tobytes()))
            hit = self.pcache.get(yaw)
            if hit is not None and hit[0] == key:
                pk, h2, hr2 = hit[1]
            else:
                with self.lock:
                    it["stroke"] = torch.from_numpy(sds.stroke_channels(sts[yaw]))
                    pk, h2, hr2 = predict_full(self.model, it)
                self.pcache[yaw] = (key, (pk, h2, hr2))
            p = pk if p is None else np.maximum(p, pk)
            if hl2d is None:
                hl2d, hair2d = h2, hr2
        return self._finish((p[self.pj] * self.pw).sum(1), hl2d, hair2d, t0, threshold, n_wisps, one_region, sts, sel)

    def _finish(self, prob, hl2d, hair2d, t0, threshold, n_wisps, one_region, sts, sel, gstats=None):
        """strand probabilities (S,) -> predict_multi's result: threshold, wisp vote, one region, front labels"""
        t1 = time.time()
        lab, raw, wstats = prob >= threshold, prob, None
        if n_wisps:
            w = self.wisp_ids(n_wisps)
            lab0, lab = lab, wisps.vote(lab, w)
            prob = lab.astype(np.float32)
            wstats = dict(n=int(w.max()) + 1, selected=int(len(np.unique(w[lab]))), added=int((lab & ~lab0).sum()),
                          removed=int((lab0 & ~lab).sum()), strands=int(lab0.sum()))
        rstats, pall = None, prob
        if one_region:
            o = region.one(self.root_uv(), lab, prob)
            lab, prob = lab & o["zone"], np.where(o["zone"], prob, 0.0).astype(np.float32)
            rstats = dict(parts=o["parts"], dropped=o["dropped"])
        Lf = self._labels_front(lab)
        stats = dict(ms_net=round(1000 * (t1 - t0)), ms=round(1000 * (time.time() - t0)),
                     pred_frac=float(lab.mean()), front_hl_px=int((Lf == geo.HL).sum()), views=sorted(sts),
                     wisps=wstats, region=rstats, sel=sel, geo=gstats)
        if self.hair.labels is not None:
            stats["iou_all"] = T.iou(lab, self.hair.labels)
            stats["iou2d_front"] = rinf.iou2d(Lf, self.gt_front)[0]
        return dict(prob=prob, prob_all=pall, prob_raw=raw, lab=lab, one_region=bool(one_region), Lf=Lf, hl2d=hl2d, hair2d=hair2d, sel=sel,
                    stats=stats)

    # ---------------------------------------------------------------- outputs
    def mask2d(self, r, mode="strands"):
        """(512, 512) float highlight mask on the photo: from the predicted strands (3D-consistent) or the 2D head"""
        if mode == "2d" and r.get("hl2d") is not None:
            m = ((r["hl2d"] > 0.5) & (r["hair2d"] > 0.5)).astype(np.float32)
            return cv2.resize(m, (512, 512), interpolation=cv2.INTER_LINEAR)
        if r.get("Lf") is None:
            return np.zeros((512, 512), np.float32)
        return cv2.GaussianBlur((r["Lf"] == geo.HL).astype(np.float32), (0, 0), 0.7)

    def photo(self, r, hl_rgb, mode="strands", strength=0.85):
        """recolor the photo where highlighted: target color x the photo's shading (luminance relative to the hair)"""
        x = self.hair.img.astype(np.float32) / 255.0
        lin = srgb_to_lin(x)
        Y = lin @ np.float32([0.2126, 0.7152, 0.0722])
        m = self.mask2d(r, mode)
        hair = self.front >= 0
        Yref = float(np.median(Y[hair])) if hair.sum() > 50 else float(Y.mean())
        tgt = srgb_to_lin(np.float32(hl_rgb))
        shade = np.clip(Y / max(Yref, 1e-4), 0, 3) ** 0.8
        out = np.clip(tgt[None, None] * shade[..., None], 0, 1)
        a = (m * strength)[..., None]
        res = lin * (1 - a) + out * a
        return (np.clip(res, 0, 1) ** (1 / 2.4) * 255).astype(np.uint8)

    def labels_overlay(self, r):
        ov = self.hair.img.astype(np.float32).copy()
        Lf = r.get("Lf")
        if Lf is not None:
            hl, base = Lf == geo.HL, Lf == geo.BASE
            ov[hl] = 0.4 * ov[hl] + 0.6 * HL_OVERLAY
            ov[base] = 0.75 * ov[base] + 0.25 * BASE_OVERLAY
        return ov.astype(np.uint8)

    def preview(self, r, hl_rgb, yaw=0.0, pitch=0.0, base_rgb=None, win=None):
        """strand rasterization of the hair with the predicted labels, from an orbit view (win: zoomed, raster.view)"""
        v = self.view(yaw, pitch) if win is None else raster.zoom_view(self.zviews, self.hair.positions, yaw, pitch, win)
        base = self.base_rgb if base_rgb is None else srgb_to_lin(np.float32(base_rgb))
        alb = np.where(r["lab"][:, None], srgb_to_lin(np.float32(hl_rgb))[None], base[None]).astype(np.float32)
        alb = alb * self.jit[:, None]
        return raster.shade(v, alb, gamma=2.2)

    def gt_preview(self, yaw=0.0, pitch=0.0):
        if self.hair.labels is None:
            return None
        return self.preview(dict(lab=self.hair.labels), (1.0, 0.2, 0.8), yaw, pitch)
