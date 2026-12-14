"""Interactive stroke highlighting: pick a hair model file, draw on the photo, see the result live.

    bash run.sh [--run SL_s2] [--hair <spec>] [--image <photo>] [--port 7860] [--host 127.0.0.1] [--open]

Open http://127.0.0.1:7860 . Hair specs (strokeapp.hairsrc): a DiffLocks folder / strand .npz (listed from
../stroke_highlight/data/difflocks_mono, ../highlighting/reconstruction/data/difflocks/{real,synth}, data/hairs) or sample:<id> (GT hair
of a dataset sample, with GT metrics). A strand file without crop.json needs the photo it belongs to (image path).

While drawing (or after each stroke) the stroke goes to the model; the page shows the recolored photo, the predicted
front labels, the 2D head and a strand-rasterized 3D preview (drag to rotate). "save" writes
data/app/<time>__<name>/ (stroke.png, pred.npz, images, meta.json); a Blender render of a saved result is offline
(stroke_highlight: `bash run.sh infer --render`).
No dependencies beyond the training env: Python's http.server + a single page (strokeapp/app.html).
Models, data and the stroke-conditioned networks come from ../stroke_highlight (imported, never modified).
"""
from __future__ import annotations

import argparse
import base64
import collections
import io
import json
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
from PIL import Image

from stroke import common as C
from strokeapp import flow, fusion, hairsrc, live, raster, thumbs

HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.html")
FUSION_HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fusion.html")
OUT = os.path.join(hairsrc.APP_DATA, "app")
DEFAULT_RUNS = ("SV_b", "SV_a", "SL_s2")      # SV_*: fine-tuned with non-front views (draw from other angles)
DRAW_YAWS = list(range(-165, 181, 15))       # fusion page drawing views (orbit camera of stroke.views; 180 = back)
TRAIN_YAW = 70                                # the SV_* runs saw yaw 0 and |yaw| 15..70 (render_views)
HERE = os.path.dirname(os.path.abspath(__file__))
DRAG_HTML = os.path.join(HERE, "drag.html")
RECENT = os.path.join(OUT, "recent.json")     # recently loaded hairs (both pages), newest first
MAX_RESULTS = 6         # results kept per fusion page (= the pages' result tabs)
N_RECENT = 15
RECENT_LOCK = threading.Lock()                 # A and B are loaded at the same time when a page is reopened
FUSION_DEFAULT_B = ("braid", "twintails", "double_bun", "ponytail", "bun")   # fusion B default: a special hairstyle


def recent():
    try:
        return json.load(open(RECENT))
    except (OSError, ValueError):
        return []


def add_recent(spec, image, name):
    if not spec.startswith("sample:"):         # a path relative to the launch folder -> absolute
        spec = os.path.abspath(os.path.expanduser(spec))
    image = os.path.abspath(os.path.expanduser(image)) if image else None
    with RECENT_LOCK:
        r = [x for x in recent() if (x.get("spec"), x.get("image")) != (spec, image)]
        r = [dict(spec=spec, image=image, name=name, t=time.strftime("%Y-%m-%d %H:%M"))] + r
        os.makedirs(OUT, exist_ok=True)
        tmp = RECENT + ".tmp"
        with open(tmp, "w") as f:
            json.dump(r[:N_RECENT], f, indent=1, ensure_ascii=False)
        os.replace(tmp, RECENT)


def fusion_default_b(hairs):
    """a special hairstyle (braid first) from the haircs special group, or None"""
    special = [h for h in hairs if h["group"] == "haircs special"]
    for kind in FUSION_DEFAULT_B:
        for h in special:
            n = os.path.basename(h["spec"])
            if n.startswith(kind + "_") and n[len(kind) + 1:].isdigit():
                return h["spec"]
    return None


def runs():
    out = []
    if os.path.isdir(C.RUNS):
        for r in sorted(os.listdir(C.RUNS)):
            if os.path.exists(os.path.join(C.RUNS, r, "ckpt.pt")) and os.path.exists(os.path.join(C.RUNS, r, "config.json")):
                out.append(r)
    return out + ["proj"]


def view_runs():
    """runs fine-tuned with non-front views (config views > 0, e.g. SV_a / SV_b), best first (DEFAULT_RUNS order)"""
    out = []
    for r in runs():
        try:
            if float(json.load(open(os.path.join(C.RUNS, r, "config.json"))).get("views") or 0) > 0:
                out.append(r)
        except (OSError, ValueError):
            pass
    return sorted(out, key=lambda r: (DEFAULT_RUNS.index(r) if r in DEFAULT_RUNS else len(DEFAULT_RUNS), r))


def b64img(a, fmt=".jpg"):
    if a is None:
        return None
    ok, buf = cv2.imencode(fmt, cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return f"data:image/{'jpeg' if fmt == '.jpg' else 'png'};base64," + base64.b64encode(buf.tobytes()).decode()


def dataurl_mask(s):
    """PNG data URL from the page (stroke drawn opaque on transparent) -> (512, 512) bool"""
    raw = base64.b64decode(s.split(",", 1)[1])
    im = np.asarray(Image.open(io.BytesIO(raw)).convert("RGBA"))
    m = im[..., 3] > 127
    if m.shape != (512, 512):
        m = cv2.resize(m.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST).astype(bool)
    return m


def hex_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


def heat(p, hair=None):
    """2D head highlight prob -> color image (on hair only)"""
    if p is None:
        return None
    v = cv2.resize(p.astype(np.float32), (512, 512))
    c = cv2.applyColorMap((np.clip(v, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_MAGMA)[..., ::-1]
    if hair is not None:
        h = cv2.resize(hair.astype(np.float32), (512, 512))[..., None]
        c = (c * h + 30 * (1 - h)).astype(np.uint8)
    return c


class App:
    def __init__(self, run="SL_s2", device="cuda"):
        self.models, self.sessions = {}, {}
        self.run, self.device = run, device
        self.s = None             # current session
        self.r = None             # last prediction
        self.stroke = None
        self.strokes = {}         # yaw -> stroke mask of the last prediction
        self.lock = threading.Lock()
        self.log = []
        # fusion page: two sessions (slots a, b), their last predictions / strokes, the fused hair and its view cache
        self.fs, self.fr, self.fst = {}, {}, {}
        # the results of both pages, one per result tab: {tab id: fused hair + its view cache + what it was made from}
        self.results = dict(fusion=collections.OrderedDict(), drag=collections.OrderedDict())
        self.flock, self.vlock = threading.Lock(), threading.Lock()
        self.fprog = None         # fusion.Progress of the running / last fusion (polled by the page)
        self.hviews = {}          # bald head views (scalp texture coordinates), independent of the hairs

    def say(self, msg):
        print(msg, flush=True)
        self.log = (self.log + [time.strftime("%H:%M:%S ") + msg])[-50:]

    def model(self, run):
        if run not in self.models:
            from stroke import infer
            self.say(f"loading model {run} ...")
            self.models[run] = infer.load_model(run, self.device)
        return self.models[run]

    # ------------------------------------------------------------------ api
    def api_list(self, _):
        return dict(hairs=hairsrc.discover(), samples=hairsrc.samples("test"), runs=runs(), run=self.run,
                    recent=recent(), current=(self.s.hair.spec if self.s else None))

    def api_browse(self, q):
        """file picker (picker.js): folders / hair files under hairsrc.ROOTS only, + the virtual root GT samples"""
        root = q.get("root")
        if root == "GT samples":
            return dict(roots=[], root=root, rel="", parent=None,
                        entries=[dict(name=s, type="hair", spec="sample:" + s) for s in hairsrc.samples("test")])
        out = hairsrc.browse(root, q.get("rel", ""), q.get("kind", "hair"))
        if q.get("kind", "hair") == "hair":
            out["roots"].append(dict(label="GT samples", path="sample:<id>"))
        return out

    def api_recent(self, _):
        return dict(recent=recent())

    def _session(self, spec, image, m):
        """cached live.Session of a hair (call with self.lock held); shared by the main and the fusion page"""
        key = (spec, image)
        if key not in self.sessions:
            self.say(f"loading hair {spec} ...")
            self.sessions[key] = live.Session(hairsrc.load(spec, image), m, log=self.say)
            self.sessions[key].warm()
            used = [key] + [k for k, x in self.sessions.items() if x is self.s or x in self.fs.values()]
            while len(self.sessions) > 4:            # keep a few hairs (each ~100 k strands x 256 points), not ones in use
                old = next((k for k in self.sessions if k not in used), None)
                if old is None:
                    break
                self.sessions.pop(old)
        self.sessions[key].model = m
        return self.sessions[key]

    def api_load(self, q):
        spec, image = q["spec"], (q.get("image") or None)
        run = q.get("run") or self.run
        with self.lock:
            m = self.model(run)
            self.s, self.run, self.r, self.stroke = self._session(spec, image, m), run, None, None
        h = self.s.hair
        if int(q.get("wisps") or 0):                     # grouped now, so that the first stroke does not wait (~1 s)
            threading.Thread(target=self.s.wisp_ids, args=(int(q["wisps"]),), daemon=True).start()
        add_recent(spec, image, h.name)
        return dict(name=h.name, info=h.info, img=b64img(h.img), ref=b64img(h.ref), has_gt=h.labels is not None,
                    root_uv=h.root_uv is not None, blender_yaws=self.s.blender_yaws(),
                    sim=self._sim_row() is not None, run=run, n_strands=int(len(h.positions)))

    def api_model(self, q):
        with self.lock:
            m = self.model(q["run"])
            self.run = q["run"]
            for x in [self.s, *self.fs.values()]:
                if x is not None:
                    x.model = m
        return dict(run=self.run)

    def _sim_row(self):
        """dataset row whose simulated (evaluation) strokes fit this image, if any"""
        if self.s is None:
            return None
        h = self.s.hair
        if h.row is not None:
            return h.row
        key = h.info.get("image", "").replace("mono cache ", "") if h.info.get("image", "").startswith("mono cache ") else None
        if key is None:
            return None
        for r in C.rows():
            if C.key(r) == key:
                return r
        return None

    def api_draw_view(self, q):
        """the image to draw on at a yaw (live.Session.draw_view; the first call of a yaw ~1 s)"""
        if self.s is None:
            raise ValueError("load a hair first")
        y = int(q.get("draw_yaw", 0))
        v = self.s.draw_view(y)
        out = dict(img=b64img(v["img"]), src=v["src"], ref=b64img(v["ref"]) if v["ref"] is not None else None)
        if self.r is not None:
            out["labels_view"] = b64img(self.s.labels_view(self.r, y))
        return out

    def api_sim_stroke(self, q):
        from stroke import dataset as sds
        row = self._sim_row()
        if row is None:
            raise ValueError("no simulated strokes for this image (not a dataset sample)")
        y = int(q.get("draw_yaw", 0))
        if y:
            if y not in self.s.blender_yaws():
                raise ValueError(f"no simulated strokes at yaw {y} (only the rendered views {self.s.blender_yaws()})")
            row = dict(row, yaw=y)
        d = sds.load(row)
        st, _, meta = sds.fixed_stroke(row, int(q.get("k", 0)), d["s_precise"], d["s_hair"], d["s_regions"])
        rgba = np.zeros((512, 512, 4), np.uint8)
        rgba[st] = 255
        buf = io.BytesIO()
        Image.fromarray(rgba).save(buf, "PNG")
        return dict(stroke="data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
                    precise=b64img(np.repeat(d["s_precise"][..., None].astype(np.uint8) * 255, 3, 2), ".png"))

    def _outputs(self, q, r, preview=True):
        s = self.s
        col, mode = hex_rgb(q.get("color", "#ff3399")), q.get("mode", "strands")
        base = hex_rgb(q["base"]) if q.get("base") else None
        yaw, pitch = float(q.get("yaw", 0)), float(q.get("pitch", 0))
        out = dict(photo=b64img(s.photo(r, col, mode)), labels=b64img(s.labels_overlay(r)),
                   head=b64img(heat(r.get("hl2d"), r.get("hair2d"))))
        if int(q.get("draw_yaw", 0)):
            out["labels_view"] = b64img(s.labels_view(r, int(q["draw_yaw"])))
        if preview:
            out["preview"] = b64img(self._preview(q, r["lab"]))
            if q.get("gt") and s.hair.labels is not None:
                out["gt_preview"] = b64img(self._preview(q, s.hair.labels))
        return out

    def _preview(self, q, lab):
        """main page 3D preview: the hair with these strand labels, or (show = scalp) the bald head with the
        fraction of highlighted strands per root texel (base color -> highlight color)"""
        s = self.s
        col = hex_rgb(q.get("color", "#ff3399"))
        base = hex_rgb(q["base"]) if q.get("base") else None
        yaw, pitch = float(q.get("yaw", 0)), float(q.get("pitch", 0))
        if q.get("show") == "scalp":
            if s.hair.root_uv is None:
                raise ValueError("this hair file has no root_uv: no scalp view")
            b = s.base_rgb if base is None else live.srgb_to_lin(np.float32(base))
            tex = fusion.selection_texture(s.hair.root_uv, lab, live.srgb_to_lin(np.float32(col)), b)
            return raster.shade_head(self._hview(yaw, pitch, self._win(q)), tex)
        return s.preview(dict(lab=lab), col, yaw, pitch, base, self._win(q))

    def api_predict(self, q):
        if self.s is None:
            raise ValueError("load a hair first")
        if q.get("strokes"):           # {yaw: dataurl}: strokes drawn on several views (draw_view)
            sts = {int(y): dataurl_mask(u) for y, u in q["strokes"].items()}
        else:
            sts = {0: dataurl_mask(q["stroke"])}
        r = self.s.predict_multi(sts, float(q.get("threshold", 0.5)), int(q.get("wisps") or 0),
                                 bool(q.get("one_region")))
        self.r, self.strokes = r, sts
        self.stroke = sts.get(0, np.zeros((512, 512), bool))
        out = self._outputs(q, r)
        out["stats"] = r["stats"]
        return out

    def api_view(self, q):
        if self.s is None:
            raise ValueError("load a hair first")
        r = self.r or dict(lab=np.zeros(len(self.s.hair.positions), bool))
        out = dict(preview=b64img(self._preview(q, r["lab"])))
        if q.get("gt") and self.s.hair.labels is not None:
            out["gt_preview"] = b64img(self._preview(q, self.s.hair.labels))
        if self.r is not None and q.get("restyle"):
            out.update({k: v for k, v in self._outputs(q, self.r, preview=False).items()})
        return out

    def api_save(self, q):
        if self.s is None or self.r is None:
            raise ValueError("nothing to save")
        q = dict(q, win=None)                       # saved previews: never zoomed
        s, r = self.s, self.r
        name = s.hair.name.replace("/", "__").replace(" ", "_")
        od = os.path.join(OUT, time.strftime("%Y%m%d_%H%M%S") + "__" + name)
        os.makedirs(od, exist_ok=True)
        col = hex_rgb(q.get("color", "#ff3399"))
        Image.fromarray(self.stroke.astype(np.uint8) * 255).save(os.path.join(od, "stroke.png"))
        for y, st in self.strokes.items():          # strokes drawn on other views + the image they were drawn on
            if y and st.any():
                Image.fromarray(st.astype(np.uint8) * 255).save(os.path.join(od, f"stroke_yaw{y:+d}.png"))
                Image.fromarray(s.draw_view(y)["img"]).save(os.path.join(od, f"input_yaw{y:+d}.png"))
                Image.fromarray(s.labels_view(r, y)).save(os.path.join(od, f"labels_yaw{y:+d}.png"))
        Image.fromarray(s.hair.img).save(os.path.join(od, "input.png"))
        Image.fromarray(s.photo(r, col, q.get("mode", "strands"))).save(os.path.join(od, "photo_recolor.png"))
        Image.fromarray(s.labels_overlay(r)).save(os.path.join(od, "labels_front.png"))
        for y in (0, 45, -45, 180):
            Image.fromarray(s.preview(r, col, y)).save(os.path.join(od, f"preview_yaw{y}.png"))
            if s.hair.root_uv is not None:
                Image.fromarray(self._preview(dict(q, show="scalp", yaw=y, pitch=15), r["lab"])).save(
                    os.path.join(od, f"scalp_yaw{y}.png"))
        np.savez_compressed(os.path.join(od, "pred.npz"), prob=r["prob_raw"].astype(np.float16), selected=r["lab"],
                            hl2d=r["hl2d"] if r["hl2d"] is not None else np.zeros(0))
        json.dump(dict(spec=s.hair.spec, image=s.hair.info.get("image"), run=self.run, color=q.get("color"),
                       mode=q.get("mode"), stats=r["stats"], info=s.hair.info,
                       stroke_views={str(y): s.draw_view(y)["src"] for y, st in self.strokes.items() if st.any()}), open(os.path.join(od, "meta.json"), "w"),
                  indent=1)
        self.say(f"saved {od}")
        return dict(dir=od)

    # ------------------------------------------------------------------ fusion page (/fusion)
    @staticmethod
    def _perm_opts(q):
        """q.perm = "<warmup>/<steps>" (theta-only steps / theta + beta steps), q.perm_band = cm around the A / B seam
        (0 = the whole hair) -> strokeapp.perm options; perm "" / 0 = off"""
        v = str(q.get("perm") or "").strip()
        if not v or v == "0":
            return None
        from strokeapp import perm
        w, n = (int(x) for x in v.split("/"))
        return dict(perm.DEFAULTS, warmup=w, steps=n, band=float(q.get("perm_band") or 0))

    @staticmethod
    def _latent_sigma(q):
        """q.latent = sigma (texels) of the Gaussian-mask blend in the strand VAE's latent space (strokeapp.latent); None = off"""
        if q.get("preset") == fusion.KUNG:            # it has its own
            return None
        v = float(q.get("latent") or 0)
        if not 0 <= v <= 60:
            raise ValueError("latent: sigma 0 (off) .. 60 texels")
        return v or None

    # a result tab (q.tab): ~0.3 GB per 100 k strands, twice that with Perm -> the MAX_RESULTS last used ones per page
    def _result(self, page, q):
        """the fused hair of the page's result tab, None = nothing fused there (or dropped)"""
        with self.vlock:
            z = self.results[page].get(str(q.get("tab")))
            if z is not None:
                self.results[page].move_to_end(str(q.get("tab")))
        return z

    def _inputs(self, slots):
        """what a fusion is made from, taken when it starts (the page's hairs / strokes may change while it runs or later)"""
        return dict(hairs=[self.fs[k] for k in slots], base=[self.fs[k].base_rgb for k in slots], run=self.run,
                    pred=[self.fr.get(k) for k in slots], strokes=[dict(self.fst.get(k, {})) for k in slots])

    def _add_result(self, page, q, z, inputs, **args):
        """keep z as the tab's result, with its inputs (_inputs); its other yaws are rendered in the background (~0.6 s each) until it is replaced or closed"""
        tab, R = str(q.get("tab")), self.results[page]
        z.update(page=page, views={}, jit=raster.strand_jitter(len(z["positions"])),
                 args=dict(args, one_region=any(p["one_region"] for p in inputs["pred"] if p)), **inputs)
        with self.vlock:
            R[tab] = z
            R.move_to_end(tab)
            while len(R) > MAX_RESULTS:
                R.popitem(last=False)

        def warm():
            for y in sorted(range(-180, 180, 15), key=abs):
                if R.get(tab) is not z:
                    return
                self._zview(z, y, 0)
        threading.Thread(target=warm, daemon=True).start()

    def api_result_close(self, q):
        with self.vlock:
            self.results[q["page"]].pop(str(q.get("tab")), None)
        return {}

    @staticmethod
    def _need(z):
        if z is None:
            raise ValueError("這個分頁沒有融合結果（尚未融合，或因結果太多已釋放）：請按「融合」")
        return z

    def api_fusion_list(self, _):
        hairs = hairsrc.discover()
        return dict(hairs=hairs, samples=hairsrc.samples("test"), runs=runs(), run=self.run, recent=recent(),
                    default_b=fusion_default_b(hairs), view_runs=view_runs(), combines=list(fusion.COMBINES), presets=list(fusion.PRESETS),
                    perm=_perm_available(), current={k: v.hair.spec for k, v in self.fs.items()})

    def api_fusion_load(self, q):
        slot = q["slot"]
        if slot not in ("a", "b", "da", "db"):              # da / db: the drag page's A / B
            raise ValueError("slot: a / b (fusion page) or da / db (drag page)")
        spec, image = q["spec"], (q.get("image") or None)
        run = q.get("run") or self.run
        with self.lock:
            m = self.model(run)
            self.run = run
            self.fs[slot] = self._session(spec, image, m)
            self.fr.pop(slot, None), self.fst.pop(slot, None)
        s = self.fs[slot]
        h = s.hair
        add_recent(spec, image, h.name)

        def warm():                      # drawing views (side / back) in the background, ~1.5 s each the first time
            for y in s.blender_yaws() + sorted(DRAW_YAWS, key=lambda y: (abs(y) % 90 != 0, abs(y))):
                if self.fs.get(slot) is not s:
                    return
                s.draw_view(y)
        threading.Thread(target=warm, daemon=True).start()
        return dict(slot=slot, name=h.name, info=h.info, img=b64img(h.img), n_strands=int(len(h.positions)),
                    root_uv=h.root_uv is not None, run=run, blender_yaws=s.blender_yaws(), draw_yaws=DRAW_YAWS,
                    train_yaw=TRAIN_YAW)

    def _fslot(self, slot):
        if slot not in self.fs:
            raise ValueError(f"load hair {slot[-1].upper()} first")
        return self.fs[slot]

    @staticmethod
    def _overlay(s, lab, yaw):
        """strand labels (S,) bool over the slot's drawing view at yaw (0 = the photo)"""
        if int(yaw) == 0:
            return s.labels_overlay(dict(Lf=s._labels_front(lab)))
        return s.labels_view(dict(lab=lab), int(yaw))

    def api_fusion_predict(self, q):
        """strokes {yaw: dataurl} drawn on the slot's drawing views (fusion_draw_view): one forward per view, strand
        probability = max over the views (live.Session.predict_multi); labels over the photo and over draw_yaw"""
        slot = q["slot"]
        s = self._fslot(slot)
        if q.get("strokes"):
            sts = {int(y): dataurl_mask(u) for y, u in q["strokes"].items()}
        else:
            sts = {0: dataurl_mask(q["stroke"])}
        r = s.predict_multi(sts, float(q.get("threshold", 0.5)), int(q.get("wisps") or 0),
                            bool(q.get("one_region")))
        self.fr[slot], self.fst[slot] = r, {y: st for y, st in sts.items() if st.any()}
        y = int(q.get("draw_yaw", 0))
        return dict(slot=slot, labels=b64img(s.labels_overlay(r)), stats=r["stats"], draw_yaw=y,
                    labels_view=b64img(self._overlay(s, r["lab"], y)) if y else None)

    def api_fusion_draw_view(self, q):
        """the image to draw on for a slot at a yaw, with the predicted labels / the strands the fusion used over it"""
        slot = q["slot"]
        s = self._fslot(slot)
        y = int(q.get("draw_yaw", 0))
        v = s.draw_view(y)
        out = dict(slot=slot, draw_yaw=y, img=b64img(v["img"]), src=v["src"])
        if slot in self.fr:
            out["labels"] = b64img(self._overlay(s, self.fr[slot]["lab"], y))
        z = self._result("fusion" if slot in ("a", "b") else "drag", q)
        if z is not None and z["hairs"]["ab".index(slot[-1])] is s:          # (the tab may be of an earlier hair)
            out["used"] = b64img(self._overlay(s, z["used"]["ab".index(slot[-1])], y))
        return out

    def _colors(self, q, z):
        """per-strand albedo (linear) of a fused hair, q.colors = photo: each source's photo hair color; uniform: the
        photo hair color of one of them (q.uni = a / b) for the whole hair; source: the picked A / B colors"""
        if q.get("colors") == "source":
            cols = [live.srgb_to_lin(np.float32(hex_rgb(q.get(k, d)))) for k, d in (("col_a", "#3a6ee8"),
                                                                                    ("col_b", "#f0a020"))]
        else:
            cols = z["base"]
            if q.get("colors") == "uniform":
                cols = [cols[q.get("uni") == "b"]] * 2
        if z.get("mix") is not None and q.get("colors") != "source":      # base(kung): its color map = both colors blended
            w = z["mix"][:, None]                                          # (sRGB) by the same blurred mask
            c = [np.asarray(x, np.float32) ** (1 / 2.2) for x in cols]
            alb = (((1 - w) * c[0] + w * c[1]) ** 2.2).astype(np.float32)
        else:
            alb = np.where(z["source"][:, None] == 0, cols[0][None], cols[1][None]).astype(np.float32)
        return alb * z["jit"][:, None]

    @staticmethod
    def _win(q):
        """q.win = [x, y, zoom] of a zoomed preview (raster.view), None = the whole image"""
        if not q.get("win"):
            return None
        x, y, zoom = (float(v) for v in q["win"])
        return (x, y, min(zoom, 16.0)) if zoom > 1 else None

    @staticmethod
    def _zoomed(z, yaw, pitch, win, pre=False):
        pre = pre and z.get("positions_pre") is not None
        return raster.zoom_view(z.setdefault("zviews", collections.OrderedDict()),
                                z["positions_pre" if pre else "positions"], yaw, pitch, win, raster.head_center(), pre)

    def _seam(self, q, z):
        """close-ups of the junction of the two sources (raster.seam_views): each in the preview's colors and with the
        sources marked (the A / B colors)"""
        self._need(z)
        if "seam" not in z:
            z["seam"] = raster.seam_views(z["positions"], z["source"])
        places, n = z["seam"]
        zoom = min(max(float(q.get("seam_zoom", 4)), 1.5), 12.0)
        cols = [self._colors(x, z) for x in (q, dict(q, colors="source"))]
        out = []
        for p in places:
            win = tuple(min(max(p[k], 0.5 / zoom), 1 - 0.5 / zoom) for k in "xy") + (zoom,)
            v = self._zoomed(z, p["yaw"], p["pitch"], win, pre=q.get("show") == "pre")
            out.append(dict(yaw=p["yaw"], pitch=p["pitch"], win=win, images=[raster.shade(v, c) for c in cols]))
        return out, n

    def _seam_out(self, q, z):
        views, n = self._seam(q, z)
        return dict(n_seam=n, views=[dict(yaw=v["yaw"], pitch=v["pitch"], win=v["win"], img=b64img(v["images"][0]),
                                          marked=b64img(v["images"][1])) for v in views])

    def _save_seam(self, q, z, od):
        for i, v in enumerate(self._seam(dict(q, show="hair"), z)[0]):
            for im, sfx in zip(v["images"], ("", "_source")):
                Image.fromarray(im).save(os.path.join(od, f"seam{i}_yaw{v['yaw']}_pitch{v['pitch']}{sfx}.png"))

    def _flow(self, q, z, slots):
        """the scalp flow field of a fused hair and its |div| (strokeapp.flow; ~0.5-3 s once per result), q.show = pre:
        before Perm; q.flow = a / b: of that hair alone, as loaded (needs no fusion)
        -> (arrow image, |div| image, stats, flow.compute's result)"""
        def run(P, source):
            t0 = time.time()
            r = flow.compute(P)
            return r, flow.cell_sources(P, source, r), round(1000 * (time.time() - t0))
        if q.get("flow") in ("a", "b"):
            i = "ab".index(q["flow"])
            s = self._fslot(slots[i])
            if s.flow is None:
                s.flow = run(s.hair.positions, np.zeros(len(s.hair.positions), np.int8))
            r, src, ms = s.flow
            src = np.where(src == 0, i, src)                # the same hair may be loaded as A and as B
        else:
            self._need(z)
            pre = q.get("show") == "pre" and z.get("positions_pre") is not None
            k = "flow_pre" if pre else "flow"
            if k not in z:
                z[k] = run(z["positions_pre" if pre else "positions"], z["source"])
            r, src, ms = z[k]
        cols = [tuple(int(255 * v) for v in hex_rgb(q.get(c, d))) for c, d in (("col_a", "#3a6ee8"), ("col_b", "#f0a020"))]
        return (*flow.images(r, src, *cols), dict(flow.stats(r, src), ms=ms), r)

    def _flow_out(self, q, z, slots):
        arr, div, st, _ = self._flow(q, z, slots)
        return dict(flow=b64img(arr), div=b64img(div), stats=st)

    def _save_flow(self, q, z, od):
        arr, div, st, r = self._flow(dict(q, show="hair", flow=None), z, None)
        Image.fromarray(arr).save(os.path.join(od, "flow.png"))
        Image.fromarray(div).save(os.path.join(od, "div.png"))
        np.savez_compressed(os.path.join(od, "flow.npz"), vec=r["vec"], flux=r["flux"], ok=r["ok"], valid=r["valid"])
        return st

    def api_fusion_flow(self, q):
        return self._flow_out(q, self._result("fusion", q), ("a", "b"))

    def api_drag_flow(self, q):
        return self._flow_out(q, self._result("drag", q), ("da", "db"))

    def api_fusion_seam(self, q):
        return self._seam_out(q, self._result("fusion", q))

    def api_drag_seam(self, q):
        return self._seam_out(q, self._result("drag", q))

    def _zview(self, z, yaw, pitch, pre=False):
        """an unzoomed view of a result (cached with it); pre: before the Perm projection (when there was one)"""
        pre = pre and z.get("positions_pre") is not None
        k = (round(yaw / 5) * 5 % 360, round(pitch / 5) * 5, pre)
        v = z["views"].get(k)
        if v is None:
            v = raster.view(z["positions_pre" if pre else "positions"], k[0], k[1], center=raster.head_center())
            z["views"][k] = v
        return v

    def _hview(self, yaw, pitch, win=None):
        if win is not None:
            return raster.head_view(yaw, pitch, win=win)
        k = (round(yaw / 5) * 5 % 360, round(pitch / 5) * 5)
        if k not in self.hviews:
            self.hviews[k] = raster.head_view(*k)
        return self.hviews[k]

    def _root_head(self, q, slot, rgb):
        """a slot's bald head with its root region in one color (plain head: not loaded / no root_uv)"""
        s = self.fs.get(slot)
        tex = np.full((256, 256, 3), np.nan)
        if s is not None and s.hair.root_uv is not None:
            tex[fusion.region_of(s.hair.root_uv)] = rgb
        return raster.shade_head(self._hview(float(q.get("yaw", 0)), float(q.get("pitch", 0)), self._win(q)), tex)

    def _solo(self, q, slots):
        """q.show = a / b: that hairstyle alone as it was loaded (before any fusion), from the same camera as the fused
        hair; q.colors as in _colors"""
        i = "ab".index(q["show"])
        s = self._fslot(slots[i])
        if q.get("colors") == "source":
            k, d = (("col_a", "#3a6ee8"), ("col_b", "#f0a020"))[i]
            rgb = live.srgb_to_lin(np.float32(hex_rgb(q.get(k, d))))
        else:
            c = self.fs.get(slots[q.get("uni") == "b"]) if q.get("colors") == "uniform" else s
            rgb = (c or s).base_rgb                 # uniform, but that hair is not loaded yet: its own color
        v = raster.zoom_view(s.pviews, s.hair.positions, float(q.get("yaw", 0)), float(q.get("pitch", 0)),
                             self._win(q) or (0.5, 0.5, 1.0), raster.head_center(), keep=48,
                             head="perm" if q.get("head") == "perm" else None)
        return raster.shade(v, (rgb[None] * s.jit[:, None]).astype(np.float32))

    def _on_perm_head(self, q, z, slots):
        """q.head = perm: the fused hair (q.show = pre: before Perm; a / b: that hair alone) on Perm's own head"""
        if q.get("show") in ("a", "b"):
            return self._solo(q, slots)
        self._need(z)
        pre = q.get("show") == "pre" and z.get("positions_pre") is not None
        v = raster.zoom_view(z.setdefault("hviews", collections.OrderedDict()), z["positions_pre" if pre else "positions"],
                             float(q.get("yaw", 0)), float(q.get("pitch", 0)), self._win(q) or (0.5, 0.5, 1.0),
                             raster.head_center(), pre, keep=48, head="perm")
        return raster.shade(v, self._colors(q, z))

    @staticmethod
    def _pre(z):
        """file name part of the hair before the post-steps"""
        return "pre_post" if z["stats"].get("latent") else "pre_perm"

    def _save_perm_head(self, q, z, slots, od):
        if z["stats"].get("perm"):
            for y in (0, 45, -45, 180):
                Image.fromarray(self._on_perm_head(dict(q, show="hair", yaw=y, pitch=0), z, slots)).save(
                    os.path.join(od, f"preview_perm_head_yaw{y}.png"))

    def _fpreview(self, q, z=None):
        """the fused hair, or (show = scalp) A's and B's bald heads with their scalp textures (q.scalp: mask / mask0 / prob);
        no fusion yet (or the page has none: q.fused = false): the bald heads, A's roots in A's color, B's unused (gray)"""
        if q.get("head") == "perm":
            return self._on_perm_head(q, z or self._result("fusion", q), ("a", "b"))
        if q.get("show") in ("a", "b"):
            return self._solo(q, ("a", "b"))
        if q.get("fused") is False:
            ca = live.srgb_to_lin(np.float32(hex_rgb(q.get("col_a", "#3a6ee8"))))
            return raster.two_heads([self._root_head(q, "a", ca), self._root_head(q, "b", (0.3, 0.3, 0.3))])
        z = self._need(z or self._result("fusion", q))
        yaw, pitch = float(q.get("yaw", 0)), float(q.get("pitch", 0))
        if q.get("show") == "scalp":
            cols = [live.srgb_to_lin(np.float32(hex_rgb(q.get(k, d)))) for k, d in (("col_a", "#3a6ee8"),
                                                                                    ("col_b", "#f0a020"))]
            v = self._hview(yaw, pitch, self._win(q))
            texs = fusion.head_textures(z, q.get("scalp", "mask"), *cols)
            return raster.two_heads([raster.shade_head(v, t) for t in texs])
        win, pre = self._win(q), q.get("show") == "pre"
        v = self._zview(z, yaw, pitch, pre) if win is None else self._zoomed(z, yaw, pitch, win, pre)
        return raster.shade(v, self._colors(q, z))

    def api_fusion_run(self, q):
        combine = q.get("combine", "a")
        for k in ("a", "b"):
            self._fslot(k)
            if k not in self.fr and not (k == "b" and combine == "a"):   # combine a: B's strokes are optional
                raise ValueError(f"draw on hair {k.upper()} first")
        if not self.flock.acquire(blocking=False):
            raise RuntimeError("a fusion is already running")
        preset = q.get("preset", "none")
        prog = self.fprog = fusion.Progress("none" if combine == "strands" else preset, perm=self._perm_opts(q), latent=self._latent_sigma(q))
        try:
            return self._fusion_run(q, combine, prog)
        except Exception as e:
            prog.finish(error=f"{type(e).__name__}: {e}")
            raise

    def _fusion_run(self, q, combine, prog):
        try:
            sa, sb = self.fs["a"], self.fs["b"]
            inputs = self._inputs(("a", "b"))
            thr = float(q.get("threshold", 0.5))
            # merged masks: the one region is taken of the merged mask, not per hair (two single regions may hardly overlap)
            pk = "prob_all" if combine in ("weighted", "mean") else "prob"
            pb = self.fr["b"][pk] if "b" in self.fr else np.zeros(len(sb.hair.positions), np.float32)
            z = fusion.run(sa.hair, self.fr["a"][pk], sb.hair, pb, combine, q.get("preset", "none"), thr,
                           int(q.get("max_strands") or 0) or None, log=self.say, prog=prog, perm=self._perm_opts(q), latent=self._latent_sigma(q),
                           one_region=self.fr["a"]["one_region"])
            self._add_result("fusion", q, z, inputs, combine=combine, preset=q.get("preset", "none"), threshold=thr,
                             max_strands=q.get("max_strands"), perm=self._perm_opts(q), latent=self._latent_sigma(q))
        finally:
            self.flock.release()
        # on each slot's drawing view: A's strands that are replaced / B's strands that are taken
        dy = q.get("draw_yaws") or {}
        used_a = self._overlay(sa, z["used"][0], dy.get("a", 0))
        used_b = self._overlay(sb, z["used"][1], dy.get("b", 0))
        out = dict(masks=b64img(fusion.mask_sheet(z), ".png"), used_a=b64img(used_a), used_b=b64img(used_b),
                   preview=b64img(self._fpreview(q, z)), stats=z["stats"])
        prog.finish()
        return out

    def api_fusion_progress(self, _):
        return dict(running=False) if self.fprog is None else self.fprog.snapshot()

    def api_fusion_view(self, q):
        return dict(preview=b64img(self._fpreview(q)))

    def api_fusion_save(self, q):
        z = self._result("fusion", q)
        self._need(z)
        q = dict(q, win=None)                       # saved previews: never zoomed
        sa, sb = z["hairs"]
        name = "__".join(x.hair.name.replace("/", "_").replace(" ", "_") for x in (sa, sb))[:120]
        od = os.path.join(OUT, "fusion", time.strftime("%Y%m%d_%H%M%S") + "__" + name)
        os.makedirs(od, exist_ok=True)
        out = dict(positions=z["positions"], source=z["source"])
        if z["root_uv"] is not None:
            out["root_uv"] = z["root_uv"]
        np.savez(os.path.join(od, "fused_strands.npz"), **out)
        if z.get("positions_pre") is not None:            # before the latent blend / Perm (same strands)
            np.savez(os.path.join(od, f"fused_strands_{self._pre(z)}.npz"), **dict(out, positions=z["positions_pre"]))
        for k, s, pred, strokes in zip("ab", z["hairs"], z["pred"], z["strokes"]):
            Image.fromarray(s.hair.img).save(os.path.join(od, f"input_{k}.png"))
            if pred is not None:
                for y, st in strokes.items():      # stroke per drawing view (+ the image drawn on, non-front)
                    sfx = f"_yaw{y:+d}" if y else ""
                    Image.fromarray(st.astype(np.uint8) * 255).save(os.path.join(od, f"stroke_{k}{sfx}.png"))
                    if y:
                        Image.fromarray(s.draw_view(y)["img"]).save(os.path.join(od, f"input_{k}{sfx}.png"))
                np.save(os.path.join(od, f"prob_{k}.npy"), pred["prob_raw"].astype(np.float16))
                np.save(os.path.join(od, f"selected_{k}.npy"), pred["lab"])
        if z["mask"] is not None:
            Image.fromarray(z["mask"].astype(np.uint8) * 255).save(os.path.join(od, "mask.png"))
        if z["mask0"] is not None:
            Image.fromarray(z["mask0"].astype(np.uint8) * 255).save(os.path.join(od, "mask_stage1.png"))
        if z["region"] is not None:
            for y in (0, 90, 180, -90):
                Image.fromarray(self._fpreview(dict(q, show="scalp", scalp="mask", yaw=y, pitch=15), z)).save(
                    os.path.join(od, f"scalp_yaw{y}.png"))
        Image.fromarray(fusion.mask_sheet(z)).save(os.path.join(od, "masks.png"))
        for y in (0, 45, -45, 180):
            Image.fromarray(raster.shade(self._zview(z, y, 0), self._colors(q, z))).save(
                os.path.join(od, f"preview_yaw{y}.png"))
            if z.get("positions_pre") is not None:
                Image.fromarray(raster.shade(self._zview(z, y, 0, pre=True), self._colors(q, z))).save(
                    os.path.join(od, f"preview_{self._pre(z)}_yaw{y}.png"))
        if z.get("mask_soft") is not None:
            Image.fromarray((z["mask_soft"] * 255).round().astype(np.uint8)).save(os.path.join(od, "mask_kung_blurred.png"))
        self._save_seam(q, z, od)
        self._save_perm_head(q, z, ("a", "b"), od)
        self._save_flow(q, z, od)
        json.dump(dict(a=dict(spec=sa.hair.spec, image=sa.hair.info.get("image"), stroke_yaws=sorted(z["strokes"][0])),
                       b=dict(spec=sb.hair.spec, image=sb.hair.info.get("image"), stroke_yaws=sorted(z["strokes"][1])),
                       run=z["run"], **z["args"],
                       stats=z["stats"]), open(os.path.join(od, "meta.json"), "w"), indent=1, default=str)
        self.say(f"saved {od}")
        return dict(dir=od)

    # ------------------------------------------------------------------ drag fusion page (/drag)
    # A: circle a region (slot da, as on /fusion); B (slot db): no strokes. A's region on the scalp texture is dragged
    # over B's scalp; the strands rooted in it move along, B keeps its strands outside the placed region.
    def _dslots(self):
        for k in ("da", "db"):
            if k not in self.fs:
                raise ValueError(f"load hair {k[-1].upper()} first")
        return self.fs["da"], self.fs["db"]

    @staticmethod
    def _png(a):
        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(a)).save(buf, "PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    def api_drag_source(self, q):
        """scalp texture layers for the page as one 256 RGBA PNG: R = A's region (the part that is dragged), G = B's
        root region, B = scalp covered by the mesh; + the region's centroid (row, col)"""
        sa, sb = self.fs.get("da"), self.fs.get("db")
        S = fusion.scalp_maps()
        src, cen = np.zeros((256, 256), bool), [127.5, 127.5]
        if sa is not None and "da" in self.fr:
            if sa.hair.root_uv is None:
                raise ValueError("hair A has no root_uv: drag fusion needs scalp coordinates")
            src, cen = fusion.drag_source(sa.hair, self.fr["da"]["prob"])
        reg_b = fusion.region_of(sb.hair.root_uv) if sb is not None and sb.hair.root_uv is not None else np.zeros_like(src)
        im = np.zeros((256, 256, 4), np.uint8)
        im[..., 0], im[..., 1], im[..., 2], im[..., 3] = src * 255, reg_b * 255, S["valid"] * 255, 255
        return dict(tex=self._png(im), cen=[float(c) for c in cen], src_px=int(src.sum()))

    def api_drag_head(self, q):
        """the bald head at yaw / pitch: shaded image + its scalp texture coordinates per pixel as an RGBA PNG
        (R = texel row, G = texel col, A = 255 where the scalp is seen) for the page to paint the masks on while dragging"""
        yaw, pitch = float(q.get("yaw", 0)), float(q.get("pitch", 0))
        v = self._hview(yaw, pitch)
        img = raster.shade_head(v, np.full((256, 256, 3), np.nan))
        T = v["tex"]
        on = T[..., 0] >= 0
        rc = np.clip(np.floor(T * 256), 0, 255).astype(np.uint8)
        im = np.zeros(T.shape[:2] + (4,), np.uint8)
        im[..., 0], im[..., 1], im[..., 3] = rc[..., 0], rc[..., 1], on * 255
        return dict(img=b64img(img), tex=self._png(im))

    def _dpreview(self, q, z=None):
        """the fused hair, or (show = scalp) B's bald head: the placed region in A's color, the rest of B's roots in B's;
        no fusion yet (or the page has none: q.fused = false): B's bald head, its roots in B's color"""
        if q.get("head") == "perm":
            return self._on_perm_head(q, z or self._result("drag", q), ("da", "db"))
        if q.get("show") in ("a", "b"):
            return self._solo(q, ("da", "db"))
        if q.get("fused") is False:
            return self._root_head(q, "db", live.srgb_to_lin(np.float32(hex_rgb(q.get("col_b", "#f0a020")))))
        z = self._need(z or self._result("drag", q))
        yaw, pitch = float(q.get("yaw", 0)), float(q.get("pitch", 0))
        if q.get("show") == "scalp":
            ca, cb = [live.srgb_to_lin(np.float32(hex_rgb(q.get(k, d)))) for k, d in (("col_a", "#3a6ee8"),
                                                                                    ("col_b", "#f0a020"))]
            tex = np.full((256, 256, 3), np.nan)
            m = z["mask0"] if q.get("scalp") == "mask0" else z["mask"]
            tex[z["regions"][1]] = cb
            tex[m] = ca
            return raster.shade_head(self._hview(yaw, pitch, self._win(q)), tex)
        win, pre = self._win(q), q.get("show") == "pre"
        v = self._zview(z, yaw, pitch, pre) if win is None else self._zoomed(z, yaw, pitch, win, pre)
        return raster.shade(v, self._colors(q, z))

    def api_drag_run(self, q):
        sa, sb = self._dslots()
        if "da" not in self.fr:
            raise ValueError("circle a region on hair A first")
        d = [float(x) for x in (q.get("d") or [0, 0])]
        orient, preset = q.get("orient", "keep"), q.get("preset", "none")
        max_strands = int(q.get("max_strands") or 0) or None
        # one fusion at a time (shared with /fusion: the refine hooks report to one Progress, polled at fusion_progress)
        if not self.flock.acquire(blocking=False):
            raise RuntimeError("a fusion is already running")
        inputs = self._inputs(("da", "db"))
        prog = self.fprog = fusion.Progress(preset, perm=self._perm_opts(q), latent=self._latent_sigma(q))
        prog.names.update(memb_a="B 髮絲→格點", memb_b="A（移過來）髮絲→格點")
        try:
            z = fusion.drag_run(sa.hair, self.fr["da"]["prob"], sb.hair, d, float(q.get("deg", 0)), orient, preset,
                                max_strands, log=self.say, prog=prog, perm=self._perm_opts(q), latent=self._latent_sigma(q))
        except Exception as e:
            prog.finish(error=f"{type(e).__name__}: {e}")
            raise
        finally:
            self.flock.release()
        self._add_result("drag", q, z, inputs, d=d, deg=float(q.get("deg", 0)), orient=orient, preset=preset,
                         max_strands=max_strands, perm=self._perm_opts(q), latent=self._latent_sigma(q))
        dy = q.get("draw_yaws") or {}
        out = dict(preview=b64img(self._dpreview(q, z)), stats=z["stats"],
                   used_a=b64img(self._overlay(sa, z["used"][0], dy.get("a", 0))),
                   used_b=b64img(self._overlay(sb, z["used"][1], dy.get("b", 0))))
        prog.finish()
        return out

    def api_drag_view(self, q):
        return dict(preview=b64img(self._dpreview(q)))

    def api_drag_save(self, q):
        z = self._result("drag", q)
        self._need(z)
        q = dict(q, win=None)                       # saved previews: never zoomed
        sa, sb = z["hairs"]
        name = "__".join(x.hair.name.replace("/", "_").replace(" ", "_") for x in (sa, sb))[:120]
        od = os.path.join(OUT, "drag", time.strftime("%Y%m%d_%H%M%S") + "__" + name)
        os.makedirs(od, exist_ok=True)
        np.savez(os.path.join(od, "fused_strands.npz"), positions=z["positions"], source=z["source"], root_uv=z["root_uv"])
        if z.get("positions_pre") is not None:
            np.savez(os.path.join(od, f"fused_strands_{self._pre(z)}.npz"), positions=z["positions_pre"], source=z["source"],
                     root_uv=z["root_uv"])
        Image.fromarray(sa.hair.img).save(os.path.join(od, "input_a.png"))
        Image.fromarray(sb.hair.img).save(os.path.join(od, "input_b.png"))
        for y, st in z["strokes"][0].items():
            sfx = f"_yaw{y:+d}" if y else ""
            Image.fromarray(st.astype(np.uint8) * 255).save(os.path.join(od, f"stroke_a{sfx}.png"))
            if y:
                Image.fromarray(sa.draw_view(y)["img"]).save(os.path.join(od, f"input_a{sfx}.png"))
        np.save(os.path.join(od, "prob_a.npy"), z["pred"][0]["prob_raw"].astype(np.float16))
        np.save(os.path.join(od, "selected_a.npy"), z["pred"][0]["lab"])
        Image.fromarray(z["src"].astype(np.uint8) * 255).save(os.path.join(od, "mask_a_source.png"))
        Image.fromarray(z["mask0"].astype(np.uint8) * 255).save(os.path.join(od, "mask_a_placed.png"))
        Image.fromarray(z["mask"].astype(np.uint8) * 255).save(os.path.join(od, "mask_final.png"))   # after refine
        Image.fromarray((z["regions"][1] & ~z["mask"]).astype(np.uint8) * 255).save(os.path.join(od, "mask_b.png"))
        for y in (0, 45, -45, 180):
            Image.fromarray(raster.shade(self._zview(z, y, 0), self._colors(q, z))).save(
                os.path.join(od, f"preview_yaw{y}.png"))
            if z.get("positions_pre") is not None:
                Image.fromarray(raster.shade(self._zview(z, y, 0, pre=True), self._colors(q, z))).save(
                    os.path.join(od, f"preview_{self._pre(z)}_yaw{y}.png"))
            Image.fromarray(self._dpreview(dict(q, show="scalp", yaw=y, pitch=15), z)).save(
                os.path.join(od, f"scalp_yaw{y}.png"))
        if z.get("mask_soft") is not None:
            Image.fromarray((z["mask_soft"] * 255).round().astype(np.uint8)).save(os.path.join(od, "mask_kung_blurred.png"))
        self._save_seam(q, z, od)
        self._save_perm_head(q, z, ("da", "db"), od)
        self._save_flow(q, z, od)
        json.dump(dict(a=dict(spec=sa.hair.spec, image=sa.hair.info.get("image"), stroke_yaws=sorted(z["strokes"][0])),
                       b=dict(spec=sb.hair.spec, image=sb.hair.info.get("image")), run=z["run"], **z["args"],
                       cen=[float(c) for c in z["cen"]], stats=z["stats"]),
                  open(os.path.join(od, "meta.json"), "w"), indent=1, default=str)
        self.say(f"saved {od}")
        return dict(dir=od)

    def api_log(self, _):
        return dict(log=self.log)


def _perm_available():
    from strokeapp import perm
    return perm.available()


def handler(app):
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            b = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self._send(200, open(HTML, "rb").read(), "text/html; charset=utf-8")
            if self.path.split("?")[0] in ("/picker.js", "/slot.js", "/preview.js"):
                return self._send(200, open(os.path.join(HERE, self.path.split("?")[0][1:]), "rb").read(),
                                  "text/javascript; charset=utf-8")
            if self.path.split("?")[0] in ("/drag", "/drag.html"):
                return self._send(200, open(DRAG_HTML, "rb").read(), "text/html; charset=utf-8")
            if self.path.split("?")[0] in ("/fusion", "/fusion.html"):
                return self._send(200, open(FUSION_HTML, "rb").read(), "text/html; charset=utf-8")
            if self.path.startswith("/api/thumb?"):         # picker preview: 4-view PNG of a hair (cached)
                from urllib.parse import parse_qs, urlsplit
                spec = parse_qs(urlsplit(self.path).query).get("spec", [""])[0]
                try:
                    b = thumbs.get(spec)
                except Exception as e:  # noqa: BLE001
                    return self._send(404, dict(error=f"{type(e).__name__}: {e}"))
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(b)))
                self.send_header("Cache-Control", "max-age=600")
                self.end_headers()
                return self.wfile.write(b)
            if self.path.startswith("/api/"):
                return self._api(self.path[5:].split("?")[0], {})
            self._send(404, dict(error="not found"))

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            q = json.loads(self.rfile.read(n) or b"{}")
            return self._api(self.path[5:], q)

        def _api(self, name, q):
            f = getattr(app, "api_" + name, None)
            if f is None:
                return self._send(404, dict(error=f"no api {name}"))
            try:
                self._send(200, f(q))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                app.say(f"error in {name}: {e}")
                self._send(500, dict(error=f"{type(e).__name__}: {e}"))
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="../stroke_highlight/data/runs/<run> checkpoint, or proj (no learning); "
                    "default: the newest of DEFAULT_RUNS that exists (view-trained first)")
    ap.add_argument("--hair", default=None, help="hair spec to load at start (strokeapp.hairsrc)")
    ap.add_argument("--image", default=None, help="photo for a strand file without crop.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--open", action="store_true", help="open the page in the default browser")
    ap.add_argument("--no-thumbs", action="store_true", help="do not pre-render the picker's hair previews at start "
                    "(they are still rendered on demand)")
    a = ap.parse_args()
    a.run = a.run or next(r for r in DEFAULT_RUNS if os.path.exists(os.path.join(C.RUNS, r, "ckpt.pt")))
    app = App(a.run)
    app.model(a.run)
    if a.hair:
        app.api_load(dict(spec=a.hair, image=a.image, run=a.run))
    if not a.no_thumbs:                             # picker previews: render the missing ones in the background
        thumbs.prerender_async([h["spec"] for h in hairsrc.discover()]
                               + ["sample:" + x for x in hairsrc.samples("test")], log=app.say)
    srv = ThreadingHTTPServer((a.host, a.port), handler(app))
    url = f"http://{a.host}:{a.port}/"
    print("serving", url, flush=True)
    if a.open:
        import webbrowser
        webbrowser.open(url)
    srv.serve_forever()


if __name__ == "__main__":
    main()
