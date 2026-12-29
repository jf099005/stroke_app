"""Interactive stroke highlighting: pick a hair model file, draw on the photo, see the result live.

    bash run.sh [--run SL_s2] [--hair <spec>] [--image <photo>] [--port 7860] [--host 127.0.0.1] [--open]

Open http://127.0.0.1:7860 (= drag fusion, drag.html; this single-hair page is at /live, fusion at /fusion). Hair specs (strokeapp.hairsrc): a DiffLocks folder / strand .npz (listed from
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
import contextlib
import io
import json
import os
import re
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
from PIL import Image

from stroke import common as C
from strokeapp import chain, flow, fusion, gptexport, hairsrc, holefill, live, raster, scalpflow, thumbs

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
MAX_REGIONS = 6         # drag page: regions fused onto one base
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


# q.holefill -> strokeapp.holefill.fill options ("" = off)
HOLEFILL_MODES = dict(latent=dict(space="latent", base="best", edit="field"),      # the default
                      latent_none=dict(space="latent", base="best", edit="none"),
                      latent_grad=dict(space="latent", base="best", edit="grad"),
                      **{"3d": dict(space="3d")})


def b64img(a, fmt=".jpg"):
    if a is None:
        return None
    ok, buf = cv2.imencode(fmt, cv2.cvtColor(np.ascontiguousarray(a), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    return f"data:image/{'jpeg' if fmt == '.jpg' else 'png'};base64," + base64.b64encode(buf.tobytes()).decode()


def b64img_rgba(a):
    """(H, W, 4) uint8 -> PNG data URL (keeps the alpha channel)"""
    buf = io.BytesIO()
    Image.fromarray(a, "RGBA").save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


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


def _flow_betas(q):
    """q.flow_beta = the seam flow's target betas (strokeapp.seamflow.betas, beta_0 = 1): base = the root cell only (k = 0);
    const = q.flow_k cells, beta_1..k = q.flow_bv; geom = beta_i = beta_{i-1} * q.flow_r (beta_1 = r). Absent: the defaults"""
    kind = q.get("flow_beta") or ""
    if not kind:
        return {}
    if kind == "base":
        return dict(topk=0)
    k = int(q.get("flow_k") or 0) or None
    if kind == "const":
        return dict(topk=k, beta_kind="const", beta=float(q.get("flow_bv") or 0) or None)
    if kind == "geom":
        r = float(q.get("flow_r") or 0.5)
        return dict(topk=k, beta_kind="geom", beta=r, beta_step=r)
    raise ValueError("flow_beta: base / const / geom")


class App:
    def __init__(self, run="SL_s2", device="cuda", parallel=4):
        self.models, self.sessions = {}, {}
        self.run, self.device = run, device
        self.s = None             # current session
        self.r = None             # last prediction
        self.image_arg = None     # the photo given when the current hair was loaded (meta.json: load_image)
        self.pargs = {}           # its parameters (threshold, wisps, one_region, sel, n_parts, base)
        self.stroke = None
        self.strokes = {}         # yaw -> stroke mask of the last prediction
        self.lock = threading.Lock()
        self.log = []
        # fusion page: two sessions (slots a, b), their last predictions / strokes, the fused hair and its view cache
        self.fs, self.fr, self.fst = {}, {}, {}
        # the results of both pages, one per result tab: {tab id: fused hair + its view cache + what it was made from}
        self.results = dict(fusion=collections.OrderedDict(), drag=collections.OrderedDict())
        self.vlock = threading.Lock()
        # fusions of different result tabs run at the same time (each in its request's thread), at most `parallel` at
        # once, the rest wait in line; one tab runs one fusion at a time. The refine (~8 GB of GPU memory) runs one at a
        # time anyway (fusion._RLOCK), Perm in its own worker processes (perm.WORKERS)
        self.fsem = threading.BoundedSemaphore(max(int(parallel), 1))
        self.runs, self.rlock = {}, threading.Lock()    # (page, tab) -> fusion.Progress of its running / last fusion
        self.active = set()                              # (page, tab) whose fusion runs or waits for a slot
        self.fprog = None         # the last one started (fusion_progress without a tab)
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
            self.image_arg = image                       # the photo given to load (None: crop.json / mono cache)
        h = self.s.hair
        if int(q.get("wisps") or 0):                     # grouped now, so that the first stroke does not wait (~1 s)
            threading.Thread(target=self.s.wisp_ids, args=(int(q["wisps"]),), daemon=True).start()
        if self._sel(q) == "geo":
            threading.Thread(target=self.s.part_ids, args=(self._sel_args(q)["n_parts"],), daemon=True).start()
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

    @staticmethod
    def _sel(q):
        """how strokes select strands: net = the stroke network on the drawn image; geo = drawn on the 3D hair itself,
        direct projection + PCA partition (strokeapp.geosel); q.parts = the number of parts"""
        return "geo" if q.get("sel") == "geo" else "net"

    def _sel_args(self, q):
        return dict(sel=self._sel(q), n_parts=int(q.get("parts") or 512))

    def api_draw_view(self, q):
        """the image to draw on at a yaw (live.Session.draw_view, or geo_view for sel = geo; the first call of a yaw ~1 s)"""
        if self.s is None:
            raise ValueError("load a hair first")
        y, sel = int(q.get("draw_yaw", 0)), self._sel(q)
        v = self.s.stroke_view(y, sel)
        out = dict(img=b64img(v["img"]), src=v["src"], ref=b64img(v["ref"]) if v["ref"] is not None else None)
        if self.r is not None:
            out["labels_view"] = b64img(self.s.labels_view(self.r, y, sel))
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
        if int(q.get("draw_yaw", 0)) or self._sel(q) == "geo":
            out["labels_view"] = b64img(s.labels_view(r, int(q.get("draw_yaw", 0)), self._sel(q)))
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
        args = dict(threshold=float(q.get("threshold", 0.5)), wisps=int(q.get("wisps") or 0),
                    one_region=bool(q.get("one_region")), **self._sel_args(q))
        r = self.s.predict_multi(sts, args["threshold"], args["wisps"], args["one_region"], sel=args["sel"],
                                 n_parts=args["n_parts"])
        self.r, self.strokes = r, sts
        self.pargs = dict(args, base=q.get("base"))   # the parameters of this prediction (saved in meta.json)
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

    # ------------------------------------------------------------------ where a result is saved (all three pages)
    # q.save_dir: the folder (default OUT / OUT/fusion / OUT/drag; relative = to this project folder, ~ = home);
    # q.save_name: the result's own folder in it (default <time>__<hair names>); an existing non-empty one only with q.overwrite
    def _save_default(self, page, q):
        """(default folder, default name) of a page's save"""
        if page == "live":
            if self.s is None or self.r is None:
                raise ValueError("nothing to save")
            hs, sub = [self.s], ""
        else:
            hs, sub = self._need(self._result(page, q))["hairs"], page
        if page == "live":
            name = hs[0].hair.name.replace("/", "__").replace(" ", "_")
        else:
            name = "__".join(x.hair.name.replace("/", "_").replace(" ", "_") for x in hs)[:120]
        return os.path.join(OUT, sub) if sub else OUT, time.strftime("%Y%m%d_%H%M%S") + "__" + name

    def _save_dir(self, page, q):
        d, name = self._save_default(page, q)
        if (q.get("save_dir") or "").strip():
            d = os.path.expanduser(q["save_dir"].strip())
            if not os.path.isabs(d):
                d = os.path.join(os.path.dirname(HERE), d)
        if (q.get("save_name") or "").strip():
            name = q["save_name"].strip()
            if name in (".", "..") or re.search(r"[/\\\x00]", name):
                raise ValueError(f"檔名不可含 / 或 \\：{name}")
        od = os.path.normpath(os.path.join(d, name))
        if os.path.isfile(od):
            raise ValueError(f"已有同名檔案：{od}")
        if os.path.isdir(od) and os.listdir(od) and not q.get("overwrite"):
            raise FileExistsError(f"已存在且不是空資料夾：{od}")
        os.makedirs(od, exist_ok=True)
        return od

    def api_save_info(self, q):
        """the page's default save folder and name (q.page: live / fusion / drag; fusion / drag: q.tab)"""
        d, name = self._save_default(q.get("page", "live"), q)
        return dict(dir=d, name=name, root=os.path.dirname(HERE))

    def api_save(self, q):
        od = self._save_dir("live", q)
        q = dict(q, win=None)                       # saved previews: never zoomed
        s, r = self.s, self.r
        col = hex_rgb(q.get("color", "#ff3399"))
        Image.fromarray(self.stroke.astype(np.uint8) * 255).save(os.path.join(od, "stroke.png"))
        sel = r.get("sel", "net")
        for y, st in self.strokes.items():          # strokes drawn on other views (geo: every view) + the image drawn on
            if (y or sel == "geo") and st.any():
                Image.fromarray(st.astype(np.uint8) * 255).save(os.path.join(od, f"stroke_yaw{y:+d}.png"))
                Image.fromarray(s.stroke_view(y, sel)["img"]).save(os.path.join(od, f"input_yaw{y:+d}.png"))
                Image.fromarray(s.labels_view(r, y, sel)).save(os.path.join(od, f"labels_yaw{y:+d}.png"))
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
                       load_image=self.image_arg,
                       mode=q.get("mode"), base=q.get("base", self.pargs.get("base")), predict=self.pargs,
                       stats=r["stats"], info=s.hair.info,
                       sel=sel, stroke_views={str(y): s.stroke_view(y, sel)["src"] for y, st in self.strokes.items() if st.any()}), open(os.path.join(od, "meta.json"), "w"),
                  indent=1)
        self.say(f"saved {od}")
        return dict(dir=od)

    # ------------------------------------------------------------------ reopen a saved main-page result (input side)
    def _saved_root(self, q):
        d = os.path.expanduser((q.get("dir") or "").strip()) or OUT
        return d if os.path.isabs(d) else os.path.join(os.path.dirname(HERE), d)

    @staticmethod
    def _saved_meta(od):
        """meta.json of a main-page save (None: not one; fusion / drag saves have a / regions instead of spec)"""
        try:
            m = json.load(open(os.path.join(od, "meta.json")))
        except (OSError, ValueError):
            return None
        return m if isinstance(m, dict) and m.get("spec") and "regions" not in m and "a" not in m else None

    def api_saved_list(self, q):
        """main-page saves in q.dir (default data/app), newest first: their folders and what they were made from"""
        d = self._saved_root(q)
        if not os.path.isdir(d):
            raise FileNotFoundError(f"沒有這個資料夾：{d}")
        out = []
        for n in os.listdir(d):
            od = os.path.join(d, n)
            m = self._saved_meta(od) if os.path.isdir(od) else None
            if m is None:
                continue
            ys = sorted(int(k) for k in (m.get("stroke_views") or {"0": 0}))
            out.append(dict(name=n, dir=od, mtime=os.path.getmtime(os.path.join(od, "meta.json")), spec=m["spec"],
                            hair=(m.get("info") or {}).get("name") or m["spec"], image=m.get("image"), run=m.get("run"),
                            views=ys, has_params=bool(m.get("predict"))))
        out.sort(key=lambda x: -x["mtime"])
        return dict(dir=d, items=out[:500])

    def api_load_saved(self, q):
        """load the hair (+ photo, model) of a main-page save and return its strokes (per drawing view) and settings;
        the page then predicts again. Saves made before meta.json had `predict`: the settings found in stats
        (wisps, one region), the threshold is then not known (-> missing)"""
        od = os.path.expanduser(q["dir"].strip())
        m = self._saved_meta(od)
        if m is None:
            raise ValueError(f"不是主頁的存檔（找不到 meta.json 或不是單一髮型的結果）：{od}")
        p = dict(m.get("predict") or {})
        missing = []
        if not p:
            st = m.get("stats") or {}
            p = dict(sel=m.get("sel", "net"), wisps=int((st.get("wisps") or {}).get("n") or 0),
                     one_region=st.get("region") is not None, base=m.get("base"))
            missing = ["threshold"] + (["n_parts"] if p["sel"] == "geo" else [])
        if "load_image" in m:
            image = m["load_image"]
        else:                                  # older saves: `image` is info["image"], the photo only if one was given
            image = m.get("image")
            if m["spec"].startswith("sample:") or (image or "").startswith("mono cache "):
                image = None
            else:
                sp = os.path.abspath(os.path.expanduser(m["spec"]))
                cj = os.path.join(sp if os.path.isdir(sp) else os.path.dirname(sp), "crop.json")
                try:
                    if json.load(open(cj)).get("source") == image:
                        image = None
                except (OSError, ValueError):
                    pass
        run, note = m.get("run"), None
        if run not in runs():
            note, run = f"存檔的模型 {run} 已不存在，改用 {self.run}", None
        strokes = {}
        for f in sorted(os.listdir(od)):
            mt = re.fullmatch(r"stroke(?:_yaw([+-]\d+))?\.png", f)
            if mt is None:
                continue
            y = int(mt.group(1) or 0)
            a = np.asarray(Image.open(os.path.join(od, f)).convert("L")) > 127
            strokes[y] = a if y not in strokes else strokes[y] | a
        if not any(a.any() for a in strokes.values()):
            raise ValueError(f"存檔裡沒有筆畫：{od}")
        r = self.api_load(dict(spec=m["spec"], image=image, run=run, wisps=p.get("wisps", 0),
                               sel=p.get("sel"), parts=p.get("n_parts")))
        rgba = lambda a: np.dstack([np.full(a.shape + (3,), 255, np.uint8), a.astype(np.uint8) * 255])
        r["saved"] = dict(dir=od, spec=m["spec"], image=image, predict=p, missing=missing, note=note,
                          color=m.get("color"), mode=m.get("mode"),
                          strokes={str(y): b64img_rgba(rgba(a)) for y, a in strokes.items() if a.any()})
        self.say(f"loaded save {od}" + (f" ({note})" if note else ""))
        return r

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
        if q.get("preset") in fusion.BASES:            # the baselines are run without it
            return None
        v = float(q.get("latent") or 0)
        if not 0 <= v <= 60:
            raise ValueError("latent: sigma 0 (off) .. 60 texels")
        # q.flowmix = the seam-smoothed flow's weighting (strokeapp.seamflow.MODES), "" = off; q.flow_band (cells),
        # q.flow_guide (strokeapp.seamflow.GUIDES: poisson / laplace / direction / line), q.flow_gain (the mask's hair's weight factor, 1 = no mask), q.flow_beta / flow_k / flow_bv / flow_r (_flow_betas). On: dict(sigma, flow) (the Gaussian mask's weights multiplied when sigma > 0)
        # q.space / q.detail = where strands are merged (strokeapp.strandspace: difflocks (default) / align_flow / align_mean / rotate / backbone / perm)
        mode = q.get("flowmix") or ""
        from strokeapp import strandspace
        sp = strandspace.opts(q.get("space") or None, q.get("detail") or None)
        if not mode and sp["space"] == "difflocks":
            return v or None
        if not mode and not v:
            return None                                # nothing weights a blend
        from strokeapp import seamflow
        flow = None if not mode else seamflow.opts(dict(mode=mode, band=int(q.get("flow_band") or 0) or None,
                                                        guide=q.get("flow_guide") or None,
                                                        gain=float(q.get("flow_gain") or 0) or None, **_flow_betas(q)))
        return dict(sigma=v or None, flow=flow, **sp)

    @staticmethod
    def _style(q):
        """q.style: none (default) / smooth / a / b = the curl's transition at the seam (strokeapp.curlstyle), q.style_band cells;
        None = off"""
        from strokeapp import curlstyle
        o = curlstyle.opts(dict(mode=q.get("style"), band=q.get("style_band")))
        return None if q.get("preset") in fusion.BASES else o

    @staticmethod
    def _viewkeep(q):
        """q.viewkeep: the marked region keeps its look in the views it was marked in (../view_keep); "" (default) = off;
        "latent" / "latent_only": edited in Perm's strand latent space, the hair beside it turned to meet it or not;
        "side" / "only": the same by bending the 3D strands directly"""
        v = str(q.get("viewkeep") or "")
        if v not in ("", "latent", "latent_only", "side", "only"):
            raise ValueError("viewkeep: '', latent, latent_only, side or only")
        return None if not v or q.get("preset") in fusion.BASES else dict(beside=v in ("latent", "side"), space="perm" if v.startswith("latent") else None)

    @staticmethod
    def _views(s, pred, strokes):
        return s.strokes_in_view(strokes, (pred or {}).get("sel", "net"))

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
        return dict(hairs=[self.fs[k] for k in slots], base=[self.fs[k].base_rgb for k in slots], run=self.run, slots=list(slots),
                    pred=[self.fr.get(k) for k in slots], strokes=[dict(self.fst.get(k, {})) for k in slots])

    def _add_result(self, page, q, z, inputs, **args):
        """keep z as the tab's result, with its inputs (_inputs); its other yaws are rendered in the background (~0.6 s each) until it is replaced or closed"""
        tab, R = str(q.get("tab")), self.results[page]
        z.update(page=page, views={}, jit=raster.strand_jitter(len(z["positions"])),
                 args=dict(args, one_region=any(p["one_region"] for p in inputs["pred"] if p),
                           sel=sorted({p.get("sel", "net") for p in inputs["pred"] if p})), **inputs)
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
        with self.rlock:
            if (q["page"], str(q.get("tab"))) not in self.active:
                self.runs.pop((q["page"], str(q.get("tab"))), None)
        return {}

    @contextlib.contextmanager
    def _fusing(self, page, q, prog):
        """run a fusion for the page's result tab q.tab: refused while that tab's previous one still runs; waits (prog
        queued) while `parallel` other fusions run"""
        key = (page, str(q.get("tab")))
        with self.rlock:
            if key in self.active:
                raise RuntimeError("這個分頁的融合還在進行中（其他分頁可以同時融合）")
            self.active.add(key)
            self.runs[key] = self.fprog = prog
        try:
            if not self.fsem.acquire(blocking=False):
                prog.wait()
                self.say(f"{page} tab {key[1]}: waiting for a fusion slot")
                self.fsem.acquire()
                prog.start()
            try:
                yield
            finally:
                self.fsem.release()
        finally:
            with self.rlock:
                self.active.discard(key)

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
        if slot not in ("a", "b", "db") and not re.fullmatch(r"da\d*", slot):        # the drag page's regions A1, A2, .. / B
            raise ValueError("slot: a / b (fusion page) or da, da2, da3, ... / db (drag page)")
        if slot not in self.fs and slot.startswith("da") and sum(k.startswith("da") for k in self.fs) >= MAX_REGIONS:
            raise ValueError(f"at most {MAX_REGIONS} regions")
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
            if self._sel(q) == "geo":    # the 3D hair to draw on and its PCA parts first
                s.geo_view(0), s.part_ids(self._sel_args(q)["n_parts"])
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
            raise ValueError(f"load hair {self._slot_name(slot)} first")
        return self.fs[slot]

    @staticmethod
    def _slot_name(slot):
        """a -> A, db -> B, da -> A1, da2 -> A2 (the pages' labels)"""
        return f"A{slot[2:] or 1}" if slot.startswith("da") else slot[-1].upper()

    @staticmethod
    def _src_srgb(q, slot):
        """the picked color that marks a slot's hair: q.cols = {slot: hex} (drag page), else q.col_a / col_b"""
        k = "ab"["b" in slot]
        return hex_rgb((q.get("cols") or {}).get(slot) or q.get("col_" + k) or ("#3a6ee8" if k == "a" else "#f0a020"))

    def _src_rgb(self, q, slot):
        return live.srgb_to_lin(np.float32(self._src_srgb(q, slot)))

    @staticmethod
    def _overlay(s, lab, yaw, sel="net"):
        """strand labels (S,) bool over the slot's drawing view at yaw (0 = the photo; sel = geo: the 3D hair at every yaw)"""
        if int(yaw) == 0 and sel != "geo":
            return s.labels_overlay(dict(Lf=s._labels_front(lab)))
        return s.labels_view(dict(lab=lab), int(yaw), sel)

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
                            bool(q.get("one_region")), **self._sel_args(q))
        self.fr[slot], self.fst[slot] = r, {y: st for y, st in sts.items() if st.any()}
        y, sel = int(q.get("draw_yaw", 0)), r["sel"]
        return dict(slot=slot, labels=b64img(self._overlay(s, r["lab"], 0, sel)), stats=r["stats"], draw_yaw=y,
                    labels_view=b64img(self._overlay(s, r["lab"], y, sel)) if y else None)

    def api_fusion_draw_view(self, q):
        """the image to draw on for a slot at a yaw, with the predicted labels / the strands the fusion used over it"""
        slot = q["slot"]
        s = self._fslot(slot)
        y, sel = int(q.get("draw_yaw", 0)), self._sel(q)
        v = s.stroke_view(y, sel)
        out = dict(slot=slot, draw_yaw=y, img=b64img(v["img"]), src=v["src"], sel=sel)
        if slot in self.fr and self.fr[slot].get("sel", "net") == sel:
            out["labels"] = b64img(self._overlay(s, self.fr[slot]["lab"], y, sel))
        z = self._result("fusion" if slot in ("a", "b") else "drag", q)
        if z is not None and slot in z["slots"]:
            i = z["slots"].index(slot)
            if z["hairs"][i] is s:                           # (the tab may be of an earlier hair)
                out["used"] = b64img(self._overlay(s, z["used"][i], y, sel))
        return out

    def _colors(self, q, z):
        """per-strand albedo (linear) of a fused hair, q.colors = photo: each source's photo hair color; uniform: the
        photo hair color of one of them (q.uni = its slot) for the whole hair; source: the picked colors (_src_rgb)"""
        if q.get("colors") == "source":
            cols = [self._src_rgb(q, k) for k in z["slots"]]
        else:
            cols = z["base"]
            if q.get("colors") == "uniform":
                cols = [cols[z["slots"].index(q["uni"]) if q.get("uni") in z["slots"] else 0]] * len(cols)
        if z.get("mix") is not None and q.get("colors") != "source":      # base(kung): its color map = both colors blended
            w = z["mix"]                                                   # (sRGB) by the same blurred mask
            w = np.stack([1 - w, w], 1) if w.ndim == 1 else w
            alb = ((w @ np.stack(cols).astype(np.float32) ** (1 / 2.2)) ** 2.2).astype(np.float32)
        else:
            alb = np.stack(cols).astype(np.float32)[z["source"]]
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
        """close-ups of the junctions of the sources (raster.seam_views): each in the preview's colors and with the
        sources marked (_src_rgb)"""
        self._need(z)
        if "seam" not in z:
            k = ~z["rescued"] if z.get("rescued") is not None else slice(None)      # those are rooted among A's, not a junction
            z["seam"] = raster.seam_views(z["positions"][k], z["source"][k])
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
        -> (arrow image, |div| image, stats, flow.compute's result, the other maps: flow.scalar_maps)"""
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
            names = [slots[i]]
        else:
            self._need(z)
            pre = q.get("show") == "pre" and z.get("positions_pre") is not None
            k = "flow_pre" if pre else "flow"
            if k not in z:
                z[k] = run(z["positions_pre" if pre else "positions"], z["source"])
            r, src, ms = z[k]
            names = z["slots"]
        cols = [tuple(int(255 * v) for v in self._src_srgb(q, k)) for k in names]
        return (*flow.images(r, src, cols), dict(flow.stats(r, src), ms=ms), r, flow.scalar_maps(r, src))

    def _flow_out(self, q, z, slots):
        arr, div, st, _, den = self._flow(q, z, slots)
        if q.get("stats_only"):                    # (the panel's comparison table: the other hair's numbers)
            return dict(stats=st)
        return dict(flow=b64img(arr), div=b64img(div), stats=st, **{k: dict(v, img=b64img(v["img"])) for k, v in den.items()})

    def _save_flow(self, q, z, od):
        arr, div, st, r, den = self._flow(dict(q, show="hair", flow=None), z, None)
        Image.fromarray(arr).save(os.path.join(od, "flow.png"))
        Image.fromarray(div).save(os.path.join(od, "div.png"))
        for k, v in den.items():
            Image.fromarray(v["img"]).save(os.path.join(od, f"{'density_' if k in ('roots', 'above') else 'shape_'}{k}.png"))
        np.savez_compressed(os.path.join(od, "flow.npz"), **{k: r[k] for k in ("vec", "flux", "ok", "valid", *flow.SCALAR)})
        return st

    def api_fusion_flow(self, q):
        return self._flow_out(q, self._result("fusion", q), ("a", "b"))

    def api_drag_flow(self, q):
        return self._flow_out(q, self._result("drag", q), self._dpair(q))

    def _seamfield_out(self, q, z):
        """the seam-smoothed flow field of the result's latent blend (strokeapp.seamflow), before any strand is decoded:
        the composed field F0 and the smoothed F -> dict(before, after, info) images, or dict(none=reason)"""
        self._need(z)
        fm = z.get("seamfield")
        if fm is None:
            return dict(none="這個結果沒有使用「髮流平滑」：在後處理選一種權重後重新融合")
        from strokeapp import seamflow
        names = z["slots"][-2:]                       # A (several drag regions: the last one, its field is kept), B
        cols = [tuple(int(255 * v) for v in self._src_srgb(q, k)) for k in names]
        before, after = seamflow.field_images(fm, cols)
        F, side, band = fm["F"], fm["side"], fm["band"]
        sa = [seamflow.seam_angle(fm["F0"], side), seamflow.seam_angle(F, side)]
        return dict(before=b64img(before), after=b64img(after),
                    info=dict(n=int(side.shape[0]), band_cells=int(band.sum()), seam_cells=int(seamflow.seam_cells(side).sum()),
                              seam_angle=sa))

    def api_fusion_seamfield(self, q):
        return self._seamfield_out(q, self._result("fusion", q))

    def api_drag_seamfield(self, q):
        return self._seamfield_out(q, self._result("drag", q))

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

    def _cut(self, q, slots):
        """q.show = a / b with q.cut: (S,) bool, the strands of that hair to leave out: those selected on it; the drag page's
        B (nothing is selected there): those the tab's fusion removed. None = not known (no strokes / no fusion yet)"""
        if not q.get("cut") or q.get("show") not in ("a", "b"):
            return None
        slot = slots["ab".index(q["show"])]
        if slot != "db":
            r = self.fr.get(slot)
            return r["lab"] if r is not None and r["lab"].any() else None
        z = self._result("drag", q)
        return z["used"][-1] if z is not None and z["hairs"][-1] is self.fs.get(slot) else None

    def _cut_n(self, q, slots):
        lab = self._cut(q, slots)
        return None if lab is None else int(lab.sum())

    def _solo(self, q, slots):
        """q.show = a / b: that hairstyle alone as it was loaded (before any fusion), from the same camera as the fused
        hair; q.colors as in _colors; q.cut: without the selected strands (_cut)"""
        i = "ab".index(q["show"])
        s = self._fslot(slots[i])
        if q.get("colors") == "source":
            rgb = self._src_rgb(q, slots[i])
        else:
            c = self.fs.get(q.get("uni")) if q.get("colors") == "uniform" else s
            rgb = (c or s).base_rgb                 # uniform, but that hair is not loaded yet: its own color
        lab = self._cut(q, slots)
        P, jit = (s.hair.positions, s.jit) if lab is None else (s.hair.positions[~lab], s.jit[~lab])
        v = raster.zoom_view(s.pviews, P, float(q.get("yaw", 0)), float(q.get("pitch", 0)),
                             self._win(q) or (0.5, 0.5, 1.0), raster.head_center(), None if lab is None else hash(lab.tobytes()), keep=48,
                             head="perm" if q.get("head") == "perm" else None)
        return raster.shade(v, (rgb[None] * jit[:, None]).astype(np.float32))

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
        post = z["stats"].get("latent") or z["stats"].get("style") or (z["stats"].get("holefill") or {}).get("n")
        return "pre_post" if post else "pre_perm"

    def _holefill(self, q, z, ref):
        """q.holefill (default on, "" / "0" = off): bare scalp the fusion left where the hair should be (ref) gets new
        strands interpolated from the nearest ones (strokeapp.holefill), after every other step; not for the baselines"""
        mode = str(q.get("holefill", "latent"))
        if mode in ("", "0", "False", "false", "None") or q.get("preset") in fusion.BASES:
            return
        kw = HOLEFILL_MODES.get(mode, HOLEFILL_MODES["latent"])           # ("1": the old on = the default)
        if not len(z["positions"]):
            return
        o = holefill.fill(z["positions"], z["source"], z["root_uv"], ref, pre=z.get("positions_pre"), mix=z.get("mix"),
                          rescued=z.get("rescued"), log=self.say, **kw)
        z["stats"]["holefill"] = o["info"]
        if o["info"]["n"]:
            for k in ("positions", "positions_pre", "source", "root_uv", "mix", "rescued"):
                if k in z or o[k] is not None:
                    z[k] = o[k]
            z["stats"]["n"] = int(len(z["positions"]))

    def _save_perm_head(self, q, z, slots, od):
        if z["stats"].get("perm"):
            for y in (0, 45, -45, 180):
                Image.fromarray(self._on_perm_head(dict(q, show="hair", yaw=y, pitch=0), z, slots)).save(
                    os.path.join(od, f"preview_perm_head_yaw{y}.png"))

    def _flow_head(self, q, z):
        """q.show = flow: the flow on the bald head (strokeapp.scalpflow), the scalp in the sources' colors. q.flowsrc: result
        (default) / pre (before the post-steps) = root directions measured on that hair; target = the field the seam flow
        aimed at (only with it; several regions: the last one's), before any strand is decoded"""
        if z["root_uv"] is None:
            raise ValueError("這個髮型沒有 root_uv：無法畫頭皮髮流")
        src = q.get("flowsrc") or "result"
        if src == "target":
            fm = z.get("seamfield")
            if fm is None:
                raise ValueError("這個結果沒有使用「髮流平滑」，沒有平滑目標場")
            F, n = fm["F"], (np.asarray(fm["side"]) >= 0).astype(np.int64)
        else:
            pre = src == "pre" and z.get("positions_pre") is not None
            k = "sflow_pre" if pre else "sflow"
            if k not in z:
                z[k] = scalpflow.measured(z["positions_pre" if pre else "positions"], z["root_uv"])
            F, n = z[k]
        tex = scalpflow.source_texture(z["source"], z["root_uv"], [self._src_rgb(q, k) for k in z["slots"]])
        return scalpflow.render(float(q.get("yaw", 0)), float(q.get("pitch", 0)), self._win(q), F, n, tex)

    def _save_flow_head(self, q, z, od):
        if z["root_uv"] is not None:
            for y in (0, 90, 180, -90):
                Image.fromarray(self._flow_head(dict(q, flowsrc="result", yaw=y, pitch=30), z)).save(
                    os.path.join(od, f"scalp_flow_yaw{y}.png"))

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
        if q.get("show") == "flow":
            return self._flow_head(q, z)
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
        preset = q.get("preset", "none")
        inputs = self._inputs(("a", "b"))          # taken now: the page may change strokes while this one waits / runs
        prog = fusion.Progress("none" if combine == "strands" else preset, perm=self._perm_opts(q), latent=self._latent_sigma(q), style=self._style(q))
        with self._fusing("fusion", q, prog):
            try:
                z = self._fusion_run(q, combine, prog, inputs)
            except Exception as e:
                prog.finish(error=f"{type(e).__name__}: {e}")
                raise
        try:
            return self._fusion_out(q, z, prog, inputs)
        except Exception as e:
            prog.finish(error=f"{type(e).__name__}: {e}")
            raise

    def _fusion_run(self, q, combine, prog, inputs):
        sa, sb = inputs["hairs"]
        pa, pb = inputs["pred"]
        thr = float(q.get("threshold", 0.5))
        # merged masks: the one region is taken of the merged mask, not per hair (two single regions may hardly overlap)
        pk = "prob_all" if combine in ("weighted", "mean") else "prob"
        pb = pb[pk] if pb is not None else np.zeros(len(sb.hair.positions), np.float32)
        vk = self._viewkeep(q)
        if vk is not None:
            vk.update({f"views_{k}": self._views(s, p, st) for k, s, p, st in zip("ab", (sa, sb), inputs["pred"], inputs["strokes"])})
        z = fusion.run(sa.hair, pa[pk], sb.hair, pb, combine, q.get("preset", "none"), thr,
                       int(q.get("max_strands") or 0) or None, log=self.say, prog=prog, perm=self._perm_opts(q), latent=self._latent_sigma(q), style=self._style(q),
                       one_region=pa["one_region"], viewkeep=vk)
        if z.get("mask") is not None:                   # the fused hair has A's hair in the mask, B's outside
            ref = (holefill.ref_of(sa.hair.root_uv) & z["mask"]) | (holefill.ref_of(sb.hair.root_uv) & ~z["mask"])
        else:
            ref = holefill.ref_of(sa.hair.root_uv, sb.hair.root_uv)
        self._holefill(q, z, ref)
        self._add_result("fusion", q, z, inputs, combine=combine, preset=q.get("preset", "none"), threshold=thr,
                         max_strands=q.get("max_strands"), perm=self._perm_opts(q), latent=self._latent_sigma(q), style=self._style(q), viewkeep=q.get("viewkeep") or None)
        return z

    def _fusion_out(self, q, z, prog, inputs):
        sa, sb = inputs["hairs"]
        # on each slot's drawing view: A's strands that are replaced / B's strands that are taken
        dy = q.get("draw_yaws") or {}
        used_a = self._overlay(sa, z["used"][0], dy.get("a", 0), self._sel(q))
        used_b = self._overlay(sb, z["used"][1], dy.get("b", 0), self._sel(q))
        out = dict(masks=b64img(fusion.mask_sheet(z), ".png"), used_a=b64img(used_a), used_b=b64img(used_b),
                   preview=b64img(self._fpreview(q, z)), stats=z["stats"])
        prog.finish()
        return out

    def api_fusion_progress(self, q):
        """q.page / q.tab: that result tab's fusion (both pages poll here); no tab: the last one started"""
        if q and q.get("tab") is not None:
            with self.rlock:
                p = self.runs.get((q.get("page", "fusion"), str(q["tab"])))
        else:
            p = self.fprog
        return dict(running=False) if p is None else p.snapshot()

    def api_fusion_view(self, q):
        return dict(preview=b64img(self._fpreview(q)), cut=self._cut_n(q, ("a", "b")))

    def api_fusion_save(self, q):
        z = self._need(self._result("fusion", q))
        od = self._save_dir("fusion", q)
        q = dict(q, win=None)                       # saved previews: never zoomed
        sa, sb = z["hairs"]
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
                    if y or pred.get("sel") == "geo":
                        Image.fromarray(s.stroke_view(y, pred.get("sel", "net"))["img"]).save(
                            os.path.join(od, f"input_{k}{sfx or '_3d'}.png"))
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
        self._save_flow_head(q, z, od)
        json.dump(dict(a=dict(spec=sa.hair.spec, image=sa.hair.info.get("image"), stroke_yaws=sorted(z["strokes"][0])),
                       b=dict(spec=sb.hair.spec, image=sb.hair.info.get("image"), stroke_yaws=sorted(z["strokes"][1])),
                       run=z["run"], **z["args"],
                       stats=z["stats"]), open(os.path.join(od, "meta.json"), "w"), indent=1, default=str)
        self.say(f"saved {od}")
        return dict(dir=od)

    # ------------------------------------------------------------------ drag fusion page (/drag)
    # A1, A2, ..: circle a region on each (slots da, da2, ..; as on /fusion); B (slot db): no strokes. Each region on the
    # scalp texture is dragged over B's scalp; the strands rooted in it move along, B keeps its strands outside the placed
    # region. The regions are fused one after the other in the order the page gives (strokeapp.chain).
    @staticmethod
    def _dpair(q):
        """the slots of "only A" / "only B": A = the region that is selected on the page (q.slot)"""
        return q.get("slot") or "da", "db"

    def api_drag_drop(self, q):
        """a region was removed from the page: forget its hair and strokes (finished results keep theirs)"""
        if not re.fullmatch(r"da\d*", q["slot"]):
            raise ValueError("slot: da, da2, ...")
        with self.lock:
            for d in (self.fs, self.fr, self.fst):
                d.pop(q["slot"], None)
        return {}

    @staticmethod
    def _png(a):
        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(a)).save(buf, "PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    def api_drag_source(self, q):
        """scalp texture layers for the page as one 256 RGBA PNG: R = the region of q.slot (the part that is dragged), G = B's
        root region, B = scalp covered by the mesh; + the region's centroid (row, col)"""
        slot = q.get("slot") or "da"
        sa, sb = self.fs.get(slot), self.fs.get("db")
        S = fusion.scalp_maps()
        src, cen = np.zeros((256, 256), bool), [127.5, 127.5]
        if sa is not None and slot in self.fr:
            if sa.hair.root_uv is None:
                raise ValueError(f"hair {self._slot_name(slot)} has no root_uv: drag fusion needs scalp coordinates")
            src, cen = fusion.drag_source(sa.hair, self.fr[slot]["prob"])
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
        """the fused hair, or (show = scalp) B's bald head: each placed region in its color, the rest of B's roots in B's;
        no fusion yet (or the page has none: q.fused = false): B's bald head, its roots in B's color"""
        if q.get("head") == "perm":
            return self._on_perm_head(q, z or self._result("drag", q), self._dpair(q))
        if q.get("show") in ("a", "b"):
            return self._solo(q, self._dpair(q))
        if q.get("fused") is False:
            return self._root_head(q, "db", self._src_rgb(q, "db"))
        z = self._need(z or self._result("drag", q))
        if q.get("show") == "flow":
            return self._flow_head(q, z)
        yaw, pitch = float(q.get("yaw", 0)), float(q.get("pitch", 0))
        if q.get("show") == "scalp":
            tex = np.full((256, 256, 3), np.nan)
            o = z["owner0"] if q.get("scalp") == "mask0" else z["owner"]
            tex[z["regions"][-1]] = self._src_rgb(q, "db")
            for k, slot in enumerate(z["slots"][:-1]):
                tex[o == k] = self._src_rgb(q, slot)
            return raster.shade_head(self._hview(yaw, pitch, self._win(q)), tex)
        win, pre = self._win(q), q.get("show") == "pre"
        v = self._zview(z, yaw, pitch, pre) if win is None else self._zoomed(z, yaw, pitch, win, pre)
        return raster.shade(v, self._colors(q, z))

    def api_drag_run(self, q):
        """q.regions = [{slot, d, deg, orient}, ...] in fusion order (the later one covers the earlier ones)"""
        regs = [dict(slot=x["slot"], d=[float(v) for v in x.get("d") or (0, 0)], deg=float(x.get("deg") or 0),
                     orient=x.get("orient", "keep")) for x in q.get("regions") or []]
        slots = [x["slot"] for x in regs]
        if not regs or len(set(slots)) != len(slots):
            raise ValueError("regions: at least one, each slot once")
        for k in [*slots, "db"]:
            self._fslot(k)
        for k in slots:
            if k not in self.fr:
                raise ValueError(f"circle a region on hair {self._slot_name(k)} first")
        preset = q.get("preset", "none")
        max_strands = int(q.get("max_strands") or 0) or None
        rescue = None if preset in fusion.BASES else q.get("rescue") or None          # strokeapp.rescue.MODES
        # one fusion per result tab at a time; other tabs (also /fusion's) run alongside (self._fusing; each has its
        # own Progress, polled at fusion_progress with page / tab)
        inputs = self._inputs([*slots, "db"])
        prog = fusion.Progress(preset, perm=self._perm_opts(q), latent=self._latent_sigma(q), style=self._style(q), repeat=len(regs))
        prog.names.update(memb_a="B 髮絲→格點", memb_b="A（移過來）髮絲→格點")
        with self._fusing("drag", q, prog):
            try:
                *sas, sb = inputs["hairs"]
                vk = self._viewkeep(q)
                z = chain.run([dict(x, hair=s.hair, prob=p["prob"], views=None if vk is None else self._views(s, p, st))
                               for x, s, p, st in zip(regs, sas, inputs["pred"], inputs["strokes"])], sb.hair, preset,
                              max_strands, log=self.say, prog=prog, perm=self._perm_opts(q), latent=self._latent_sigma(q), style=self._style(q), rescue=rescue,
                              viewkeep=vk)
                self._holefill(q, z, holefill.ref_drag(sb.hair.root_uv, z["mask0"]))
            except Exception as e:
                prog.finish(error=f"{type(e).__name__}: {e}")
                raise
        self._add_result("drag", q, z, inputs, regions=regs, preset=preset,
                         max_strands=max_strands, perm=self._perm_opts(q), latent=self._latent_sigma(q), style=self._style(q), rescue=rescue,
                         viewkeep=q.get("viewkeep") or None)
        dy = q.get("draw_yaws") or {}
        out = dict(preview=b64img(self._dpreview(q, z)), stats=z["stats"],           # used: on each slot's drawing view
                   used={k: b64img(self._overlay(s, u, dy.get(k, 0), "net" if k == "db" else self._sel(q)))      # B: its photo
                         for k, s, u in zip(z["slots"], z["hairs"], z["used"])})
        prog.finish()
        return out

    def api_drag_view(self, q):
        return dict(preview=b64img(self._dpreview(q)), cut=self._cut_n(q, self._dpair(q)))

    def api_drag_save(self, q):
        z = self._need(self._result("drag", q))
        od = self._save_dir("drag", q)
        q = dict(q, win=None)                       # saved previews: never zoomed
        *sas, sb = z["hairs"]
        keys = ["a"] + [f"a{k}" for k in range(2, len(sas) + 1)]           # files of the regions, in fusion order: a, a2, ..
        extra = {} if z.get("rescued") is None else dict(rescued=z["rescued"])          # B's cut strands that were kept
        np.savez(os.path.join(od, "fused_strands.npz"), positions=z["positions"], source=z["source"], root_uv=z["root_uv"], **extra)
        if z.get("positions_pre") is not None:
            np.savez(os.path.join(od, f"fused_strands_{self._pre(z)}.npz"), positions=z["positions_pre"], source=z["source"],
                     root_uv=z["root_uv"], **extra)
        Image.fromarray(sb.hair.img).save(os.path.join(od, "input_b.png"))
        for key, sa, pred, strokes, st in zip(keys, sas, z["pred"], z["strokes"], z["steps"]):
            Image.fromarray(sa.hair.img).save(os.path.join(od, f"input_{key}.png"))
            for y, m in strokes.items():
                sfx = f"_yaw{y:+d}" if y else ""
                Image.fromarray(m.astype(np.uint8) * 255).save(os.path.join(od, f"stroke_{key}{sfx}.png"))
                if y or pred.get("sel") == "geo":
                    Image.fromarray(sa.stroke_view(y, pred.get("sel", "net"))["img"]).save(
                        os.path.join(od, f"input_{key}{sfx or '_3d'}.png"))
            np.save(os.path.join(od, f"prob_{key}.npy"), pred["prob_raw"].astype(np.float16))
            np.save(os.path.join(od, f"selected_{key}.npy"), pred["lab"])
            Image.fromarray(st["src"].astype(np.uint8) * 255).save(os.path.join(od, f"mask_{key}_source.png"))
            Image.fromarray(st["mask0"].astype(np.uint8) * 255).save(os.path.join(od, f"mask_{key}_placed.png"))
            if st["mask_soft"] is not None:
                Image.fromarray((st["mask_soft"] * 255).round().astype(np.uint8)).save(
                    os.path.join(od, f"mask_kung_blurred{key[1:]}.png"))
        Image.fromarray(z["mask"].astype(np.uint8) * 255).save(os.path.join(od, "mask_final.png"))   # after refine
        Image.fromarray((z["regions"][-1] & ~z["mask"]).astype(np.uint8) * 255).save(os.path.join(od, "mask_b.png"))
        for y in (0, 45, -45, 180):
            Image.fromarray(raster.shade(self._zview(z, y, 0), self._colors(q, z))).save(
                os.path.join(od, f"preview_yaw{y}.png"))
            if z.get("positions_pre") is not None:
                Image.fromarray(raster.shade(self._zview(z, y, 0, pre=True), self._colors(q, z))).save(
                    os.path.join(od, f"preview_{self._pre(z)}_yaw{y}.png"))
            Image.fromarray(self._dpreview(dict(q, show="scalp", yaw=y, pitch=15), z)).save(
                os.path.join(od, f"scalp_yaw{y}.png"))
        self._save_seam(q, z, od)
        self._save_perm_head(q, z, self._dpair(q), od)
        self._save_flow(q, z, od)
        self._save_flow_head(q, z, od)
        regions = [dict(x, file=key, label=self._slot_name(x["slot"]), spec=sa.hair.spec, image=sa.hair.info.get("image"),
                        stroke_yaws=sorted(strokes), cen=[float(c) for c in st["cen"]])
                   for x, key, sa, strokes, st in zip(z["args"]["regions"], keys, sas, z["strokes"], z["steps"])]
        json.dump(dict(z["args"], regions=regions, b=dict(spec=sb.hair.spec, image=sb.hair.info.get("image")), run=z["run"],
                       stats=z["stats"]),
                  open(os.path.join(od, "meta.json"), "w"), indent=1, default=str)
        self.say(f"saved {od}")
        return dict(dir=od)

    def api_gpt_export(self, q):
        """the page's current inputs (q.page: fusion / drag, q.regions as in api_drag_run) as files + a prompt for another agent
        to do the fusion itself (strokeapp.gptexport); needs no fusion result"""
        page, regs = q["page"], q.get("regions") or []
        slots = ["a", "b"] if page == "fusion" else [x["slot"] for x in regs] + ["db"]
        if page == "drag" and not regs:
            raise ValueError("先在至少一個（勾選的）提供區域上圈選")
        for k in slots:
            self._fslot(k)
        inp, hairs, names = self._inputs(slots), [], [self._slot_name(k) for k in slots]
        if page == "drag" and len(regs) == 1:
            names[0] = "A"
        for i, (slot, s, r, sts, rgb) in enumerate(zip(slots, inp["hairs"], inp["pred"], inp["strokes"], inp["base"])):
            S = len(s.hair.positions)
            lab = np.zeros(S, bool) if r is None or slot == "db" else np.asarray(r["lab"], bool)
            if not lab.any() and slot not in ("b", "db"):
                raise ValueError(f"先在髮型 {names[i]} 上圈選")
            h = dict(name=names[i], hair=s.hair, selected=lab, rgb=np.float32(rgb), marked=[])
            if lab.any():
                sel = r.get("sel", "net")
                h["marked"] = [("front" if y == 0 else f"yaw {y}", self._overlay(s, lab, y, sel)) for y in sorted({0, *sts}, key=abs)]
            hairs.append(h)
        if page == "drag":
            base, on = hairs[-1], np.zeros((256, 256), bool)
            for h, r, x in zip(hairs, inp["pred"], regs):
                d, deg = [float(v) for v in x.get("d") or (0, 0)], float(x.get("deg") or 0)
                src, cen = fusion.drag_source(h["hair"], r["prob"])
                on |= fusion.place(src, cen, d, deg) & fusion.scalp_maps()["valid"]
                uv, ok = fusion.moved_uv(h["hair"].root_uv, cen, d, deg)
                rc = np.clip(np.floor(uv * 256).astype(np.int64), 0, 255)
                t = fusion.scalp_maps()["pos"][rc[:, 0], rc[:, 1]].copy()
                if not np.any(d) and not deg:
                    t, ok = h["hair"].positions[:, 0].copy(), np.ones(len(t), bool)
                t[~(ok & h["selected"])] = np.nan
                h.update(target_root=t, orient=x.get("orient", "keep"))
            if base["hair"].root_uv is None:
                raise ValueError("髮型 B 沒有 root_uv：無法決定放置位置")
            rc = np.clip(np.floor(base["hair"].root_uv * 256).astype(np.int64), 0, 255)
            base["selected"] = on[rc[:, 0], rc[:, 1]]
        t = os.path.join(OUT, "gpt", time.strftime("%Y%m%d_%H%M%S"))                    # (short: the prompt repeats it)
        od = next(x for x in (t, *(f"{t}_{k}" for k in range(2, 100))) if not os.path.exists(x))
        md = gptexport.export(od, hairs, page, dict(regions=regs, run=self.run, hairs=[
            dict(name=h["name"], spec=h["hair"].spec, image=h["hair"].info.get("image"), selected=int(h["selected"].sum())) for h in hairs]))
        self.say(f"gpt export {od}")
        return dict(dir=od, prompt=md, result=os.path.join(od, "output", gptexport.OUT_NAME), photo=os.path.join(od, f"photo_{names[0 if page == 'fusion' else -1]}.png"),
                    has_crop=os.path.isfile(os.path.join(od, "output", "crop.json")),
                    mb=round(sum(e.stat().st_size for e in os.scandir(od) if e.is_file()) / 1e6))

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
            if self.path.split("?")[0] in ("/live", "/live.html"):        # single hair (was the start page)
                return self._send(200, open(HTML, "rb").read(), "text/html; charset=utf-8")
            if self.path.split("?")[0] in ("/picker.js", "/slot.js", "/preview.js"):
                return self._send(200, open(os.path.join(HERE, self.path.split("?")[0][1:]), "rb").read(),
                                  "text/javascript; charset=utf-8")
            if self.path.split("?")[0] in ("/", "/index.html", "/drag", "/drag.html"):       # start page = drag fusion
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
    ap.add_argument("--parallel", type=int, default=4, help="fusions (result tabs) run at the same time; more wait in line "
                    "(refines run one at a time regardless). Perm projections: STROKEAPP_PERM_WORKERS processes (default 1)")
    a = ap.parse_args()
    a.run = a.run or next(r for r in DEFAULT_RUNS if os.path.exists(os.path.join(C.RUNS, r, "ckpt.pt")))
    app = App(a.run, parallel=a.parallel)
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
