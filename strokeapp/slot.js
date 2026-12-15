// One hair panel of the fusion pages (served at /slot.js): load a hair, circle a region on it from any view, the
// stroke model marks the strands (POST /api/fusion_predict); in the 3D mode (preview.js selMode() = geo) the hair is drawn
// on its own 3D rasterization at every yaw and the strands are decided by projection + PCA parts (strokeapp/geosel.py). Needs the page's globals $, api, status, fmtYaw, wrapYaw,
// fillSpecList, viewRuns, #run, #thr, #wisps and the panel <template id="tpl"> (fusion.html / drag.html).
class Slot {
  constructor(slot, title, tint, hooks = {}) {
    this.slot = slot; this.tintColor = tint;
    this.hooks = hooks; this.L = hooks.label || slot.toUpperCase();    // hooks: panel (element id), label, changed, loaded(r), predicted, fused()
    const el = this.el = $(hooks.panel || "panel_" + slot);
    el.appendChild($("tpl").content.cloneNode(true));
    const q = s => el.querySelector(s);
    q(".slotname").textContent = title;
    this.draw = q(".draw"); this.dctx = this.draw.getContext("2d");
    this.mask = document.createElement("canvas"); this.mask.width = this.mask.height = 512;
    this.mctx = this.mask.getContext("2d");
    this.tint = document.createElement("canvas"); this.tint.width = this.tint.height = 512;
    this.tctx = this.tint.getContext("2d");
    this.base = q(".base"); this.statsEl = q(".stats"); this.spec = q(".spec"); this.image = q(".image");
    this.tool = "ring"; this.erasing = false; this.undo = []; this.path = null; this.lastPt = null;
    this.ring = document.createElement("canvas"); this.ring.width = this.ring.height = 512;   // current ring stroke
    this.rctx = this.ring.getContext("2d"); this.ringPath = null;
    this.loaded = null; this.imgs = {labels: {}, used: {}}; this.viewMode = "labels";
    this.masks = {0: this.mask}; this.dyaw = 0; this.dviews = {}; this.rot = null;   // one stroke canvas per yaw
    this.inflight = false; this.pending = false; this.hasStroke = false;
    for (const b of q(".tabs").children) b.onclick = () => {
      this.tool = b.dataset.tool; for (const x of q(".tabs").children) x.classList.toggle("on", x === b);
    };
    for (const b of q(".view").children) b.onclick = () => {
      this.viewMode = b.dataset.v; for (const x of q(".view").children) x.classList.toggle("on", x === b); this.show();
    };
    this.size = q(".size");
    q(".eraser").onclick = () => { this.erasing = !this.erasing; q(".eraser").classList.toggle("on", this.erasing); };
    q(".undo").onclick = async () => {
      if (!this.undo.length) return;
      const [y, d] = this.undo.pop();
      if (y !== this.dyaw) await this.setView(y);
      this.mctx.putImageData(d, 0, 0); this.changed();
    };
    this.dyawEl = q(".dyaw"); this.dyawv = q(".dyawv"); this.quick = q(".quick");
    this.dsrc = q(".dsrc"); this.dcount = q(".dcount");
    this.dyawEl.oninput = () => this.dyawv.textContent = fmtYaw(+this.dyawEl.value);
    this.dyawEl.onchange = () => this.setView(+this.dyawEl.value);
    for (const b of this.quick.children) b.onclick = () => this.setView(+b.dataset.y);
    q(".clear").onclick = () => { this.pushUndo(); this.mctx.clearRect(0, 0, 512, 512); this.changed(); };
    q(".load").onclick = () => this.load();
    this.spec.addEventListener("keydown", e => { if (e.key === "Enter") this.load(); });
    q(".pick").onclick = async () => {
      const r = await openPicker({kind: "hair", title: `選擇髮型 ${this.L}`}); if (!r) return;
      this.spec.value = r.spec; this.image.value = r.image || ""; this.load();
    };
    q(".pickimg").onclick = async () => { const r = await openPicker({kind: "image"}); if (r) this.image.value = r.spec; };
    const d = this.draw;
    d.addEventListener("pointerdown", e => {
      if (!this.loaded) return;
      d.setPointerCapture(e.pointerId);
      if (e.shiftKey) { this.rot = [e.clientX, this.dyaw, this.dyaw]; d.style.cursor = "ew-resize"; return; }
      this.pushUndo();
      const p = this.pt(e);
      if (this.tool === "lasso") { this.path = [p]; }
      else if (this.tool === "ring") { this.rctx.clearRect(0, 0, 512, 512); this.ringPath = [p]; this.seg(p, p, this.rctx, true); }
      else { this.lastPt = p; this.seg(p, p); }
      this.redraw();
    });
    d.addEventListener("pointermove", e => {
      if (this.rot) {
        const y = wrapYaw(this.rot[1] + Math.round((e.clientX - this.rot[0]) / 25) * 15);
        if (y !== this.rot[2]) { this.rot[2] = y; this.dyawEl.value = y; this.dyawv.textContent = fmtYaw(y); }
        return;
      }
      const p = this.pt(e);
      if (this.path) { this.path.push(p); this.redraw(); }
      else if (this.ringPath) {
        this.seg(this.ringPath[this.ringPath.length - 1], p, this.rctx, true); this.ringPath.push(p); this.redraw();
      }
      else if (this.lastPt) { this.seg(this.lastPt, p); this.lastPt = p; this.redraw(); }
    });
    const end = () => {
      if (this.rot) { const y = this.rot[2]; this.rot = null; d.style.cursor = ""; if (y !== this.dyaw) this.setView(y); return; }
      if (this.path) {
        if (this.path.length > 2) this.fillPath(this.path);
        this.path = null; this.changed();
      } else if (this.ringPath) {
        this.fillRing(this.ringPath);
        const m = this.mctx;
        m.globalCompositeOperation = this.erasing ? "destination-out" : "source-over";
        m.drawImage(this.ring, 0, 0); m.globalCompositeOperation = "source-over";
        this.ringPath = null; this.rctx.clearRect(0, 0, 512, 512); this.changed();
      } else if (this.lastPt) { this.lastPt = null; this.changed(); }
    };
    d.addEventListener("pointerup", end); d.addEventListener("pointercancel", end);
  }
  pt(e) { const b = this.draw.getBoundingClientRect(); return [(e.clientX - b.left) * 512 / b.width, (e.clientY - b.top) * 512 / b.height]; }
  pushUndo() { this.undo.push([this.dyaw, this.mctx.getImageData(0, 0, 512, 512)]); if (this.undo.length > 40) this.undo.shift(); }
  maskOf(y) {
    if (!this.masks[y]) { const c = document.createElement("canvas"); c.width = c.height = 512; this.masks[y] = c; }
    return this.masks[y];
  }
  drawnViews() {
    const out = [];
    for (const y of Object.keys(this.masks)) {
      const d = this.masks[y].getContext("2d").getImageData(0, 0, 512, 512).data;
      for (let i = 3; i < d.length; i += 64) if (d[i]) { out.push(+y); break; }
    }
    return out.sort((a, b) => Math.abs(a) - Math.abs(b));
  }
  viewInfo() {
    const y = this.dyaw, v = this.dviews[y], L = this.loaded || {};
    const notes = [];
    if (selMode() === "geo") notes.push("3D 模型（直接投影 + PCA 分區，不經模型）");
    else {
      if (y && v) notes.push({blender: "Blender 渲染", raster: "髮絲光柵化影像"}[v.src] || v.src);
      if (y && !viewRuns.includes($("run").value)) notes.push("⚠ 目前模型只學過正面，請換多視角模型（SV_*）");
      else if (Math.abs(y) > (L.train_yaw || 70)) notes.push(`⚠ 訓練視角只到 ±${L.train_yaw || 70}°，此角度結果僅供參考`);
    }
    this.dsrc.textContent = notes.join(" · ");
    this.dsrc.style.color = notes.some(n => n.startsWith("⚠")) ? "#ffb02e" : "";
    const other = this.drawnViews().filter(x => x !== y);
    this.dcount.textContent = other.length ? `  其他視角有筆畫：${other.map(fmtYaw).join(", ")}` : "";
  }
  async setView(y) {
    y = wrapYaw(+y);
    if (!this.loaded) return;
    this.dyaw = y; this.mask = this.maskOf(y); this.mctx = this.mask.getContext("2d");
    this.dyawEl.value = y; this.dyawv.textContent = fmtYaw(y);
    for (const b of this.quick.children) b.classList.toggle("on", +b.dataset.y === y);
    this.redraw(); this.show(); this.viewInfo();
    const geo = selMode() === "geo";
    const have = ((y === 0 && !geo) || this.dviews[y]) && (!this.hasStroke || this.imgs.labels[y]) && (!(this.hooks.fused && this.hooks.fused()) || this.imgs.used[y]);
    if (have) return;
    status(`載入 ${this.L} 視角 ${fmtYaw(y)} ...（每個角度第一次約 1.5 s）`);
    try {
      const tab = this.hooks.tab && this.hooks.tab();          // the result tab whose used strands are shown
      const r = await api("fusion_draw_view", {slot: this.slot, draw_yaw: y, tab, ...selParams()});
      if (r.sel !== selMode()) return;                          // the mode was switched meanwhile
      if (y || geo) this.dviews[y] = {img: r.img, src: r.src};
      if (r.labels) this.imgs.labels[y] = r.labels;
      if (r.used && tab === (this.hooks.tab && this.hooks.tab())) this.imgs.used[y] = r.used;
      if (this.dyaw === y) { this.show(); this.viewInfo(); status(`${this.L} 視角 ${fmtYaw(y)}`); }
    } catch (e) { status(e.message, true); }
  }
  seg(a, b, ctx, plain) {
    const m = ctx || this.mctx;
    m.globalCompositeOperation = (this.erasing && !plain) ? "destination-out" : "source-over";
    m.strokeStyle = "#fff"; m.lineCap = m.lineJoin = "round"; m.lineWidth = +this.size.value;
    m.beginPath(); m.moveTo(a[0], a[1]); m.lineTo(b[0] + 0.01, b[1]); m.stroke();
  }
  fillPath(path) {
    const m = this.mctx;
    m.globalCompositeOperation = this.erasing ? "destination-out" : "source-over";
    m.fillStyle = "#fff"; m.beginPath(); m.moveTo(path[0][0], path[0][1]);
    for (const p of path.slice(1)) m.lineTo(p[0], p[1]);
    m.closePath(); m.fill();
  }
  fillRing(path) {
    // close the ring when its end comes back near its start, then fill every pixel the ring encloses
    // (= not reachable from the image border without crossing the stroke)
    const N = 512, w = +this.size.value, s = path[0], e = path[path.length - 1];
    const xs = path.map(p => p[0]), ys = path.map(p => p[1]);
    const diag = Math.hypot(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys));
    if (path.length > 2 && Math.hypot(e[0] - s[0], e[1] - s[1]) < Math.max(3 * w, 0.35 * diag)) this.seg(e, s, this.rctx, true);
    const im = this.rctx.getImageData(0, 0, N, N), d = im.data;
    const out = new Uint8Array(N * N), st = new Int32Array(N * N); let n = 0;
    const push = i => { if (!out[i] && d[4 * i + 3] < 128) { out[i] = 1; st[n++] = i; } };
    for (let k = 0; k < N; k++) { push(k); push((N - 1) * N + k); push(k * N); push(k * N + N - 1); }
    while (n) {
      const i = st[--n], x = i % N, y = (i / N) | 0;
      if (x > 0) push(i - 1); if (x < N - 1) push(i + 1); if (y > 0) push(i - N); if (y < N - 1) push(i + N);
    }
    for (let i = 0; i < N * N; i++) if (!out[i]) d[4 * i] = d[4 * i + 1] = d[4 * i + 2] = d[4 * i + 3] = 255;
    this.rctx.putImageData(im, 0, 0);
  }
  redraw() {
    const t = this.tctx, c = this.dctx;
    t.clearRect(0, 0, 512, 512); t.globalCompositeOperation = "source-over"; t.drawImage(this.mask, 0, 0);
    if (this.ringPath && !this.erasing) t.drawImage(this.ring, 0, 0);
    t.globalCompositeOperation = "source-in"; t.fillStyle = this.tintColor; t.fillRect(0, 0, 512, 512);
    t.globalCompositeOperation = "source-over";
    c.clearRect(0, 0, 512, 512); c.globalAlpha = 0.45; c.drawImage(this.tint, 0, 0); c.globalAlpha = 1;
    if (this.ringPath && this.erasing) { c.globalAlpha = 0.6; c.drawImage(this.ring, 0, 0); c.globalAlpha = 1; }
    if (this.path) {
      c.strokeStyle = this.erasing ? "#ff5050" : this.tintColor; c.lineWidth = 2; c.setLineDash([6, 4]);
      c.beginPath(); c.moveTo(this.path[0][0], this.path[0][1]);
      for (const p of this.path.slice(1)) c.lineTo(p[0], p[1]);
      c.closePath(); c.stroke(); c.setLineDash([]);
    }
  }
  changed() { if (this.hooks.changed) this.hooks.changed(); this.redraw(); this.viewInfo(); this.predict(); }
  show() {
    const bg = (this.dyaw || selMode() === "geo") ? (this.dviews[this.dyaw] || {}).img : (this.loaded && this.loaded.img);
    const src = this.viewMode === "img" ? null : (this.imgs[this.viewMode] || {})[this.dyaw];
    this.base.src = src || bg || "";
  }
  async load() {
    const spec = this.spec.value.trim(); if (!spec) return;
    status(`loading ${this.L}: ${spec} ...（首次載入約數秒）`);
    try {
      const r = await api("fusion_load", {slot: this.slot, spec, image: this.image.value.trim() || null, run: $("run").value, ...selParams()});
      this.loaded = r; this.imgs = {labels: {}, used: {}}; this.undo = []; this.hasStroke = false;
      this.mask = this.masks[0] = this.masks[0] || this.maskOf(0); this.mctx = this.mask.getContext("2d");
      for (const y of Object.keys(this.masks)) if (+y) delete this.masks[y];
      this.mctx.clearRect(0, 0, 512, 512); this.dviews = {}; this.dyaw = 0;
      this.dyawEl.value = 0; this.dyawv.textContent = fmtYaw(0);
      for (const b of [...this.quick.querySelectorAll(".bl")]) b.remove();
      for (const y of r.blender_yaws || []) {       // the sample's Blender renders (training images) at their own yaws
        const b = document.createElement("button"); b.className = "bl"; b.dataset.y = y; b.textContent = fmtYaw(y) + " Blender";
        b.title = "此樣本的 Blender 單色渲染（訓練用影像）"; b.onclick = () => this.setView(y); this.quick.appendChild(b);
      }
      for (const b of this.quick.children) b.classList.toggle("on", +b.dataset.y === 0);
      this.redraw(); this.show(); this.viewInfo();
      if (selMode() === "geo") this.setView(0);                 // the 3D hair to draw on
      this.el.querySelector(".hairname").textContent = `${r.name} · ${r.n_strands} strands`;
      this.statsEl.textContent = r.root_uv ? "" : "（無 root_uv：只能用「直接」融合）";
      api("fusion_list").then(fillSpecList).catch(() => {});
      if (this.hooks.loaded) this.hooks.loaded(r);
      status(`loaded ${this.L}: ${r.name}`);
    } catch (e) { status(e.message, true); }
  }
  async selChanged() {             // #sel / #parts changed: other images to draw on, the strokes are kept (same cameras)
    this.dviews = {}; this.imgs = {labels: {}, used: {}};
    if (!this.loaded) return;
    this.show(); this.viewInfo();
    await this.setView(this.dyaw);
    if (this.drawnViews().length || this.hasStroke) this.predict();
  }
  async predict() {
    if (!this.loaded) return;
    if (this.inflight) { this.pending = true; return; }
    this.inflight = true; this.pending = false;
    try {
      const strokes = {};
      for (const y of this.drawnViews()) strokes[y] = this.masks[y].toDataURL("image/png");
      if (!Object.keys(strokes).length) strokes[0] = this.masks[0].toDataURL("image/png");
      const r = await api("fusion_predict", {slot: this.slot, strokes, draw_yaw: this.dyaw, threshold: +$("thr").value, wisps: +$("wisps").value, one_region: oneRegion(), ...selParams()});
      this.imgs.labels = {0: r.labels};
      if (r.draw_yaw) this.imgs.labels[r.draw_yaw] = r.labels_view;
      this.imgs.used = {}; this.hasStroke = !r.stats.empty;
      if (this.viewMode === "used") this.viewMode = "labels";
      this.show();
      const vs = r.stats.views || [];
      this.statsEl.textContent = r.stats.empty ? "（無筆畫）" :
        `選到髮絲 ${(100 * r.stats.pred_frac).toFixed(1)} % · ${selText(r.stats)}` + wispText(r.stats.wisps) + regionText(r.stats.region) +
        (vs.length > 1 || (vs.length && vs[0] !== 0) ? ` · 筆畫視角 ${vs.map(fmtYaw).join(", ")}` : "");
      if (this.dyaw !== r.draw_yaw) this.setView(this.dyaw);      // view changed meanwhile: its labels
      status("ok");
    } catch (e) { status(e.message, true); }
    this.inflight = false;
    if (this.pending) this.predict();
    else if (this.hooks.predicted) this.hooks.predicted();
  }
}
