// Shared by the three pages: zooming of the 3D preview (#prev) and the close-ups of the A / B junction.
// Needs from the page: $, api, status. The server renders the zoomed window itself (raster.view win = [x, y, zoom]:
// window center as a fraction of the unzoomed image), so strands get finer, not just bigger.

class PrevZoom {
  // opt.view(): request the preview again; opt.two(): the image shows two heads side by side (each the central half)
  constructor(img, opt) {
    this.img = img; this.stage = img.parentElement; this.view = opt.view; this.two = opt.two || (() => false);
    this.w = [.5, .5, 1]; this.shown = this.w; this.timer = null;
    this.stage.style.overflow = "hidden";
    const t = this.tag = document.createElement("button");
    t.style.cssText = "position:absolute;right:6px;top:6px;padding:2px 7px;font-size:12px;opacity:.85";
    t.title = "滾輪縮放、Shift + 拖曳平移；按這裡或雙擊還原"; t.hidden = true; t.onclick = () => this.reset();
    this.stage.appendChild(t);
    img.addEventListener("wheel", e => this.wheel(e), {passive: false});
    img.addEventListener("dblclick", () => this.reset());
    let pan = null;
    img.addEventListener("pointerdown", e => {
      if (!e.shiftKey || e.button) return;
      pan = [e.clientX, e.clientY, ...this.w]; img.setPointerCapture(e.pointerId);
    });
    img.addEventListener("pointermove", e => {
      if (!pan) return;
      const s = this.stage.clientWidth * pan[4];
      this.set([pan[2] - (e.clientX - pan[0]) / s, pan[3] - (e.clientY - pan[1]) / s, pan[4]]);
    });
    for (const n of ["pointerup", "pointercancel"]) img.addEventListener(n, () => pan = null);
  }
  params() { return this.w[2] > 1 ? {win: this.w} : {}; }
  wheel(e) {
    const [x, y, z] = this.w, z1 = Math.max(1, Math.min(12, z * Math.pow(1.25, e.deltaY < 0 ? 1 : -1)));
    if (z1 === z) return;                       // at the limits: let the page scroll
    e.preventDefault();
    const b = this.stage.getBoundingClientRect();
    let u = (e.clientX - b.left) / b.width; const v = (e.clientY - b.top) / b.height;
    if (this.two()) u = .25 + u % .5;
    const k = 1 / z - 1 / z1;                   // the point under the cursor stays there
    this.set(z1 < 1.01 ? [.5, .5, 1] : [x + (u - .5) * k, y + (v - .5) * k, z1]);
  }
  link(o) { this.peer = o; o.peer = this; }      // two images that always show the same window
  set(w) {
    const z = w[2], h = .5 / z, c = v => Math.max(h, Math.min(1 - h, v));
    this.w = [c(w[0]), c(w[1]), z];
    this.paint();
    if (this.peer) { this.peer.w = this.w; this.peer.paint(); }
    if (!this.timer) this.timer = setTimeout(() => { this.timer = null; this.view(); }, 60);
  }
  reset() { if (this.w[2] > 1) this.set([.5, .5, 1]); }
  paint() {                                     // until the server's image arrives: the shown one, scaled
    const [x0, y0, z0] = this.shown, [x1, y1, z1] = this.w, n = this.stage.clientWidth;
    this.img.style.transform = this.two() || this.shown === this.w ? "" :
      `translate(${(x0 - x1) * z1 * n}px, ${(y0 - y1) * z1 * n}px) scale(${z1 / z0})`;
    this.tag.hidden = z1 === 1; this.tag.textContent = `× ${z1.toFixed(1)} ⟲`;
  }
  show(src, w) {                                // an image rendered with window w (the `win` of its request)
    this.img.onload = () => { this.shown = w || [.5, .5, 1]; if (String(this.shown) === String(this.w)) this.shown = this.w; this.paint(); };
    this.img.src = src;
  }
}

// close-ups of where A's and B's strands meet: the server picks up to 4 places along the junction, each seen head-on
class SeamPanel {
  // opt: name (api), params(), jump({yaw, pitch, win}): show that view in the preview
  constructor(el, opt) {
    this.opt = opt; this.busy = false; this.again = false; this.on = false;
    el.innerHTML = `<h3>接合部特寫<span class="grow"></span><label><input type="checkbox"> 標示來源（A / B 色）</label></h3>
      <div class="seamgrid" style="display:grid;grid-template-columns:1fr 1fr;gap:4px"></div>
      <div class="tools">倍率 <input type="range" min="2" max="10" step="1" value="4" style="width:140px"><span></span></div>
      <div class="hint" style="color:var(--dim);font-size:12px;margin-top:6px">沿 A / B 髮根交界自動挑最多 4 處，從正對頭皮的方向看；髮色同預覽的「顏色」。
        滑鼠停在圖上 = 標示來源，點一下 = 預覽跳到該處。</div><div class="stats"></div>`;
    [this.mark, this.zoom] = el.querySelectorAll("input"); this.grid = el.querySelector(".seamgrid");
    this.zv = el.querySelector(".tools span"); this.stats = el.querySelector(".stats");
    this.stats.textContent = "尚未融合";
    const lab = () => this.zv.textContent = "× " + this.zoom.value;
    lab(); this.zoom.oninput = () => { lab(); this.refresh(); };
    this.mark.onchange = () => { for (const f of this.grid.children) f.paint(false); };
  }
  fused(on = true) {                            // on = false: the shown result tab is empty
    this.on = on; if (on) this.refresh(); else { this.grid.innerHTML = ""; this.stats.textContent = "尚未融合"; }
  }
  async refresh() {
    if (!this.on) return;
    if (this.busy) { this.again = true; return; }
    this.busy = true; this.again = false;
    try {
      const q = this.opt.params(), r = await api(this.opt.name, {...q, seam_zoom: +this.zoom.value});
      if (q.tab !== this.opt.params().tab) throw null;         // another result tab meanwhile
      this.grid.innerHTML = "";
      for (const c of r.views) {
        const i = document.createElement("img");
        i.style.cssText = "width:100%;display:block;cursor:pointer;user-select:none"; i.draggable = false;
        i.title = `yaw ${c.yaw}° · pitch ${c.pitch}°`;
        i.paint = hover => i.src = hover !== this.mark.checked ? c.marked : c.img;
        i.onmouseenter = () => i.paint(true); i.onmouseleave = () => i.paint(false);
        i.onclick = () => this.opt.jump(c);
        i.paint(false); this.grid.appendChild(i);
      }
      this.stats.textContent = r.views.length ? `交界旁髮絲 ${r.n_seam} 根` : "沒有接合部（結果只有一個來源）";
    } catch (e) { if (e) status(e.message, true); }
    this.busy = false;
    if (this.again) this.refresh();
  }
}

// flow field on the scalp and, as tabs of the second image, maps of the cells (strokeapp/flow.py): |div|, densities,
// strand shape. Tabs of the panel = the fused hair (computed after every fusion) / A / B alone. The numbers of all three
// (fused: junction and the rest; A, B: the whole hair) are kept in one table, so they can be compared.
const FLOW_MAPS = {
  div: {name: "|div|", title: "流向不連續的程度", bar: "#000004,#51127c,#b73779,#fc8961,#fcfdbf", line: "藍線",
        text: "越亮 = 流向越不連續（分線、髮旋、接不順的地方）"},
  roots: {name: "髮根密度", unit: "根/cm²", d: 0, title: "每平方公分頭皮的髮根數", text: "每平方公分頭皮有幾根髮根；黑 = 頭皮邊緣、面積太小不計"},
  above: {name: "上方頭髮密度", unit: "根/cm²", d: 0, title: "頭皮上方經過的髮絲數（不論髮根在哪裡）", text: "每格頭皮正上方（沿法向 40 cm 內）經過的髮絲數，包含從別處垂過來的 ÷ 截面積"},
  curv: {name: "捲曲度", unit: "1/cm", d: 3, title: "平均曲率（Perm 的指標：相鄰 3 點外接圓半徑的倒數；每 5 mm 取一點）",
         text: "髮根在這格的髮絲的平均曲率（中位數），越亮越捲；0.5 = 半徑 2 cm 的圈"},
  length: {name: "長度", unit: "cm", d: 1, title: "髮絲長度", text: "髮根在這格的髮絲長度（中位數）"},
  straight: {name: "弦長/弧長", unit: "", d: 2, title: "髮根到髮尾的直線距離 ÷ 髮絲長度：1 = 直，越小越捲或越彎",
             text: "髮根到髮尾的直線距離 ÷ 髮絲長度（中位數）；1 = 直，越暗越捲 / 越彎"},
};
class FlowPanel {
  constructor(el, opt) {                        // opt: name (api), params()
    this.opt = opt; this.busy = false; this.again = false; this.on = false; this.tab = "fused";
    el.style.width = "calc(2 * var(--s) + 48px)";            // two panels wide
    const im = "width:100%;display:block;background:#000;aspect-ratio:1";
    el.innerHTML = `<h3>頭皮向量場 / 指標 <span class="tabs"><button data-f="fused" class="on">融合結果</button><button data-f="a" disabled title="載入時的髮型 A，未融合">A</button><button data-f="b" disabled title="載入時的髮型 B，未融合">B</button><button data-f="seam" title="髮流平滑（後處理）在 latent 混合前算出的方向場本身：A、B 髮根走向依 mask 拼起來的場，與接縫帶內平滑後的場；尚未解碼任何髮絲（strokeapp/seamflow.py，64×64 格）">合併場（未解碼）</button></span><span class="grow"></span><span class="hint" style="font-weight:400;color:var(--dim);font-size:12px">上 = 額頭，下 = 後腦，左 = 照片的右側</span></h3>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px 8px;align-items:end">
        <div class="lhead" style="color:var(--dim)">向量場</div><div class="tabs mtabs" style="white-space:normal">${Object.entries(FLOW_MAPS).map(([k, m]) => `<button data-m="${k}" title="${m.title}">${m.name}</button>`).join("")}</div>
        <div><img style="${im}" alt=""></div><div><img style="${im}" alt=""></div>
        <div class="lcap" style="color:var(--dim);font-size:12px;align-self:start"></div>
        <div class="mcap" style="color:var(--dim);font-size:12px;align-self:start"></div>
      </div><table class="ftab"></table><div class="stats"></div>`;
    this.imgs = el.querySelectorAll("img"); this.stats = el.querySelector(".stats"); this.table = el.querySelector(".ftab");
    this.tabs = el.querySelectorAll("[data-f]"); this.mcap = el.querySelector(".mcap"); this.maps = el.querySelectorAll("[data-m]");
    this.lcap = el.querySelector(".lcap"); this.lhead = el.querySelector(".lhead"); this.mtabs = el.querySelector(".mtabs"); this.seam = null;
    this.res = null; this.map = "div";                        // the shown answer of the server: it has all the maps
    this.nums = {};                                           // fused / a / b -> stats, for the table
    for (const b of this.maps) b.onclick = () => { this.map = b.dataset.m; this.paint(); };
    for (const b of this.tabs) b.onclick = () => {
      this.tab = b.dataset.f; for (const x of this.tabs) x.classList.toggle("on", x === b); this.refresh();
    };
    this.paint();
  }
  fused(on = true) { this.on = on; delete this.nums.fused; this.seam = null; if (this.tab === "fused" || this.tab === "seam") this.refresh(); else { this.paintTable(); this.side(); } }
  loaded(a, b) {                                // which hairs are loaded (called after every load)
    this.tabs[1].disabled = !a; this.tabs[2].disabled = !b; delete this.nums.a; delete this.nums.b;
    if (this.tab !== "fused") this.refresh(); else { this.paintTable(); this.side(); }
  }
  label(f) { return [...this.tabs].find(b => b.dataset.f === f).textContent; }
  paint() {
    const sm = this.tab === "seam";
    this.mtabs.style.visibility = sm ? "hidden" : ""; this.table.style.display = sm ? "none" : "";
    if (sm) { this.paintSeam(); return; }
    this.lhead.textContent = "向量場";
    this.lcap.textContent = "向量場：每格髮絲的平均方向（髮根 → 髮尾），顏色 = 來源（A / B 色），越短 = 方向越不一致或越垂直頭皮；白線 = A / B 交界";
    const k = this.map, m = FLOW_MAPS[k], r = this.res;
    for (const b of this.maps) b.classList.toggle("on", b.dataset.m === k);
    const sc = r && r.r[k], f = v => +v.toPrecision(3);
    const ends = k === "div" ? ["0", "≥ 1"] : sc ? [f(sc.lo) + "", `≥ ${f(sc.hi)} ${m.unit}`] : ["低", "高"];
    this.mcap.innerHTML = `${m.name}：${ends[0]} <span style="display:inline-block;width:90px;height:9px;vertical-align:middle;background:linear-gradient(90deg,${m.bar || "#440154,#3b528b,#21918c,#5ec962,#fde725"})"></span> ${ends[1]}，${m.text}；${m.line || "白線"} = A / B 交界`;
    if (r) { this.imgs[0].src = r.r.flow; this.imgs[1].src = k === "div" ? r.r.div : r.r[k].img; }
    else for (const i of this.imgs) i.removeAttribute("src");
    this.paintTable();
    const s = r && r.r.stats;
    this.stats.textContent = !r ? (this.tab === "fused" ? "尚未融合" : "") : `${s.n} × ${s.n} 格 · 計算 ${s.ms} ms` + (!r.name && !s.seam_cells ? " · 沒有 A / B 交界" : "");
  }
  paintSeam() {                                 // the seam flow's field (strokeapp.seamflow) of the result, before decoding
    const r = this.seam, deg = x => x == null ? "–" : x.toFixed(1) + "°";
    this.lhead.textContent = "合併前（依 mask 拼起來）";
    this.lcap.textContent = "每格（4×4 texel）長在該格的髮絲的髮根走向平均（髮根 → 前 3 cm），顏色 = 取用的髮型（A / B 色）；越短 = 該格髮絲方向越不一致；白線 = mask 的 A / B 交界";
    this.mcap.textContent = "平滑後（尚未解碼髮絲）：灰底 = 接縫帶（這些格的場被重新求解），帶內箭頭白色；帶外與合併前相同。latent 混合的權重就是拿各髮型的走向和這個場比";
    if (r && !r.none) { this.imgs[0].src = r.before; this.imgs[1].src = r.after; }
    else for (const i of this.imgs) i.removeAttribute("src");
    const i = r && r.info;
    this.stats.textContent = !this.on ? "尚未融合" : !r ? "" : r.none ? r.none :
      `${i.n} × ${i.n} 格 · 接縫 ${i.seam_cells} 格、平滑帶 ${i.band_cells} 格 · 跨接縫相鄰格夾角 ${deg(i.seam_angle[0])} → 平滑後 ${deg(i.seam_angle[1])}`;
  }
  paintTable() {
    // rows: the fused hair's junction cells and the rest, A and B whole; columns: |div| = mean and the share of cells
    // > 0.3; the other maps = the mean and the mean difference of 4-neighbor cells (across the junction on its row)
    const k = this.map, m = FLOW_MAPS[k], N = this.nums, rows = [];
    const num = (v, d, u = "") => v == null ? "—" : v.toFixed(d) + (u ? `<small> ${u}</small>` : "");
    const val = (s, seam) => k === "div" ? [num(seam ? s.seam : s.rest, 3), s[seam ? "seam_high" : "rest_high"] == null ? "—" : num(100 * s[seam ? "seam_high" : "rest_high"], 1, "%")]
                                         : [num(s[k][seam ? 0 : 1], m.d, m.unit), num(s.jump[k][seam ? 0 : 1], m.d, m.unit)];
    if (N.fused) {
      if (N.fused.seam_cells) rows.push({f: "fused", name: `融合結果 · 交界格<small>（${N.fused.seam_cells} 格）</small>`, v: val(N.fused, true), seam: true});
      rows.push({f: "fused", name: N.fused.seam_cells ? "融合結果 · 其他格" : "融合結果（整頭）", v: val(N.fused, false)});
    }
    for (const f of ["a", "b"]) if (N[f]) rows.push({f, name: `${this.label(f)} 整頭（未融合）`, v: val(N[f], false)});
    if (!rows.length) { this.table.innerHTML = ""; return; }
    const head = k === "div" ? ["平均 |div|", "|div| &gt; 0.3 的格子"] : [`平均${m.name}`, "相鄰格平均差<small>（交界列 = 跨交界）</small>"];
    // the junction worse than the rest of the same hair: marked (|div| higher; a map: a larger jump across it)
    const worse = (i) => { const s = N.fused; if (!s || !s.seam_cells) return false;
      return k === "div" ? (i ? s.seam_high > s.rest_high : s.seam > s.rest) : i === 1 && s.jump[k][0] > 1.5 * s.jump[k][1]; };
    this.table.innerHTML = `<tr><th></th><th>${head[0]}</th><th>${head[1]}</th></tr>` + rows.map(r =>
      `<tr class="${r.f === this.tab ? "cur" : ""}"><td>${r.name}</td>${r.v.map((v, i) => `<td class="v${r.seam && worse(i) ? " bad" : ""}">${v}</td>`).join("")}</tr>`).join("");
  }
  async side() {                                // the numbers of the tabs not shown, for the table (no images)
    for (const f of ["fused", "a", "b"]) {
      if (f === this.tab || this.nums[f] || (f === "fused" ? !this.on : this.tabs[f === "a" ? 1 : 2].disabled)) continue;
      try {
        const q = this.opt.params(), r = await api(this.opt.name, {...q, flow: f, stats_only: true});
        if (f !== "fused" || q.tab === this.opt.params().tab) { this.nums[f] = r.stats; this.paintTable(); }
      } catch (e) {}
    }
  }
  async refresh() {
    if (this.busy) { this.again = true; return; }
    const tab = this.tab;
    if (tab === "seam") {
      if (!this.on) { this.seam = null; this.paint(); return; }
      this.busy = true; this.again = false;
      try {
        const q = this.opt.params(), r = await api(this.opt.name.replace(/_flow$/, "_seamfield"), q);
        if (this.tab !== "seam" || q.tab !== this.opt.params().tab) throw null;
        this.seam = r; this.paint();
      } catch (e) { if (e) status(e.message, true); }
      this.busy = false;
      if (this.again) this.refresh();
      return;
    }
    if (tab === "fused" && !this.on) {
      this.res = null; this.paint(); this.side(); return;
    }
    this.busy = true; this.again = false;
    try {
      const q = this.opt.params(), r = await api(this.opt.name, {...q, flow: tab});
      if (tab !== this.tab || (tab === "fused" && q.tab !== this.opt.params().tab)) throw null;         // switched meanwhile: the next round shows the new tab
      this.nums[tab] = r.stats;
      this.res = {r, name: tab === "fused" ? "" : this.label(tab)}; this.paint();
    } catch (e) { if (e) status(e.message, true); }
    this.busy = false;
    if (this.again) this.refresh(); else this.side();
  }
}
{
  const st = document.createElement("style"); document.head.appendChild(st);
  st.textContent = `.ftab { width:100%; border-collapse:collapse; margin-top:8px; }
    .ftab th { text-align:right; font-weight:400; color:var(--dim); font-size:12px; padding:2px 8px; border-bottom:1px solid var(--line); }
    .ftab th:first-child, .ftab td:first-child { text-align:left; }
    .ftab td { padding:3px 8px; font-size:13px; border-bottom:1px solid var(--line); }
    .ftab td.v { text-align:right; font:600 20px/1.2 ui-monospace, monospace; color:var(--fg); }
    .ftab td.v small, .ftab td small { font-size:11px; font-weight:400; color:var(--dim); }
    .ftab td.bad { color:#ffb02e; } .ftab tr.cur td:first-child { color:var(--acc); }`;
}

// the result once more on Perm's own head (only for results that went through Perm); follows the preview's angle, zoom,
// colors and tab
class PermHeadPanel {
  constructor(el, opt) {                        // opt: name (api), params(), pz (the preview's PrevZoom), view()
    this.el = el; this.opt = opt; this.busy = false; this.again = false; this.on = false; el.hidden = true;
    el.innerHTML = `<h3><span title="拖曳旋轉、滾輪放大、Shift + 拖曳平移，與融合結果同步">融合結果（Perm 頭型）</span></h3>
      <div class="stage"><img alt="" draggable="false" style="width:100%;height:100%;user-select:none;cursor:grab"></div>
      <div class="hint" style="color:var(--dim);font-size:12px;margin-top:6px">同一頭髮絲，畫在 Perm 自己的頭部模型上（Perm 投影時用的對齊）。
        角度、縮放、顏色、「髮型 / 後處理前 / 只看 A、B」都跟著「融合結果」面板；「頭皮 mask」「頭皮髮流」時仍顯示髮型。</div>`;
    this.img = el.querySelector("img");
    this.pz = new PrevZoom(this.img, {view: opt.view}); opt.pz.link(this.pz);
  }
  fused(perm) { this.on = !!perm; this.el.hidden = !perm; this.refresh(); }
  async refresh() {
    if (!this.on) return;
    if (this.busy) { this.again = true; return; }
    this.busy = true; this.again = false;
    try { const q = this.opt.params(), r = await api(this.opt.name, {...q, head: "perm"}); if (q.tab === this.opt.params().tab) this.pz.show(r.preview, q.win); }
    catch (e) { status(e.message, true); }
    this.busy = false;
    if (this.again) this.refresh();
  }
}

// the baselines of the 精修 menu (fusion.BASES): their own fusion (strokeapp/kung.py, haircs.py), so no strand limit and no extra Gaussian mask
const BASES = ["base(kung)", "base(haircs)", "base(haircs-mask)", "base(haircs-cut)"], isBase = () => BASES.includes($("preset").value);
function syncPreset() { for (const k of ["rescue", "style", "viewkeep", "holefill"]) if ($(k)) $(k).disabled = isBase(); $("latent").disabled = isBase(); if ($("flowmix")) { $("flowmix").disabled = isBase(); syncFlow(); } $("maxs").disabled = isBase() || $("preset").value === "none"; }
function kungText(k) {
  if (!k) return "";
  const t = {diffusion: "DiffLocks 原始貼圖", encoded: "由髮絲編碼"};
  return `\nbase(kung)：全部髮絲重新取樣解碼（上面的 A、B 根數依髮根在不在 mask 內計） · 潛在貼圖：底 = ${t[k.textures[0]]}、提供 = ${t[k.textures[1]]} · 混合帶 ${k.blended} 根 · 模糊後 mask 最大值 ${k.max_weight.toFixed(2)} · ` +
    `穿過頭的髮絲 ${k.through_head} 根（原方法不修正） · ${(k.ms / 1000).toFixed(1)} s`;
}

function haircsText(h, preset) {
  if (!h) return "";
  const y = h.synth;
  return `\n${preset}：` + (h.regions_zh ? `替換語意區 ${h.regions_zh.join("、") || "（無）"}` : `替換區 = ${preset === "base(haircs-mask)" ? "圈選的 mask" : "放置區域"}（不分語意區）`) +
    ` · 導線 底 ${h.guides[0]}（移除 ${h.guides_removed}）、提供 ${h.guides[1]}（匯入 ${h.guides_imported}，方向不合刪除 ${h.guides_rejected}） · ` +
    (y ? `全部髮絲重新合成（wrapper ${(y.ms_wrap / 1000).toFixed(0)} s、合成 ${(y.ms_synth / 1000).toFixed(0)} s，導線平均移動 ${y.guide_moved_mm.toFixed(1)} mm） · ` : `空缺處由鄰近導線補長 ${h.grown} 根 · `) +
    `穿過頭的髮絲 ${h.through_head} 根（原方法不修正） · ${(h.ms / 1000).toFixed(1)} s`;
}

// " · wisp ..." of a prediction's stats (live.Session.predict_multi with wisps), "" without
function wispText(w) {
  return w ? ` · wisp 投票（${w.n} 撮）：${w.selected} 撮選取，補進 ${w.added}、去掉 ${w.removed} 根` : "";
}

// the "one region" button (#one): only one connected area of the scalp stays selected (strokeapp/region.py)
const oneRegion = () => $("one").classList.contains("on");
function bindOneRegion(changed) {
  $("one").onclick = () => {
    $("one").textContent = "單一區域：" + ($("one").classList.toggle("on") ? "開" : "關");
    changed();
  };
}
// selection mode (#sel, #parts): net = the stroke network on the image drawn on; geo = drawn on the 3D hair itself, the strands
// decided by direct projection + PCA partition (strokeapp/geosel.py), no network
const selMode = () => ($("sel") && $("sel").value === "geo") ? "geo" : "net";
const selParams = () => ({sel: selMode(), parts: +(($("parts") || {}).value || 512)});
function bindSel(changed) {
  const sync = () => { $("parts").disabled = selMode() !== "geo"; };
  $("sel").onchange = () => { sync(); changed(); };
  $("parts").onchange = () => { if (selMode() === "geo") changed(); };
  sync();
}
function selText(st) {
  return st && st.sel === "geo" && st.geo ? `3D 投影 + PCA ${st.geo.parts} 區 · 筆畫碰到 ${st.geo.hit} 根 · ${st.ms} ms` : `net ${st.ms_net} ms`;
}
const SEL_HTML = `<label title="模型（影像）：把畫筆畫的影像（照片 / 渲染）連同筆畫送進挑染模型判斷髮絲。3D 投影 + PCA 分區：圈選區直接顯示 3D 髮絲模型（各角度都是同一個模型的光柵化，融合也用同一個），不經模型：每個角度上看得到的髮絲依落在筆畫內的比例決定，被擋住的髮絲跟著它所在的 PCA 分區（依髮根與形狀遞迴二分）中看得到的髮絲走；不會選到筆畫正後方、但屬於別處的髮絲（例如後腦）">標記</label><select id="sel"><option value="net">模型（影像）</option><option value="geo">3D 投影 + PCA 分區</option></select><select id="parts" title="PCA 分區數：越多每區越細（約 髮絲數 / 分區數 根一區）"><option value="256">256 區</option><option value="512" selected>512 區</option><option value="1024">1024 區</option><option value="2048">2048 區</option></select>`;
function regionText(g) {
  return g && g.dropped ? ` · 單一區域：${g.parts > 1 ? `${g.parts} 塊只留最大的一塊，` : ""}去掉 ${g.dropped} 根` : "";
}

// result tabs: each keeps one fusion result (on the server, by tab id) and the settings it was made with; a fusion
// replaces the result of the tab it was started in. Angle, zoom, colors and the kind of view are shared by all tabs.
class ResultTabs {
  // opt: page ("fusion" / "drag"), read() -> the settings of the controls, write(settings), enter(tab): show it,
  // label(tab) -> short text, tip(tab) -> long text
  constructor(el, opt) {
    this.el = el; this.opt = opt; this.n = 0; this.tabs = [];
    el.className = "rtabs"; this.cur = this.make(); this.render();
  }
  make() { const t = {id: Math.random().toString(36).slice(2), n: ++this.n, fused: false, used: {}}; this.tabs.push(t); return t; }
  has(t) { return this.tabs.includes(t); }
  select(t) {
    if (t === this.cur) return;
    this.cur.ctl = this.opt.read(); this.cur = t;
    if (t.ctl) this.opt.write(t.ctl);
    this.render(); this.opt.enter(t);
  }
  add() { if (this.tabs.length < ResultTabs.MAX) this.select(this.make()); }       // starts with the current settings
  close(t) {
    if (this.tabs.length < 2) return;
    const i = this.tabs.indexOf(t); if (t === this.cur) this.select(this.tabs[i ? i - 1 : 1]);
    this.tabs.splice(i, 1); this.render(); this.drop(t);
  }
  drop(t) { api("result_close", {page: this.opt.page, tab: t.id}).catch(() => {}); }
  render() {
    this.el.innerHTML = "";
    const btn = (text, title, cls, f, to = this.el) => {
      const b = document.createElement("button"); b.textContent = text; b.title = title; b.className = cls; b.onclick = f; to.appendChild(b); return b;
    };
    for (const t of this.tabs) {
      const w = document.createElement("span"); w.className = "rtab" + (t === this.cur ? " on" : ""); this.el.appendChild(w);
      btn(`${t.n} ${t.busy ? "⏳ " : ""}${t.fused ? this.opt.label(t) : "（空）"}`, t.fused ? this.opt.tip(t) : "還沒有結果：改設定後融合", "", () => this.select(t), w);
      if (this.tabs.length > 1) btn("×", "關閉這個分頁", "x", () => this.close(t), w);
    }
    btn("＋", "開新分頁：保留目前的結果，用別的設定再融合一次來比較（最多 " + ResultTabs.MAX + " 個）", "add", () => this.add()).disabled = this.tabs.length >= ResultTabs.MAX;
  }
}
ResultTabs.MAX = 6;             // = app.MAX_RESULTS

// progress of a result tab's fusion (/fusion, /drag): fusions of different tabs run at the same time on the server, each
// polled on its own (GET /api/fusion_progress {page, tab} every 0.5 s while its run request is in flight, from 0.4 s on);
// the bar (#fprog, #fbar, #ftxt) shows the tab on screen: call showTabProgress(rt.cur) when the tab changes
function fmtSec(s) { s = Math.max(0, Math.round(s)); return s < 60 ? s + " s" : Math.floor(s / 60) + " 分 " + String(s % 60).padStart(2, "0") + " 秒"; }
function showTabProgress(t) {
  const p = t && t.prog;
  if (!p || !p.running) { $("fprog").hidden = true; return; }
  $("fprog").hidden = false; $("fbar").value = p.frac;
  $("ftxt").textContent = p.queued ? `${p.label} · 已等 ${fmtSec(p.elapsed)}` :
    `${p.step}/${p.steps} ${p.label} · ${(100 * p.frac).toFixed(0)} % · 已 ${fmtSec(p.elapsed)} · ` +
    (p.eta == null ? "剩餘時間估計中" : `剩約 ${fmtSec(p.eta)}${p.learned ? "" : "（首次，粗估）"}`);
}
function tabProgress(page, t, isCur) {
  let alive = true, timer = null;
  const tick = async () => {
    if (!alive) return;
    try {
      const p = await api("fusion_progress", {page, tab: t.id});
      if (!alive) return;
      t.prog = p;
      if (isCur(t)) showTabProgress(t);
    } catch (e) {}
    if (alive) timer = setTimeout(tick, 500);
  };
  timer = setTimeout(tick, 400);
  return {stop() { alive = false; clearTimeout(timer); t.prog = null; if (isCur(t)) showTabProgress(t); }};
}
{
  const st = document.createElement("style"); document.head.appendChild(st);
  st.textContent = `.rtabs { display:flex; flex-wrap:wrap; gap:4px; margin:0 0 6px; }
    .rtab { display:inline-flex; max-width:100%; border:1px solid var(--line); border-radius:5px; background:#2a2d35; overflow:hidden; }
    .rtab.on { border-color:var(--acc); } .rtab.on button:first-child { color:var(--acc); }
    .rtab button { border:0; background:none; padding:2px 7px; font-size:12px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
    .rtab button.x { padding:2px 6px 2px 0; color:var(--dim); flex:none; } .rtab button.x:hover { color:var(--fg); }
    .rtabs .add { padding:2px 9px; font-size:12px; }`;
}

// left sidebar (all three pages): <aside class="side"> holds the settings, the fuse button / status and the result tabs;
// fixed to the left, scrolls on its own, so the images stay in view while switching. --side = its width (0 when collapsed);
// each page's --s (image size) subtracts it.
{
  const st = document.createElement("style"); document.head.appendChild(st);
  st.textContent = `:root { --side:300px; } :root.sb-off { --side:0px; }
    body { padding-left:var(--side); }
    .side { position:fixed; left:0; top:0; bottom:0; width:var(--side); overflow-y:auto; overflow-x:hidden; z-index:5;
            background:var(--panel); border-right:1px solid var(--line); padding:10px 12px 16px; }
    :root.sb-off .side { display:none; }
    .side .sb-top { display:flex; flex-wrap:wrap; gap:4px 10px; align-items:baseline; margin-bottom:4px; }
    .side .sb-top b { font-size:14px; flex-basis:100%; display:flex; } .side .sb-top b .grow { flex:1; }
    .side .sb-top a { font-size:12px; color:var(--acc); }
    .side h4 { margin:12px 0 6px; padding-top:8px; border-top:1px solid var(--line); font-size:12px; font-weight:600; color:var(--fg); }
    .side label { color:var(--dim); }
    .side .f { display:flex; gap:6px; align-items:center; margin-bottom:6px; min-width:0; }
    .side .f > label:first-child, .side .f > .lab { flex:none; width:84px; color:var(--dim); }
    .side .f > select, .side .f > input[type=text], .side .f > input[type=range] { flex:1; min-width:0; width:0; }
    .side .f > .wide { flex:1; }
    .side #selbox { display:flex; gap:6px; align-items:center; margin-bottom:6px; }
    .side #selbox > label { flex:none; width:84px; }
    .side #selbox > select { flex:1; min-width:0; width:0; } .side #selbox > #parts { flex:.7; }
    .side #status { margin:6px 0 0; max-width:none; white-space:normal; overflow-wrap:anywhere; font-size:12px; }
    .side #fprog { display:flex; flex-wrap:wrap; margin-top:6px; } .side #fprog[hidden] { display:none; } .side #fbar { width:100%; }
    .side .rtabs { flex-direction:column; flex-wrap:nowrap; gap:4px; }
    .side .rtab { display:flex; width:100%; } .side .rtab button:first-child { flex:1; min-width:0; text-align:left; padding:5px 8px; font-size:12px; }
    .side .rtab button.x { padding:5px 8px; } .side .rtabs .add { align-self:flex-start; }
    #sbtoggle { position:fixed; left:calc(var(--side) - 1px); top:8px; z-index:6; padding:2px 6px; border-radius:0 5px 5px 0; font-size:12px; }`;
  const init = () => {
    const b = document.createElement("button"); b.id = "sbtoggle"; document.body.appendChild(b);
    const set = off => { document.documentElement.classList.toggle("sb-off", off); b.textContent = off ? "☰" : "⟨"; b.title = off ? "顯示設定欄" : "收起設定欄";
                         try { localStorage.sbOff = off ? "1" : ""; } catch (e) {} };
    b.onclick = () => { set(!document.documentElement.classList.contains("sb-off")); window.dispatchEvent(new Event("resize")); };
    set(!!(window.localStorage && localStorage.sbOff));
  };
  if (document.body) init(); else document.addEventListener("DOMContentLoaded", init);
}

// seam-smoothed flow weights of the latent blend (strokeapp.seamflow), shared by /fusion and /drag: put FLOW_HTML into a
// container after the Gaussian mask control, bindFlow(changed); flowArgs(off) -> the query, flowName() -> "" = off
const FLOW_CTL = ["lspace", "ldetail", "flowmix", "fband", "fguide", "fgain", "fbeta", "fk", "fbv", "fr"];
const FLOW_HTML = `<div class="f"><label title="Gaussian mask / 髮流平滑決定權重後，在哪裡把一根髮絲和另一個髮型（髮根最近的那根）合併（strokeapp/strandspace.py）。DiffLocks VAE = 原本的 64 維 latent 加權平均；先轉到髮流方向 = 兩根先繞髮根的頭皮法線轉到平滑後的髮流方向（帶內只用自己 latent 的髮絲也轉），重新編碼後再加權平均，轉動沿髮絲到 8 cm 處漸減為 0（沒開髮流平滑時同「先互相對齊」）；先互相對齊 = 轉到兩者依權重的中間方向再平均（strokeapp/alignmix.py）；只旋轉 = 整根繞髮根的頭皮法線轉向另一邊的生長方向（形狀不變，對照用）；骨架 + 局部殘差 = HairGPT 式分解：低頻骨架（DCT 4 個係數，代表生長方向與整體走向）逐段 slerp 混合，捲度等細節在骨架的平行移動座標系下表示、與方向無關；Perm PCA = Perm 的頻域 PCA 係數，前 10 個（低頻）混合。兩者都不經 GPU">混合空間</label><select id="lspace"><option value="difflocks">DiffLocks VAE</option><option value="align_flow">DiffLocks VAE，先轉到髮流方向</option><option value="align_mean">DiffLocks VAE，先互相對齊</option><option value="rotate">只旋轉</option><option value="backbone">骨架 + 局部殘差</option><option value="perm">Perm PCA</option></select><select id="ldetail" disabled title="細節（骨架 + 局部殘差：殘差；Perm PCA：後 54 個係數）：保留自己的（捲度不變）或同樣依權重混合"><option value="own">細節保留自己</option><option value="mix">細節也混合</option></select></div>
<div class="f"><label title="髮流平滑後再混合 latent（strokeapp/seamflow.py）：A、B 各自的髮根走向場（頭皮貼圖 4×4 texel 一格），依 mask 拼成融合後的場，只在接縫兩側的帶狀區平滑（預設 ±16 格、線場＋分線）；帶內每根髮絲對 A、B 的權重 = 各自該格走向與平滑後走向的 cos（ReLU：<0 視為 0），latent = 加權平均後解碼。Gaussian mask 也開啟時，權重再乘上 (1−M, M)">髮流平滑</label><select id="flowmix" title="權重：ReLU = max(cos, 0)（原方法）；softmax = exp((cos−1)/0.25)，反向也有小權重；硬選 = 只取 cos×增益較大的那一邊，不平均"><option value="">不套用</option><option value="relu">ReLU(cos)</option><option value="softmax">softmax(cos)</option><option value="hard">硬選</option></select></div>
<div class="f"><span class="lab"></span><select id="fband" disabled title="平滑帶寬：接縫兩側各幾格（1 格 = 4 texel）；帶外的場與髮絲不動"><option value="2">帶寬 ±2 格</option><option value="4">帶寬 ±4 格</option><option value="8">帶寬 ±8 格</option><option value="12">帶寬 ±12 格</option><option value="16" selected>帶寬 ±16 格（大幅變動）</option></select><select id="fguide" disabled title="Poisson：保留 A、B 各自的場的變化，只把接縫的跳躍攤平到帶內；Laplace：帶內求最平滑的場；方向場：單位複數方向場（Knöppel 2013），大角度均勻轉、不縮短；線場＋分線：反向視為同一方向（分線、假生長線不抵消），再以 min cut 決定分線位置（短、髮絲垂直離開），配合大帶寬讓生長線拉直"><option value="poisson">Poisson</option><option value="laplace">Laplace</option><option value="direction">方向場</option><option value="line" selected>線場＋分線</option></select></div>
<div class="f"><span class="lab"></span><select id="fgain" disabled title="mask 增益：髮根所在位置 mask 指定的那個髮型，權重乘上這個倍數（同向時相對極高；反向時 ReLU 仍是 0，才換用另一邊）。×1 = 不用 mask（原方法，對照用）"><option value="1">mask ×1（不用）</option><option value="10" selected>mask ×10</option><option value="100">mask ×100</option></select></div>
<div class="f"><span class="lab"></span><select id="fbeta" disabled title="權重 = β0·X(g)·V(g) + Σ βi·ui·D(gi)·V(gi)：X(g) = 該格的髮根走向，V = 平滑後的場，gi = 該格髮絲往下投影蓋住最多的 k 格，ui = 蓋住的比例，D(gi) = 這些髮絲經過 gi 時的實際切線方向。base：只看髮根那一格（βi = 0，舊方法）；常數：β1..βk = β；等比：βi = βi−1·r（β1 = r）。β0 = 1"><option value="base">β：base（只看髮根）</option><option value="const" selected>β：常數</option><option value="geom">β：等比</option></select><select id="fk" disabled title="k：每格取幾個投影格"><option value="1">k = 1</option><option value="2">k = 2</option><option value="4" selected>k = 4</option><option value="6">k = 6</option><option value="8">k = 8</option><option value="12">k = 12</option></select><select id="fbv" disabled title="常數 β（β1..βk，需 < β0 = 1）"><option value="0.1">β = 0.1</option><option value="0.2">β = 0.2</option><option value="0.3" selected>β = 0.3</option><option value="0.5">β = 0.5</option><option value="0.7">β = 0.7</option></select><select id="fr" disabled title="等比的公比 r：β1 = r、β2 = r²…（需 < 1）"><option value="0.25">r = 0.25</option><option value="0.5" selected>r = 0.5</option><option value="0.75">r = 0.75</option><option value="0.9">r = 0.9</option></select></div>`;
// the tab 頭皮髮流 of the result panel: which fields the shown result has (t: a result tab)
function syncFlowSrc(t) {
  const s = document.getElementById("flowsrc");
  for (const [v, ok] of [["pre", t.post], ["target", t.flowField]]) {
    const o = s.querySelector(`[value=${v}]`); o.disabled = o.hidden = !ok;
    if (!ok && s.value === v) s.value = "result";
  }
}
function syncFlow() {
  const g = k => document.getElementById(k);
  if (!g("flowmix")) return;
  const off = g("flowmix").disabled || !g("flowmix").value;
  for (const k of ["fband", "fguide", "fgain", "fbeta"]) g(k).disabled = off;
  const b = g("fbeta").value;
  g("fk").disabled = off || b === "base"; g("fbv").disabled = off || b !== "const"; g("fr").disabled = off || b !== "geom";
  g("fbv").style.display = b === "geom" ? "none" : ""; g("fr").style.display = b === "geom" ? "" : "none";
  g("lspace").disabled = g("flowmix").disabled;
  g("ldetail").disabled = g("lspace").disabled || !["backbone", "perm"].includes(g("lspace").value);
}
function bindFlow(changed) { for (const k of FLOW_CTL) document.getElementById(k).addEventListener("change", () => { syncFlow(); changed(); }); syncFlow(); }
function flowArgs(off) {
  if (!document.getElementById("flowmix") || off) return {flowmix: "", space: ""};
  const v = k => document.getElementById(k).value, m = v("flowmix"), sp = {space: v("lspace"), detail: v("ldetail")};
  const b = v("fbeta"), beta = b === "base" ? {flow_beta: b} : {flow_beta: b, flow_k: +v("fk"), ...(b === "const" ? {flow_bv: +v("fbv")} : {flow_r: +v("fr")})};
  return m ? {flowmix: m, flow_band: +v("fband"), flow_guide: v("fguide"), flow_gain: +v("fgain"), ...beta, ...sp} : {flowmix: "", ...sp};
}
function flowName(off) {
  const a = flowArgs(off), sp = spaceName(a.space, a.detail);
  const bn = !a.flowmix ? "" : a.flow_beta === "base" ? " β base" : ` k${a.flow_k} ` + (a.flow_beta === "const" ? `β${a.flow_bv}` : `r${a.flow_r}`);
  return (a.flowmix ? `${a.flowmix}/${a.flow_guide} ±${a.flow_band} mask×${a.flow_gain}${bn}` : "") + (sp ? (a.flowmix ? " " : "") + sp : "");
}
const SPACE_NAMES = {align_flow: "先轉到髮流方向", align_mean: "先互相對齊", rotate: "只旋轉", backbone: "骨架+殘差", perm: "Perm PCA"};
function spaceName(space, detail) {               // "" = the DiffLocks VAE (the default)
  return !space || space === "difflocks" ? "" : "[" + SPACE_NAMES[space] + (["backbone", "perm"].includes(space) && detail === "mix" ? "，細節混合" : "") + "]";
}
// the curl transition (strokeapp.curlstyle), the select #style of /fusion and /drag
const styleArg = () => isBase() ? "none" : document.getElementById("style").value;
const STYLE_NAMES = {smooth: "平滑化", a: "全採用 A", b: "全採用 B"};
const styleName = v => STYLE_NAMES[v] ? ` · 捲度 ${STYLE_NAMES[v]}` : "";
function styleText(c) {
  if (!c || !STYLE_NAMES[c.mode]) return "";
  if (c.n == null) return `\n捲度過渡：${STYLE_NAMES[c.mode]}`;            // (several regions: the per-step lines have the numbers)
  return `\n捲度過渡（${STYLE_NAMES[c.mode]}）：` + (!c.n_changed ? "沒有需要改的髮絲" : `改動 ${c.n_changed} / ${c.n} 根` + (c.n_donor ? `（${c.n_donor} 根借用另一髮型的捲）` : "") +
    ` · 半徑 A ${c.R_mm[0].toFixed(1)} / B ${c.R_mm[1].toFixed(1)} mm · 波長 A ${c.lam_cm[0].toFixed(1)} / B ${c.lam_cm[1].toFixed(1)} cm · ${(c.ms / 1000).toFixed(1)} s`);
}
// the stats' latent blend line (Gaussian mask and / or the seam flow)
function latentText(l) {
  if (!l) return "";
  const f = l.flow, sp = spaceName(l.space, l.detail),
        name = (l.sigma ? `Gaussian mask σ ${l.sigma}` : "") + (f ? (l.sigma ? " + " : "") + `髮流平滑 ${f.mode}/${f.guide} ±${f.band} mask×${f.gain}` + (f.topk == null ? "" : !f.topk ? " β base" : ` k${f.topk} ` + (f.beta_kind === "geom" ? `β 等比 r${f.beta_step}` : `β ${f.beta}`)) : "") + (sp ? " " + sp : "");
  if (l.n == null) return `\n${name}`;                                   // (several regions: the per-step lines have the numbers)
  const deg = x => x == null ? "–" : x.toFixed(1) + "°";
  return (!l.n_changed ? `\n${name}：沒有接縫或沒有可換的髮絲，未改動` : `\n${name}：改動 ${l.n_changed} / ${l.n} 根` + (l.no_other ? `（另 ${l.no_other} 根附近沒有另一髮型的髮絲，未改）` : "") + `${l.align ? ` · 對齊前兩邊相差 ${l.align.between}°、轉動 ${l.align.turn}°（中位數；只轉動 ${l.align.n_only_turned} 根）` : ""} · 穿過頭的髮絲 ${l.through_head.join(" → ")} 根 · ${(l.ms / 1000).toFixed(1)} s`) +
    (f && f.seam_angle ? `\n　接縫走向夾角：場 ${deg(f.seam_angle[0])} → 平滑後 ${deg(f.seam_angle[1])}` + (f.seam_angle_hair ? ` · 融合後髮型 ${deg(f.seam_angle_hair[0])} → ${deg(f.seam_angle_hair[1])}` : "") +
      ` · 帶內 ${f.n_band} 根（走向不明 ${f.n_undefined}）· 換用另一髮型的平均比重 ${f.other_share.toFixed(2)}` : "");
}

async function gptPrompt(page, regions) {        // the inputs as files + a prompt for a local agent (strokeapp/gptexport.py), to copy
  status("匯出給 GPT 的輸入 …");
  const r = await api("gpt_export", {page, regions});
  status("已匯出 " + r.dir);
  const d = document.createElement("dialog"); d.className = "savedlg"; d.style.width = "min(900px, 92vw)";
  d.innerHTML = `<form method="dialog"><b>給 GPT（本機 agent）的命令</b>
    <textarea class="gptmd" spellcheck="false" style="height:55vh;font:12px/1.5 ui-monospace,monospace;background:var(--bg);color:var(--fg);border:1px solid var(--line);border-radius:4px;padding:8px"></textarea>
    <small class="gptinfo" style="overflow-wrap:anywhere"></small>
    <div><button type="button" class="ok copy">複製</button><span class="grow"></span><button value="cancel">關閉</button></div></form>`;
  document.body.appendChild(d);
  const t = d.querySelector("textarea"), c = d.querySelector(".copy"); t.value = r.prompt;
  d.querySelector(".gptinfo").textContent = `輸入檔與 prompt.md 在 ${r.dir}（${r.mb} MB）。可以先在上面修改再複製。跑完後，把 ${r.result} 填進髮型欄` +
    (r.has_crop ? "" : `、照片欄填 ${r.photo}`) + " 就能載入結果。";
  c.onclick = async () => {
    try { await navigator.clipboard.writeText(t.value); } catch (e) { t.focus(); t.select(); document.execCommand("copy"); }
    c.textContent = "已複製 ✓"; setTimeout(() => c.textContent = "複製", 1500);
  };
  d.addEventListener("close", () => d.remove());
  d.showModal(); t.scrollTop = 0;
}

// save dialog (all three pages): asks the folder and the result's folder name (prefilled: the last folder used on this
// page, else the default; name = <time>__<hairs>), then calls the page's save API with save_dir / save_name; a folder that
// already exists and is not empty is overwritten only after asking. -> the API's answer, or null when cancelled
async function saveAs(page, apiName, q) {
  const info = await api("save_info", {...q, page});
  const key = "saveDir_" + page;
  let last = ""; try { last = localStorage[key] || ""; } catch (e) {}
  const d = document.createElement("dialog"); d.className = "savedlg";
  d.innerHTML = `<form method="dialog"><b>儲存結果</b>
    <label>位置（資料夾）<input type="text" class="sdir" spellcheck="false"></label>
    <label>名稱（在上面的資料夾內建立這個資料夾，放所有輸出檔）<input type="text" class="sname" spellcheck="false"></label>
    <small>相對路徑以專案資料夾 ${info.root} 為準，~ = 家目錄；不存在的資料夾會自動建立</small>
    <div><button type="button" class="def">預設位置</button><span class="grow"></span><button value="cancel">取消</button><button value="ok" class="ok">儲存</button></div></form>`;
  document.body.appendChild(d);
  const fd = d.querySelector(".sdir"), fn = d.querySelector(".sname");
  fd.value = last || info.dir; fn.value = info.name;
  d.querySelector(".def").onclick = () => { fd.value = info.dir; fn.value = info.name; };
  d.showModal(); fn.focus(); fn.select();
  const ok = await new Promise(res => d.addEventListener("close", () => res(d.returnValue === "ok"), {once: true}));
  const dir = fd.value.trim(), name = fn.value.trim();
  d.remove();
  if (!ok) return null;
  const body = {...q, save_dir: dir, save_name: name};
  let r;
  try { r = await api(apiName, body); }
  catch (e) {
    if (!/已存在且不是空資料夾/.test(e.message) || !confirm(e.message.replace(/^\w+: /, "") + "\n覆寫裡面的同名檔案？")) throw e;
    r = await api(apiName, {...body, overwrite: true});
  }
  try { if (dir && dir !== info.dir) localStorage[key] = dir; else delete localStorage[key]; } catch (e) {}
  return r;
}
{
  const st = document.createElement("style"); document.head.appendChild(st);
  st.textContent = `.savedlg { background:var(--panel); color:var(--fg); border:1px solid var(--line); border-radius:8px; padding:14px 16px; width:min(640px, 90vw); }
    .savedlg::backdrop { background:rgba(0,0,0,.5); }
    .savedlg form { display:flex; flex-direction:column; gap:10px; }
    .savedlg label { display:flex; flex-direction:column; gap:4px; color:var(--dim); font-size:12px; }
    .savedlg input { width:100%; box-sizing:border-box; font-family:monospace; }
    .savedlg small { color:var(--dim); }
    .savedlg div { display:flex; gap:8px; } .savedlg .grow { flex:1; } .savedlg .ok { border-color:var(--acc); color:var(--acc); }`;
}
