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
    el.innerHTML = `<h3>頭皮向量場 / 指標 <span class="tabs"><button data-f="fused" class="on">融合結果</button><button data-f="a" disabled title="載入時的髮型 A，未融合">A</button><button data-f="b" disabled title="載入時的髮型 B，未融合">B</button></span><span class="grow"></span><span class="hint" style="font-weight:400;color:var(--dim);font-size:12px">上 = 額頭，下 = 後腦，左 = 照片的右側</span></h3>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px 8px;align-items:end">
        <div style="color:var(--dim)">向量場</div><div class="tabs" style="white-space:normal">${Object.entries(FLOW_MAPS).map(([k, m]) => `<button data-m="${k}" title="${m.title}">${m.name}</button>`).join("")}</div>
        <div><img style="${im}" alt=""></div><div><img style="${im}" alt=""></div>
        <div style="color:var(--dim);font-size:12px;align-self:start">向量場：每格髮絲的平均方向（髮根 → 髮尾），顏色 = 來源（A / B 色），越短 = 方向越不一致或越垂直頭皮；白線 = A / B 交界</div>
        <div class="mcap" style="color:var(--dim);font-size:12px;align-self:start"></div>
      </div><table class="ftab"></table><div class="stats"></div>`;
    this.imgs = el.querySelectorAll("img"); this.stats = el.querySelector(".stats"); this.table = el.querySelector(".ftab");
    this.tabs = el.querySelectorAll("[data-f]"); this.mcap = el.querySelector(".mcap"); this.maps = el.querySelectorAll("[data-m]");
    this.res = null; this.map = "div";                        // the shown answer of the server: it has all the maps
    this.nums = {};                                           // fused / a / b -> stats, for the table
    for (const b of this.maps) b.onclick = () => { this.map = b.dataset.m; this.paint(); };
    for (const b of this.tabs) b.onclick = () => {
      this.tab = b.dataset.f; for (const x of this.tabs) x.classList.toggle("on", x === b); this.refresh();
    };
    this.paint();
  }
  fused(on = true) { this.on = on; delete this.nums.fused; if (this.tab === "fused") this.refresh(); else { this.paintTable(); this.side(); } }
  loaded(a, b) {                                // which hairs are loaded (called after every load)
    this.tabs[1].disabled = !a; this.tabs[2].disabled = !b; delete this.nums.a; delete this.nums.b;
    if (this.tab !== "fused") this.refresh(); else { this.paintTable(); this.side(); }
  }
  label(f) { return [...this.tabs].find(b => b.dataset.f === f).textContent; }
  paint() {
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
        角度、縮放、顏色、「髮型 / 後處理前 / 只看 A、B」都跟著「融合結果」面板；「頭皮 mask」時仍顯示髮型。</div>`;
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
function syncPreset() { for (const k of ["rescue", "parting"]) if ($(k)) $(k).disabled = isBase(); $("latent").disabled = isBase(); $("maxs").disabled = isBase() || $("preset").value === "none"; }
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
