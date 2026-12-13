// File picker modal shared by app.html and fusion.html (served at /picker.js).
// Lists only the server's hair folders (hairsrc.ROOTS + GT samples) through /api/browse, plus recently loaded hairs.
//   const r = await openPicker({kind: "hair"});    // -> {spec, image} or null (cancelled)
//   const r = await openPicker({kind: "image"});   // -> {spec} (a photo path) or null
// Hairs show a 4-view preview (front / side / back / side; /api/thumb, rendered once and cached by strokeapp.thumbs):
// in the right pane for the selected / hovered item, and as cards in the thumbnail view (list / grid toggle).
(() => {
  const css = `
  .pk-back { position:fixed; inset:0; background:rgba(0,0,0,.55); z-index:50; display:flex; align-items:center; justify-content:center; }
  .pk { width:min(1240px, 96vw); height:min(780px, 92vh); background:#1f2127; border:1px solid #30333b; border-radius:10px;
        display:flex; flex-direction:column; color:#e6e6ea; font:13px/1.4 system-ui, sans-serif; box-shadow:0 10px 40px #000a; }
  .pk-head { display:flex; gap:8px; align-items:center; padding:8px 10px; border-bottom:1px solid #30333b; }
  .pk-head b { font-weight:600; } .pk-head .pk-crumb { color:#9a9ca6; flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .pk-head input { width:200px; }
  .pk-body { flex:1; display:flex; min-height:0; }
  .pk-side { width:190px; border-right:1px solid #30333b; overflow:auto; padding:6px 0; }
  .pk-side div { padding:5px 12px; cursor:pointer; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .pk-side div:hover { background:#2a2d35; } .pk-side div.on { color:#ffd84a; background:#2a2d35; }
  .pk-side .pk-sep { color:#9a9ca6; cursor:default; font-size:11px; padding-top:10px; } .pk-side .pk-sep:hover { background:none; }
  .pk-list { flex:1; overflow:auto; padding:4px 0; }
  .pk-row { display:flex; gap:8px; padding:4px 12px; cursor:pointer; align-items:baseline; }
  .pk-row:hover { background:#2a2d35; } .pk-row.sel { background:#3a3420; }
  .pk-row .pk-ic { width:16px; text-align:center; } .pk-row .pk-n { flex:1; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .pk-row .pk-d { color:#9a9ca6; font-size:11px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:45%; }
  .pk-foot { display:flex; gap:8px; align-items:center; padding:8px 10px; border-top:1px solid #30333b; }
  .pk-foot .pk-sel { flex:1; color:#9a9ca6; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
  .pk-msg { color:#9a9ca6; padding:12px; }
  .pk-mode { display:flex; } .pk-mode button { border-radius:0; } .pk-mode button.on { background:#3a3420; color:#ffd84a; }
  .pk-mode button:first-child { border-radius:4px 0 0 4px; } .pk-mode button:last-child { border-radius:0 4px 4px 0; }
  .pk-prev { width:340px; border-left:1px solid #30333b; padding:10px; display:flex; flex-direction:column; gap:8px; overflow:auto; }
  .pk-prev .pk-pimg { width:100%; aspect-ratio:1; background:#282a32; border-radius:6px; display:flex; align-items:center;
                      justify-content:center; color:#9a9ca6; overflow:hidden; }
  .pk-prev .pk-pimg { position:relative; } .pk-prev .pk-pimg img { position:absolute; inset:0; width:100%; height:100%; object-fit:contain; display:block; }
  .pk-prev .pk-pname { font-weight:600; word-break:break-all; } .pk-prev .pk-pspec { color:#9a9ca6; font-size:11px; word-break:break-all; }
  .pk-list.grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(168px, 1fr)); grid-auto-rows:max-content; gap:8px; padding:8px; align-content:start; }
  .pk-list.grid .pk-msg, .pk-list.grid .pk-row { grid-column:1 / -1; }
  .pk-card { border:1px solid #30333b; border-radius:6px; cursor:pointer; overflow:hidden; background:#24262d; }
  .pk-card:hover { border-color:#5a5d68; } .pk-card.sel { border-color:#ffd84a; background:#3a3420; }
  .pk-card .pk-cimg { position:relative; padding-top:100%; background:#282a32; color:#6a6c76; font-size:28px; }
  .pk-card .pk-cimg > * { position:absolute; inset:0; display:flex; align-items:center; justify-content:center; }
  .pk-card .pk-cimg img { width:100%; height:100%; object-fit:contain; display:block; }
  .pk-card .pk-cimg .pk-wait { font-size:11px; }
  .pk-card .pk-cn { padding:4px 6px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; font-size:12px; }
  .pk-card .pk-cd { padding:0 6px 4px; color:#9a9ca6; font-size:11px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }`;
  const st = document.createElement("style"); st.textContent = css; document.head.appendChild(st);
  const KEY = "strokeapp.picker.";

  async function call(body) {
    const r = await fetch("/api/browse", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    const j = await r.json(); if (!r.ok) throw new Error(j.error || r.status); return j;
  }
  const thumbUrl = spec => "/api/thumb?spec=" + encodeURIComponent(spec);
  function thumbImg(spec, box, lazy) {         // <img> into box (lazy: loads when scrolled into view); a placeholder
    const ph = box.firstElementChild;           // (box's first child, if any) until the server has rendered it (~1-2 s)
    const im = new Image(); im.alt = ""; im.style.visibility = "hidden"; if (lazy) im.loading = "lazy";
    im.onload = () => { im.style.visibility = ""; if (ph) ph.remove(); };
    im.onerror = () => { im.remove(); if (ph) ph.textContent = "無法預覽"; else box.textContent = "無法預覽"; };
    im.src = thumbUrl(spec);
    box.appendChild(im);
    return im;
  }
  async function recentList() {
    try { return (await (await fetch("/api/recent")).json()).recent || []; } catch (e) { return []; }
  }

  window.openPicker = function ({kind = "hair", title} = {}) {
    return new Promise(resolve => {
      const back = document.createElement("div"); back.className = "pk-back";
      back.innerHTML = `<div class="pk">
        <div class="pk-head"><b></b><span class="pk-crumb"></span><button class="pk-up" title="上一層">↑ 上一層</button>
          <input class="pk-filter" type="text" placeholder="篩選名稱…">
          <span class="pk-mode"><button data-m="list" title="清單">☰ 清單</button><button data-m="grid" title="縮圖（4 視角）">▦ 縮圖</button></span></div>
        <div class="pk-body"><div class="pk-side"></div><div class="pk-list"></div>
          <div class="pk-prev"><div class="pk-pimg">選一個髮型看預覽</div><div class="pk-pname"></div><div class="pk-pspec"></div>
            <div class="pk-pspec">預覽 = 髮絲光柵化的 4 個視角（正面 / 側 / 後 / 側），不是 Blender 渲染</div></div></div>
        <div class="pk-foot"><span class="pk-sel">—</span><button class="pk-cancel">取消</button><button class="pk-ok primary" disabled>選擇</button></div>
      </div>`;
      document.body.appendChild(back);
      const q = s => back.querySelector(s);
      q(".pk-head b").textContent = title || (kind === "image" ? "選擇照片" : "選擇髮型檔");
      let roots = [], root = null, rel = "", entries = [], sel = null, recent = [];
      const hair = kind === "hair";
      let mode = hair ? (localStorage.getItem(KEY + "mode") || "grid") : "list";
      if (!hair) { q(".pk-prev").remove(); q(".pk-mode").remove(); }
      for (const b of back.querySelectorAll(".pk-mode button")) b.onclick = () => {
        mode = b.dataset.m; localStorage.setItem(KEY + "mode", mode); renderList(); };
      let shown = null, hoverT = 0;
      function showPreview(v) {                  // right pane: v = {spec, name} or null
        if (!hair || (v && shown && v.spec === shown.spec)) return;
        shown = v;
        const box = q(".pk-pimg");
        q(".pk-pname").textContent = v ? (v.name || "") : ""; q(".pk-pspec").textContent = v ? v.spec : "";
        if (!v) { box.textContent = "選一個髮型看預覽"; return; }
        box.innerHTML = "<span>渲染預覽中…</span>"; thumbImg(v.spec, box, false);
      }
      const hoverIn = v => { clearTimeout(hoverT); hoverT = setTimeout(() => showPreview(v), 120); };
      const hoverOut = () => { clearTimeout(hoverT); hoverT = setTimeout(() => showPreview(sel), 200); };
      const done = v => { back.remove(); document.removeEventListener("keydown", onKey); resolve(v); };
      const onKey = e => { if (e.key === "Escape") done(null); };
      document.addEventListener("keydown", onKey);
      back.addEventListener("pointerdown", e => { if (e.target === back) done(null); });
      q(".pk-cancel").onclick = () => done(null);
      q(".pk-ok").onclick = () => sel && done(sel);
      q(".pk-filter").oninput = () => renderList();
      q(".pk-up").onclick = () => { if (root && root !== "__recent" && rel) go(root, rel.includes("/") ? rel.slice(0, rel.lastIndexOf("/")) : ""); };

      function select(v, row) {
        sel = v;
        for (const r of q(".pk-list").children) r.classList.toggle("sel", r === row);
        if (v) showPreview(v);
        q(".pk-sel").textContent = v ? v.spec + (v.image ? "  ＋ 照片 " + v.image : "") : "—";
        q(".pk-ok").disabled = !v;
      }
      function renderSide() {
        const s = q(".pk-side"); s.innerHTML = "";
        const add = (label, key, title) => {
          const d = document.createElement("div"); d.textContent = label; d.title = title || label;
          d.classList.toggle("on", root === key); d.onclick = () => key === "__recent" ? showRecent() : go(key, ""); s.appendChild(d);
        };
        if (kind === "hair") add(`🕘 最近使用（${recent.length}）`, "__recent");
        const sep = document.createElement("div"); sep.className = "pk-sep"; sep.textContent = "資料夾"; s.appendChild(sep);
        for (const r of roots) add("📁 " + r.label, r.label, r.path);
      }
      function row(icon, name, detail, onclick, ondbl, v) {
        if (v && mode === "grid") return card(icon, name, detail, onclick, ondbl, v);
        const r = document.createElement("div"); r.className = "pk-row";
        if (v && hair) { r.onmouseenter = () => hoverIn(v); r.onmouseleave = hoverOut; }
        r.innerHTML = `<span class="pk-ic"></span><span class="pk-n"></span><span class="pk-d"></span>`;
        r.children[0].textContent = icon; r.children[1].textContent = name; r.children[2].textContent = detail || "";
        r.title = detail || name;
        r.onclick = () => onclick(r); if (ondbl) r.ondblclick = ondbl;
        return r;
      }
      function card(icon, name, detail, onclick, ondbl, v) {       // thumbnail view: 4-view preview + name
        const c = document.createElement("div"); c.className = "pk-card"; c.title = (detail ? detail + "\n" : "") + v.spec;
        c.innerHTML = `<div class="pk-cimg"></div><div class="pk-cn"></div><div class="pk-cd"></div>`;
        c.children[0].innerHTML = `<span class="pk-wait"></span>`; c.children[0].firstChild.textContent = icon + " 預覽中…";
        c.children[1].textContent = name; c.children[2].textContent = detail || "";
        thumbImg(v.spec, c.children[0], true);
        c.onmouseenter = () => hoverIn(v); c.onmouseleave = hoverOut;
        c.onclick = () => onclick(c); if (ondbl) c.ondblclick = ondbl;
        return c;
      }
      function renderList() {
        const L = q(".pk-list"), f = q(".pk-filter").value.trim().toLowerCase(); L.innerHTML = ""; select(null);
        L.classList.toggle("grid", mode === "grid");
        for (const b of back.querySelectorAll(".pk-mode button")) b.classList.toggle("on", b.dataset.m === mode);
        if (root === "__recent") {
          const xs = recent.filter(x => !f || (x.name + " " + x.spec).toLowerCase().includes(f));
          if (!xs.length) L.innerHTML = `<div class="pk-msg">${recent.length ? "沒有符合的項目" : "還沒有載入過髮型"}</div>`;
          for (const x of xs) {
            const v = {spec: x.spec, image: x.image || null, name: x.name || x.spec};
            L.appendChild(row("🕘", x.name || x.spec, mode === "grid" ? (x.t || "") : `${x.t || ""} · ${x.spec}${x.image ? " ＋ " + x.image : ""}`,
                              r => select(v, r), () => done(v), v));
          }
          return;
        }
        if (!root) { L.innerHTML = `<div class="pk-msg">從左邊選一個資料夾</div>`; return; }
        const xs = entries.filter(e => !f || e.name.toLowerCase().includes(f));
        if (!xs.length) L.innerHTML = `<div class="pk-msg">${entries.length ? "沒有符合的項目" : "（空的）"}</div>`;
        const cap = mode === "grid" ? 400 : 2000;     // grid cards each load an image
        for (const e of xs.slice(0, cap)) {
          if (e.type === "dir") L.appendChild(row("📁", e.name, "", () => go(root, rel ? rel + "/" + e.name : e.name)));
          else {
            const v = {spec: e.spec, image: null, name: e.name};
            L.appendChild(row(e.type === "image" ? "🖼" : "💇", e.name, e.spec.startsWith("sample:") ? "GT 髮型" : "",
                              r => select(v, r), () => done(v), e.type === "hair" ? v : null));
          }
        }
        if (xs.length > cap) L.insertAdjacentHTML("beforeend", `<div class="pk-msg">… 還有 ${xs.length - cap} 項，請用篩選</div>`);
      }
      async function go(r, sub) {
        q(".pk-list").innerHTML = `<div class="pk-msg">讀取中…</div>`;
        try {
          const j = await call({root: r, rel: sub, kind});
          if (j.roots.length) roots = j.roots;
          root = j.root; rel = j.rel || ""; entries = j.entries;
          localStorage.setItem(KEY + kind, JSON.stringify([root, rel]));
          q(".pk-crumb").textContent = root ? (j.path || root) : "";
          q(".pk-up").disabled = !rel; q(".pk-filter").value = "";
          renderSide(); renderList();
        } catch (e) {
          if (sub) return go(r, "");                   // a remembered sub-folder that is gone: the root itself
          q(".pk-list").innerHTML = ""; q(".pk-list").appendChild(Object.assign(document.createElement("div"), {className: "pk-msg", textContent: "錯誤：" + e.message})); }
      }
      function showRecent() {
        root = "__recent"; rel = ""; q(".pk-crumb").textContent = "最近載入的髮型（兩個頁面共用）"; q(".pk-up").disabled = true;
        q(".pk-filter").value = ""; renderSide(); renderList();
      }
      (async () => {
        if (kind === "hair") recent = await recentList();
        const j = await call({kind}); roots = j.roots;
        let last = null; try { last = JSON.parse(localStorage.getItem(KEY + kind)); } catch (e) {}
        if (kind === "hair" && recent.length) showRecent();
        else if (last && last[0] && (roots.some(r => r.label === last[0]))) go(last[0], last[1]);
        else if (roots.length) go(roots[0].label, "");
        else { renderSide(); renderList(); }
        q(".pk-filter").focus();
      })();
    });
  };
})();
