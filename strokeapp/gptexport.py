"""Hand the inputs of a fusion to another agent instead of fusing them here: a folder with everything as plain files and a
prompt (markdown) that refers to them by absolute path. An experiment: what does e.g. a GPT agent on this machine build?

    md = export(folder, hairs, page)      # writes the files + folder/prompt.md -> the prompt

hairs: [dict(name="A", hair=hairsrc.Hair, selected=(S,) bool, rgb=(3,) linear hair color, marked=[(label, image)],
             target_root=(S, 3) or None (drag: where the moved strands' roots go; NaN = not moved / off the scalp))]
page "fusion": [A = the base, B = the one its marked region takes hair from]; "drag": [the regions in order, .., B = the base]

    hair_<name>.npz   positions (S, P, 3) m, selected (S,), root_uv (S, 2) if known, target_root (drag, regions)
    photo_<name>.png, marked_<name>.png (photo / drawing views with the selection), views_<name>.png (3D, 4 directions)
    head.obj, scalp.obj   in the strands' coordinates;    output/   what the agent is asked to write
The prompt says what is wanted, the file formats and how to check it, not how to do it (that is the experiment), and to stay
out of this project's code. output/new_hair.npz has the format hairsrc loads; output/crop.json (synthetic photos) lets the pages
open it without giving a photo.
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np
from PIL import Image

from strokeapp import headfix, live, raster

YAWS = ((0, "front"), (90, "face to the right"), (180, "back"), (-90, "face to the left"))
MARK = np.float32([0.9, 0.02, 0.02])
OUT_NAME = "new_hair.npz"


def _obj(path, V, F):
    with open(path, "w") as f:
        f.write("".join("v %.6f %.6f %.6f\n" % tuple(v) for v in V))
        f.write("".join("f %d %d %d\n" % tuple(t) for t in np.asarray(F) + 1))


def _body():
    """the head and shoulders of the body mesh (the scene's mesh also has parts meters away)"""
    V, F = headfix._heads()[0]
    c = raster.scalp_mesh()["verts"].mean(0)
    F = F[(np.linalg.norm(V[F] - c, axis=-1) < 0.6).all(1)]
    k, F = np.unique(F, return_inverse=True)
    return V[k], F.reshape(-1, 3)


def _label(im, text):
    im = np.ascontiguousarray(im)
    cv2.putText(im, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (235, 235, 235), 2, cv2.LINE_AA)
    return im


def _views(h):
    """top row: the hair in its color, bottom: the selected strands red"""
    P, n = h["hair"].positions, len(h["hair"].positions)
    jit = raster.strand_jitter(n)[:, None]
    rows = [[], []]
    for yaw, text in YAWS:
        v = raster.view(P, yaw, 10, center=raster.head_center())
        for r, col in enumerate((np.broadcast_to(h["rgb"], (n, 3)), np.where(h["selected"][:, None], MARK, h["rgb"]))):
            rows[r].append(_label(raster.shade(v, (col * jit).astype(np.float32)), text))
    return np.concatenate([np.concatenate(r, 1) for r in rows])


def _crop_json(hair, od):
    """the base hair's crop.json next to the output, when it needs no other file (synthetic photo)"""
    f = hair.info.get("file")
    p = os.path.join(os.path.dirname(f), "crop.json") if f else ""
    if not os.path.isfile(p):
        return False
    c = json.load(open(p))
    if not c.get("synthetic"):
        return False
    json.dump(c, open(os.path.join(od, "crop.json"), "w"))
    return True


def export(od, hairs, page, meta=None):
    """meta: written to meta.json (where the inputs came from, for us; the prompt does not mention it)"""
    od = os.path.abspath(od)
    os.makedirs(os.path.join(od, "output"), exist_ok=True)
    for h in hairs:
        H, x = h["hair"], {}
        if H.root_uv is not None:
            x["root_uv"] = H.root_uv
        if h.get("target_root") is not None:
            x["target_root"] = h["target_root"].astype(np.float32)
        np.savez(os.path.join(od, f"hair_{h['name']}.npz"), positions=H.positions.astype(np.float32), selected=h["selected"], **x)
        Image.fromarray(H.img).save(os.path.join(od, f"photo_{h['name']}.png"))
        if h.get("marked"):
            Image.fromarray(np.concatenate([_label(im, t) for t, im in h["marked"]], 1)).save(os.path.join(od, f"marked_{h['name']}.png"))
        Image.fromarray(_views(h)).save(os.path.join(od, f"views_{h['name']}.png"))
    _obj(os.path.join(od, "head.obj"), *_body())
    m = raster.scalp_mesh()
    _obj(os.path.join(od, "scalp.obj"), m["verts"], m["faces"])
    _crop_json(hairs[0 if page == "fusion" else -1]["hair"], os.path.join(od, "output"))
    json.dump(dict(meta or {}, page=page), open(os.path.join(od, "meta.json"), "w"), indent=1, default=str)
    md = prompt(od, hairs, page)
    with open(os.path.join(od, "prompt.md"), "w", encoding="utf8") as f:
        f.write(md)
    return md


def prompt(od, hairs, page):
    p = lambda *x: "`" + os.path.join(od, *x) + "`"  # noqa: E731
    base = hairs[0] if page == "fusion" else hairs[-1]
    don = [h for h in hairs if h is not base]
    b, names = base["name"], "、".join(h["name"] for h in don)
    out = ["# 任務：把標示區域的頭髮拼接成一個新髮型", ""]
    if page == "fusion":
        d = don[0]
        out += [f"給定頭髮 {b}、{d['name']} 與各自的參考照片。請以 {b} 為底，把 {b} 標示的區域換成 {d['name']} "
                + ("標示區域的頭髮" if d["selected"].any() else f"的頭髮（{d['name']} 沒有標示，請取用與 {b} 標示區域相同頭皮位置的頭髮）")
                + "，拼接成一個新的 3D 髮型。接合處要自然，並盡量保有兩個髮型原本的特徵。"]
    else:
        out += [f"給定頭髮 {names}、{b} 與各自的參考照片。請以 {b} 為底，把 {names} 標示區域的頭髮放到 {b} 頭上的指定位置、取代 {b} 在該處的頭髮，"
                "拼接成一個新的 3D 髮型。接合處要自然，並盡量保有各髮型原本的特徵。"]
        if len(don) > 1:
            out += ["", f"依 {' → '.join(h['name'] for h in don)} 的順序放上，重疊的地方以後放的為準。"]
    out += ["", "拼接方法由你決定；需要的話可以寫程式。", "", "## 輸入", ""]
    for h in hairs:
        n, k = len(h["hair"].positions), int(h["selected"].sum())
        if h is not base:
            role = "提供標示區域的頭髮"
            mark = f"`selected` = 要取用的 {k} 根" if k else "沒有標示（`selected` 全為 false）"
        elif page == "fusion":
            role, mark = "底", f"`selected` = 要被換掉的 {k} 根"
        else:
            role, mark = "底", f"`selected` = 髮根在放置位置內、要被取代的 {k} 根"
        out += [f"### 頭髮 {h['name']}（{role}）", "", f"- 髮絲：{p('hair_%s.npz' % h['name'])}，共 {n} 根，{mark}"]
        if h.get("target_root") is not None:
            off = int((h["selected"] & ~np.isfinite(h["target_root"]).all(1)).sum())
            out += [f"- 放置位置：同一檔案的 `target_root` (N, 3) = 每根標示髮絲的髮根應落在的頭皮位置；沒標示的為 NaN" + (f"，另有 {off} 根標示的會落在頭皮外（也是 NaN），請略過" if off else "")
                    + ("。搬移後髮絲方向" + ("隨頭皮的法向與旋轉一起轉" if h.get("orient") == "scalp" else "維持原本的方向（例如辮子仍往下垂）"))]
        out += [f"- 參考照片：{p('photo_%s.png' % h['name'])}"]
        if h.get("marked"):
            out += [f"- 標示區域（紅 = 標示的頭髮，綠 = 其他頭髮）：{p('marked_%s.png' % h['name'])}"]
        out += [f"- 3D 四個方向的預覽（上排原樣，下排紅 = `selected`）：{p('views_%s.png' % h['name'])}", ""]
    uv = all(h["hair"].root_uv is not None for h in hairs)
    P = base["hair"].positions.shape[1]
    out += ["### 頭部", "", f"- 頭與肩膀網格：{p('head.obj')}", f"- 頭皮網格（髮根所在的面）：{p('scalp.obj')}", "",
            "### 資料格式", "",
            "- `.npz` 用 `numpy.load` 讀取。`positions` (N, P, 3) float32：N 根髮絲，每根 P 個點，第 0 點是髮根、最後一點是髮尾。",
            "- `selected` (N,) bool：標示的髮絲。照片上的紅色只是示意，以這個陣列為準（照片看不到的背面也可能有）。"]
    if uv:
        out += ["- `root_uv` (N, 2)：髮根在頭皮貼圖上的座標 (row, col)，範圍 0–1。各髮型共用同一張頭皮貼圖。"]
    out += ["- 座標單位是公尺：+x = 正面看時畫面的右邊，+y = 上，+z = 臉朝的方向。所有髮絲與網格都在同一個座標系、同一顆頭上，不用再對齊。", "",
            "## 要求", "",
            f"1. {b} 沒有標示的部分維持原本的造型、長度與捲度；為了接合自然，可以調整接縫附近的髮絲。",
            f"2. 取自 {names} 的頭髮保有原本的特徵：長度、捲度、走向、分線、編髮或綁髮的結構。",
            "3. 接縫兩側的髮流、長度、髮量要連續，不能有明顯的斷線、露出頭皮的空洞或重疊成兩層。",
            "4. 髮根都在頭皮上；髮絲不可穿進頭或臉，也不要有突然的折角、飛出的髮絲。",
            "5. 髮絲密度與輸入相近，不要為了省事大量減少髮絲。", "",
            "## 限制", "",
            f"- 只使用 `{od}` 裡的檔案；不要讀取或參考這個資料夾以外的專案程式碼與既有結果。",
            "- 不要修改輸入檔。所有輸出（包括你寫的程式）都放在 `output` 資料夾。", "",
            "## 輸出", "",
            f"1. {p('output', OUT_NAME)}：新髮型，用 `numpy.savez` 儲存：",
            f"   - `positions` (M, {P}, 3) float32：座標系、單位、點的順序與輸入相同",
            *(["   - `root_uv` (M, 2) float32：髮根的頭皮貼圖座標，格式與輸入相同"] if uv else []),
            f"   - `source` (M,) int8：每根髮絲的來源，" + "、".join(f"{i} = {h['name']}" for i, h in enumerate([*don, base] if page == "drag" else hairs)),
            f"2. {p('output', 'preview.png')}：新髮型的正面、左側、右側、背面預覽（畫在頭上，要看得出髮流與接縫）",
            f"3. {p('output', 'method.md')}：簡短說明用了什麼方法、已知的缺點", "",
            "## 完成前的檢查", "",
            "- 重新讀取輸出檔，確認形狀、型別正確，沒有 NaN 或 Inf。",
            "- 量測髮根到頭皮的距離、穿進頭部的髮絲數量，以及接縫兩側髮絲的方向差；把數字寫進 `method.md`。",
            "- 打開 `preview.png` 和輸入的預覽比較，接縫或原本的特徵不理想就修正後再輸出。", ""]
    return "\n".join(out)
