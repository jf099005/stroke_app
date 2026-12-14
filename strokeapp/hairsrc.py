"""Hair sources: pick a specific hair model (strand file) + the image it goes with, in the model's input space.

A spec is one of
    sample:<id>             a dataset sample's GT hair (+ its mono crop, GT labels and GT dyed render as reference)
    <dir>                   a DiffLocks output folder (strands.npz + crop.json), e.g. ../stroke_highlight/data/difflocks_mono/<key>,
                            ../highlighting/reconstruction/data/difflocks/{real,synth}/<name>
    <file>.npz / .npy       any strand file with `positions` (S, P, 3) in DiffLocks / dataset_raw meters; the image
                            comes from crop.json next to it, or from `image=` (a photo: face landmarks -> crop +
                            alignment, as for real photos)

Synthetic images use the fixed synthetic crop; when stroke_highlight has the MONO crop of the same sample (../stroke_highlight/data/cache)
it is used instead of the folder's source render (recon's DiffLocks folders were reconstructed from the dyed render).

    h = load("../stroke_highlight/data/difflocks_mono/dense__rlift_450__case_00053")
    h.img (512, 512, 3) uint8, h.positions (S, P, 3), h.align (2x3 or None), h.labels / h.ref (None if unknown)
"""
from __future__ import annotations

import dataclasses
import glob
import json
import os

import numpy as np
from PIL import Image

import recon
from recon import crop, data_index as di, infer as rinf
from stroke import common as C

APP_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

DATASET = os.path.join(os.path.dirname(os.path.dirname(APP_DATA)), "DiffLocks_Dataset", "difflocks_dataset")
RECON_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(recon.__file__))), "data")
ROOTS = {                                         # discover(): folders scanned for strand files (label -> path)
    "difflocks_mono": os.path.join(C.DATA, "difflocks_mono"),
    "recon real": os.path.join(RECON_DATA, "difflocks", "real"),
    "recon synth": os.path.join(RECON_DATA, "difflocks", "synth"),
    "haircs special": os.path.join(APP_DATA, "haircs_special"),  # HairCS braid / ponytail / bun (prep_haircs.py)
    "haircs regular": os.path.join(APP_DATA, "haircs_regular"),  # HairCS loose hair: short / bob / shoulder / long (same)
    "user": os.path.join(APP_DATA, "hairs"),       # drop your own strand files / DiffLocks folders here
}


@dataclasses.dataclass
class Hair:
    spec: str
    name: str
    img: np.ndarray                  # (512, 512, 3) uint8 crop the model sees (and the user draws on)
    positions: np.ndarray            # (S, P, 3) float32
    align: np.ndarray | None = None  # 2x3 synthetic crop01 -> this image's crop01 (real photos)
    labels: np.ndarray | None = None  # (S,) bool GT labels when known
    ref: np.ndarray | None = None    # (512, 512, 3) GT dyed crop when known
    row: dict | None = None          # dataset row when the hair / image is a dataset sample
    info: dict = dataclasses.field(default_factory=dict)
    root_uv: np.ndarray | None = None  # (S, 2) root in the 256 scalp-texture layout ((row, col) / 256), for fusion


def _png(p):
    return np.asarray(Image.open(p).convert("RGB"))


def _mono_of(key):
    """this project's mono crop + GT dyed crop for a sample key (render dir name), or (None, None)"""
    p = os.path.join(C.CACHE, key + ".png")
    if not os.path.exists(p):
        return None, None
    d = p.replace(".png", "_dyed.png")
    return _png(p), (_png(d) if os.path.exists(d) else None)


def _positions(path):
    if path.endswith(".npy"):
        return np.load(path).astype(np.float32)
    z = np.load(path)
    for k in ("positions", "strands", "points"):
        if k in z:
            return z[k].astype(np.float32)
    raise KeyError(f"{path}: no 'positions' array (keys {list(z.keys())})")


def _photo(image):
    """photo path -> (512 crop, alignment) through face landmarks (as recon.infer.load_real)"""
    src = _png(image)
    lm = crop.landmarks(src)
    if lm is None:
        raise RuntimeError(f"no face found in {image}")
    box = crop.crop_box(lm)
    return crop.apply(src, box, 512), crop.real_alignment(lm, box)


def _root_uv(path):
    """a strand file's root_uv (DiffLocks layout = scalp texture (row, col) / 256), or None"""
    if path.endswith(".npz"):
        z = np.load(path)
        if "root_uv" in z:
            return z["root_uv"].astype(np.float32)
    return None


def _sample_root_uv(row, root_uv):
    """dataset mesh UV (u, v) -> scalp texture layout, as the fusion benchmark does (mirrored hairstyles flip u)"""
    meta = os.path.join(DATASET, "generated_hairstyles", row["hairstyle"], "metadata.json")
    mirror = bool(json.load(open(meta)).get("mirror_hair", False)) if os.path.exists(meta) else False
    uv = np.asarray(root_uv, np.float32)
    u = 1.0 - uv[:, 0] if mirror else uv[:, 0]
    return np.stack([1.0 - uv[:, 1], u], 1).astype(np.float32)


def _row_by_id(sid):
    for r in C.rows():
        if r["id"] == sid:
            return r
    raise KeyError(f"unknown sample id {sid}")


def load(spec, image=None):
    spec = spec.strip()
    if spec.startswith("sample:"):
        row = _row_by_id(spec[len("sample:"):])
        h = di.load_hair(row)
        img, ref = _mono_of(C.key(row))
        if img is None:
            raise FileNotFoundError(f"no mono crop for {row['id']} (run `bash run.sh prep`)")
        return Hair(spec, row["id"] + " (GT hair)", img, h["positions"].astype(np.float32), None,
                    np.asarray(h["labels"], bool), ref, row, dict(kind="sample", style=row["style"]),
                    _sample_root_uv(row, h["root_uv"]))
    path = os.path.abspath(os.path.expanduser(spec))
    folder, f = (path, os.path.join(path, "strands.npz")) if os.path.isdir(path) else (os.path.dirname(path), path)
    if not os.path.exists(f):
        raise FileNotFoundError(f)
    P = _positions(f)
    ruv = _root_uv(f)
    name = os.path.basename(folder) if os.path.isdir(path) else os.path.relpath(f, os.path.dirname(folder))
    cj = os.path.join(folder, "crop.json")
    info = dict(kind="file", file=f, n_strands=int(len(P)))
    if image:
        img, align = _photo(image)
        info["image"] = image
        return Hair(spec, name, img, P, align, info=info, root_uv=ruv)
    if not os.path.exists(cj):
        raise FileNotFoundError(f"{folder}: no crop.json; give the photo this hair belongs to (image=...)")
    c = json.load(open(cj))
    if not c.get("synthetic"):
        img, _, align = rinf.load_real(folder)
        info["image"] = c["source"]
        return Hair(spec, name, img, P, align, info=info, root_uv=ruv)
    # source = <...>/renders[_<variant>]/<key>/front.png; variant renders (not our mono ones) prefix the key
    key = os.path.basename(os.path.dirname(c["source"]))
    parent = os.path.basename(os.path.dirname(os.path.dirname(c["source"])))
    if parent.startswith("renders_") and parent != "renders_mono":
        key = parent[len("renders_"):] + "__" + key
    img, ref = _mono_of(key)
    info["image"] = "mono cache " + key if img is not None else c["source"]
    if img is None:
        img = crop.apply(_png(c["source"]), crop.synth_box(), 512)
    return Hair(spec, name, img, P, None, None, ref, info=info, root_uv=ruv)


def discover():
    """-> [dict(spec, group, name)]: strand folders / files under ROOTS"""
    out = []
    for group, root in ROOTS.items():
        if not os.path.isdir(root):
            continue
        for f in sorted(glob.glob(os.path.join(root, "**", "*.np[yz]"), recursive=True)):
            if os.path.basename(f) in ("scalp_texture.npz",):
                continue
            d = os.path.dirname(f)
            spec = d if os.path.basename(f) == "strands.npz" else f
            out.append(dict(spec=spec, group=group, name=os.path.relpath(spec, root)))
    return out


def samples(split="test"):
    """sample ids with a mono crop (for sample:<id>)"""
    return [r["id"] for r in C.rows(split) if os.path.exists(C.cache_path(r, "png"))]


IMAGE_EXT = (".png", ".jpg", ".jpeg", ".webp", ".bmp")


def browse(root=None, rel="", kind="hair"):
    """file picker listing, confined to ROOTS (no other folder can be listed).
    root = a ROOTS label (None -> the list of roots); rel = sub-folder of it; kind = hair (strand folders / files)
    or image (photos). -> dict(roots, root, rel, parent, entries=[dict(name, type: dir | hair | image, spec)])"""
    roots = [dict(label=k, path=v) for k, v in ROOTS.items() if os.path.isdir(v)]
    if not root:
        return dict(roots=roots, root=None, rel="", parent=None, entries=[])
    if root not in ROOTS:
        raise ValueError(f"unknown root {root!r}")
    base = os.path.realpath(ROOTS[root])
    d = os.path.realpath(os.path.join(base, rel or ""))
    if d != base and not d.startswith(base + os.sep):
        raise ValueError("outside the allowed folders")
    if not os.path.isdir(d):
        raise FileNotFoundError(d)
    dirs, files = [], []
    for n in sorted(os.listdir(d)):
        if n.startswith("."):
            continue
        p = os.path.join(d, n)
        if os.path.isdir(p):
            if kind == "hair" and os.path.exists(os.path.join(p, "strands.npz")):
                dirs.append(dict(name=n, type="hair", spec=p))      # a DiffLocks folder = one hair (not entered)
            else:
                dirs.append(dict(name=n, type="dir", spec=None))
        elif kind == "hair" and n.endswith((".npz", ".npy")) and n not in ("scalp_texture.npz",):
            files.append(dict(name=n, type="hair", spec=p))
        elif kind == "image" and n.lower().endswith(IMAGE_EXT):
            files.append(dict(name=n, type="image", spec=p))
    r = os.path.relpath(d, base)
    r = "" if r == "." else r
    return dict(roots=roots, root=root, rel=r, path=d, parent=(os.path.dirname(r) if r else None),
                entries=dirs + files)
