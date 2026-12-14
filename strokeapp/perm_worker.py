"""Perm worker process (started by strokeapp.perm, never imported by the app): projects a hairstyle into Perm's
parameter space and decodes it, the way Perm's paper fits a hairstyle (../perm/src/preprocess.py texture +
../perm/src/projector.py).

Runs in its own process because Perm's top-level packages (hair, models, utils, training, ...) would clash with the app's
PYTHONPATH; only ../perm/src is put on sys.path. Perm itself is imported, not modified. Differences from its scripts,
for this environment only: the custom CUDA ops use their reference implementations (they need ninja / an old torch),
`requests` (only for URL downloads) is stubbed, the ray casting onto the head mesh is done in torch (trimesh's needs
rtree), the texel -> strand nearest search uses torch instead of torch_cluster.

Protocol: one JSON request per stdin line {"in": npz, "out": npz, ...options}; the npz `positions` (N, 100, 3) are
strands in Perm's head coordinates (root first). Replies are JSON lines on stdout: {"ready": true} once the model is
loaded, {"stage", "step", "of"} while working, then {"done": true, "info": {...}} or {"error": "..."}.

Steps (options in brackets):
1. strands -> 256 x 256 texture of 64 PCA strand coefficients (Perm's strand codec): each texel starts as the
   coefficients of the strand with the nearest root in the scalp uv (texels farther than 0.01: a strand of zero length), then the texture
   is optimized [fit_iters] so the strands sampled from it (nearest, at the real roots) match: position L1 + direction
   + curvature (StrandGeometricLoss), as preprocess.fit_neural_textures.
2. projection (projector.py): theta (guide StyleGAN2 W+) alone from its mean [warmup] steps, then theta and beta (residual
   VAE W+) together [steps]; loss = strand geometric loss at [opt_strands] roots (a random set, fixed for the run) + L1 to the fitted texture;
   Adam, lr [lr] with projector.py's ramp up / cosine ramp down and decaying W noise.
3. decode: Perm(roots = all the input roots, theta, beta) -> strands (N, 100, 3).
"""
import json
import os
import sys
import time
import types

PERM = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "perm")
SCALP_BOUNDS = [0.1870, 0.8018, 0.4011, 0.8047]          # projector.py's default
DIST_THRESHOLD = 0.01                                    # preprocess.py


_OUT = sys.stdout              # the protocol channel; everything else printed (Perm's loading messages) goes to stderr
sys.stdout = sys.stderr


def say(**k):
    _OUT.write(json.dumps(k) + "\n")
    _OUT.flush()


def setup():
    sys.path.insert(0, os.path.join(PERM, "src"))
    sys.modules.setdefault("requests", types.ModuleType("requests"))
    import torch
    from torch_utils.ops import bias_act, filtered_lrelu, upfirdn2d
    for m in (bias_act, upfirdn2d, filtered_lrelu):
        m._init = lambda: False                          # -> reference (pure torch) implementations
    from hair import hair_roots

    orig = hair_roots.HairRoots.spherical_to_cartesian

    def s2c(self, x):
        if x.shape[-1] == 3:
            return orig(self, x)
        return ray_head(self, x)
    hair_roots.HairRoots.spherical_to_cartesian = s2c
    return torch


def ray_head(roots, x):
    """HairRoots.spherical_to_cartesian for (..., 2) uv: the first hit of the ray from the head's centroid (Moller-Trumbore
    in torch, as trimesh's intersects_location with multiple_hits = False)"""
    import numpy as np
    import torch
    uv = x[..., :2].double() * np.pi
    cu, cv = 1.0 / torch.tan(uv[..., 0]), 1.0 / torch.tan(uv[..., 1])
    h = 2 / (cu ** 2 + cv ** 2 + 1)
    d = torch.stack([h * cu, h - 1, h * cv], -1).reshape(-1, 3)
    dev = d.device if d.is_cuda else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = d.to(dev)
    tri = torch.as_tensor(np.array(roots.head.triangles), dtype=torch.float64, device=dev)     # (F, 3, 3)
    o = torch.as_tensor(roots.centroid.cpu().numpy(), dtype=torch.float64, device=dev)
    v0, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    s = o[None] - v0                                                                             # (F, 3)
    q = torch.cross(s, e1, dim=-1)
    best = torch.full((len(d),), float("inf"), dtype=torch.float64, device=dev)
    for i in range(0, len(d), 512):
        D = d[i:i + 512]                                                                         # (R, 3)
        p = torch.cross(D[:, None].expand(-1, len(e2), -1), e2[None].expand(len(D), -1, -1), dim=-1)
        det = (p * e1[None]).sum(-1)
        inv = 1.0 / torch.where(det.abs() < 1e-12, torch.full_like(det, 1e-12), det)
        a = (p * s[None]).sum(-1) * inv
        b = (D[:, None] * q[None]).sum(-1) * inv
        t = (q[None] * e2[None]).sum(-1) * inv
        ok = (det.abs() >= 1e-12) & (a >= 0) & (b >= 0) & (a + b <= 1) & (t > 1e-9)
        best[i:i + 512] = torch.where(ok, t, torch.full_like(t, float("inf"))).min(1).values
    miss = ~torch.isfinite(best)
    if miss.any():                                   # outside the mesh (should not happen inside the scalp bounds)
        best[miss] = best[~miss].median()
    xyz = o[None] + d * best[:, None]
    return xyz.float().reshape(*x.shape[:-1], 3).to(x.device)


def load(torch):
    from hair.hair_models import Perm
    m = Perm(model_path=os.path.join(PERM, "hair_models", "perm_v1.0"), head_mesh=os.path.join(PERM, "data", "head.obj"),
             scalp_bounds=SCALP_BOUNDS)
    return m.eval().requires_grad_(False).to("cuda")


def lr_at(t, lr0, rampdown=0.25, rampup=0.05):
    import numpy as np
    r = min(1.0, (1.0 - t) / rampdown)
    r = 0.5 - 0.5 * np.cos(r * np.pi)
    return lr0 * r * min(1.0, t / rampup)


def job(torch, model, req):
    import numpy as np
    import torch.nn.functional as F
    from hair import Strands
    from hair.loss import StrandGeometricLoss
    from utils.blend_shape import sample

    dev = model.device
    g = torch.Generator(device="cpu").manual_seed(int(req.get("seed", 0)))
    torch.manual_seed(int(req.get("seed", 0)))
    X = torch.as_tensor(np.load(req["in"])["positions"], dtype=torch.float32, device=dev)        # (N, 100, 3)
    N = len(X)
    roots = X[:, 0].contiguous()
    rel = X[:, 1:] - roots[:, None]                                                              # (N, 99, 3)
    hr = model.hair_roots
    coords = hr.rescale(hr.cartesian_to_spherical(roots)[..., :2])                               # (N, 2) in [0, 1]
    codec = model.G_res.strand_codec
    crit = StrandGeometricLoss()
    info = {}

    # 1. strands -> fitted texture (preprocess.fit_neural_textures)
    R = model.G_res.img_resolution
    u, v = torch.meshgrid(torch.linspace(0, 1, R, device=dev), torch.linspace(0, 1, R, device=dev), indexing="ij")
    uv = torch.stack([u, v], -1).reshape(-1, 2)                                                  # (W x H, 2)
    idx = torch.empty(len(uv), dtype=torch.long, device=dev)
    dist = torch.empty(len(uv), device=dev)
    ch = max(64, int(5e7) // N)                          # texels per chunk (cdist chunk <= 200 MB)
    for i in range(0, len(uv), ch):
        dist[i:i + ch], idx[i:i + ch] = torch.cdist(uv[i:i + ch], coords).min(1)
    mask = dist <= DIST_THRESHOLD
    with torch.no_grad():
        bald = codec.encode(torch.zeros_like(rel[:1]))       # decodes to a strand of zero length (0 would be the mean strand)
        init = torch.where(mask[:, None], codec.encode(rel[idx]), bald)
    tex = init.reshape(1, R, R, -1).permute(0, 3, 2, 1).contiguous()                             # (1, C, H, W)
    tex = torch.nn.Parameter(tex)
    opt = torch.optim.Adam([tex], lr=float(req.get("fit_lr", 0.001)))
    gt = Strands(position=F.pad(rel, (0, 0, 1, 0)))
    it = int(req.get("fit_iters", 300))
    say(stage="perm_fit", step=0, of=it)
    for i in range(it):
        opt.zero_grad(set_to_none=True)
        pos = F.pad(codec.decode(sample(coords[None], tex, "nearest")[0]), (0, 0, 1, 0))
        ls = crit(Strands(position=pos), gt)
        sum(ls.values()).backward()
        opt.step()
        if i % 25 == 0 or i == it - 1:
            say(stage="perm_fit", step=i + 1, of=it)
    target = tex.detach()
    with torch.no_grad():
        pos = F.pad(codec.decode(sample(coords[None], target, "nearest")[0]), (0, 0, 1, 0))
        info["fit_pos_err_cm"] = float(torch.norm(pos - gt.position, dim=-1).mean())

    # 2. projection (projector.project_theta, then projector.project)
    M = min(int(req.get("opt_strands", 10000)), N)
    sel = torch.randperm(N, generator=g)[:M].to(dev)
    r_opt, c_opt = roots[sel][None], coords[sel][None]
    tgt = model.G_res.sample(target, c_opt, mode="nearest")
    tgt.position = tgt.position + r_opt.unsqueeze(2)
    theta = model.theta_avg().detach().clone()
    beta = model.beta_avg().detach().clone()
    lr0, noise0 = float(req.get("lr", 0.1)), float(req.get("noise", 0.05))
    for phase, n, params in (("perm_warm", int(req.get("warmup", 200)), "t"), ("perm_proj", int(req.get("steps", 800)), "tb")):
        if n <= 0:
            continue
        th = theta.clone().requires_grad_(True)
        be = beta.clone().requires_grad_("b" in params)
        opt = torch.optim.Adam([th, be] if "b" in params else [th], betas=(0.9, 0.999), lr=lr0)
        say(stage=phase, step=0, of=n)
        for step in range(n):
            t = step / n
            ns = noise0 * max(0.0, 1.0 - t / 0.75) ** 2
            for pg in opt.param_groups:
                pg["lr"] = lr_at(t, lr0)
            tt = th + torch.randn_like(th) * ns
            bb = be + torch.randn_like(be) * ns if "b" in params else be
            out = model(roots=r_opt, theta=tt, beta=bb)
            ls = crit(out["strands"], tgt)
            loss = ls["pos"] + ls["rot"] + ls["cur"] + F.l1_loss(target, out["image"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if step % 10 == 0 or step == n - 1:
                say(stage=phase, step=step + 1, of=n, loss=round(float(loss), 4))
        theta, beta = th.detach(), be.detach()
    info["loss"] = float(loss) if (int(req.get("warmup", 200)) + int(req.get("steps", 800))) > 0 else None

    # 3. decode at every input root
    say(stage="perm_dec", step=0, of=1)
    with torch.no_grad():
        out = model(roots=roots[None], theta=theta, beta=beta)
        P = out["strands"].position[0]
        info["proj_pos_err_cm"] = float(torch.norm(P - (gt.position + roots[:, None]), dim=-1).mean())
    np.savez(req["out"], positions=P.cpu().numpy().astype(np.float32), theta=theta[0].cpu().numpy(),
             beta=beta[0].cpu().numpy())
    say(stage="perm_dec", step=1, of=1)
    return info


def main():
    torch = setup()
    t = time.time()
    model = load(torch)
    say(ready=True, s=round(time.time() - t, 1))
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            t = time.time()
            info = job(torch, model, req)
            info["s"] = round(time.time() - t, 1)
            say(done=True, info=info)
        except Exception as e:                       # noqa: BLE001 (reported to the app)
            import traceback
            traceback.print_exc(file=sys.stderr)
            say(error=f"{type(e).__name__}: {e}")
        finally:
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
