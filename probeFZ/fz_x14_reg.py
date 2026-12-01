"""FZ X14 (2026-10-28): side-camera misregistration.  The side image is formed from a warped
scene, g = G warp(x*) (+ noise), while every method assumes registration.
Warps (KAIST, per scene j): translation by d pixels in a direction drawn once per scene (seed 9900 + j), d in
{0, 0.25, 0.5, 1, 2}; rotation about the image centre by 0.5 and 1 degree; bilinear, reflection padding; d = 0 is
the unwarped image (no resampling), so it reproduces X13 exactly (built-in check).
Cameras pan, rgbG, rgbN+ms6+pan with the X13 seeds (9500 / 9000); 40 dB x 3 seeds and clean (60 dB floor).
Models (all + CASSI projection): A, B, AT, C as fz_common, and C_reg = C with a registration term in the camera
noise, R_p += (s^2 / 2) |grad g_p|^2, from the observed side image only, s = 1 pixel fixed for every warp level.
AT at d = 0 fills the ablation cell (isotropic + template, RGB).
Run (LRDUN root): python ../experiments/probeFZ/fz_x14_reg.py <B> -> results/FZ/x14_<B>.json"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
from fz_common import dev, LOG  # noqa: E402
from fz_x14_reg_warps import WARPS, warp  # noqa: E402

base = sys.argv[1]
S_REG = 1.0
CAMS = {"pan": (["pan"], 9500), "rgbG": (["rgbG"], 9500), "three": (["rgbN", "ms6", "pan"], 9000)}
NOISES = ["40dB/s0", "40dB/s1", "40dB/s2", "clean"]


def fuse_pp(x0, d, K, G, g, Rpix):
    """fz_common.fuse with a per-pixel diagonal camera noise Rpix [n,h,w,k]."""
    sd = d.sqrt()
    U = sd[:, None] * G[None, :, :, None, None]
    KU = torch.einsum("cd,nkdhw->nkchw", K, U) if K is not None else U
    S = torch.einsum("nkchw,njchw->nhwkj", U, KU).double()
    jit = 1e-9 * S.diagonal(dim1=-2, dim2=-1).mean(-1)
    S = S + torch.diag_embed(Rpix.double() + jit[..., None])
    r = (g - torch.einsum("kc,nchw->nkhw", G, x0)).permute(0, 2, 3, 1)[..., None].double()
    z = torch.linalg.solve(S, r)[..., 0].float()
    return x0 + torch.einsum("nkchw,nhwk->nchw", sd[:, None] * KU, z)


def reg_noise(g, R):
    gy, gx = torch.gradient(g, dim=(-2, -1))
    Rv = torch.as_tensor(R, device=dev, dtype=torch.float32)[None, :, None, None]
    return (Rv + 0.5 * S_REG ** 2 * (gx ** 2 + gy ** 2)).permute(0, 2, 3, 1)


t0 = time.time()
cal = Z.calibrate(base, log=lambda *a: None)
X, X0, XP, _ = Z.load_set(base, "kaist")
vA, vB = Z.variances(cal, X, X0, XP)
MODELS = {"A": (vA, None), "B": (vB, None), "AT": (vA, cal["KA"]), "C": (vB, cal["KC"])}
res = dict(base=base, s_reg=S_REG)
with torch.no_grad():
    for wname, d, rot in WARPS:
        for cname, (parts, sb) in CAMS.items():
            for noise in NOISES:
                rows = {t: [] for t in list(MODELS) + ["C_reg"]}
                for j in range(len(X)):
                    xs, x0 = X[j:j + 1].to(dev), X0[j:j + 1].to(dev)
                    y = Z.Phi(xs, Z.M4)
                    G, g, R = Z.cameras(parts, warp(xs, d, rot, j), noise, sb, j)
                    for t, (v, K) in MODELS.items():
                        rows[t].append(Z.met(Z.reproj(Z.fuse(x0, v[j:j + 1].to(dev), K, G, g, R), y), xs))
                    rows["C_reg"].append(Z.met(Z.reproj(fuse_pp(x0, vB[j:j + 1].to(dev), cal["KC"], G, g,
                                                                 reg_noise(g, R)), y), xs))
                res[f"{wname}/{cname}/{noise}"] = rows
                LOG(base, wname, cname, noise, {t: round(float(np.mean(v)), 3) for t, v in rows.items()})
        json.dump(res, open(f"{Z.OUT}/x14_{base}.json", "w"), indent=1)
json.dump(res, open(f"{Z.OUT}/x14_{base}.json", "w"), indent=1)
LOG("DONE", f"{time.time() - t0:.0f}s")
