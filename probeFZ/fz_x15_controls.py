"""FZ X15 (2026-11-01): two error-model controls for Table 5 (ablation), after the review
KPNet_method_differentiation_review_20261101.md.  Same mean x0, measurements, solver and projection as fz_x13 (fz_x10
seeds: 9500 for pan / rgbG, 9000 for three cameras; 40 dB x 3 seeds); KAIST is evaluation only.
  SE   global full error covariance: Sigma_e = pooled second moment of e = x* - x0 over the 37 calibration crops
       (no parameter); the same 28 x 28 matrix at every pixel.
  DS   per-voxel variances D (ours) with the band correlation of the scene instead of the error template:
       K = (1-a) Corr(x0) + a I, Corr over the pixels of the image being reconstructed; a chosen on the calibration
       crops by the Gaussian likelihood of e (grid ai_calib.ALPHAS).
  SS   scene-statistics surrogate: M = c D_s^1/2 ((1-a) Corr(x0) + a I) D_s^1/2, D_s the band variances of x0 over the
       pixels of the image; c (closed-form ML) and a chosen jointly on the calibration crops.
  A, B, AT, C rerun as a check against Table 5.
Run (LRDUN root): python ../experiments/probeFZ/fz_x15_controls.py <B> -> results/FZ/x15_<B>.json"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
from fz_common import dev, LOG, NC  # noqa: E402
from ai_calib import ALPHAS, shrink, nll_joint  # noqa: E402

base = sys.argv[1]
t0 = time.time()
cal = Z.calibrate(base, log=lambda *a: None)
GT = torch.load("../results/AI/gt.pt", weights_only=False)
Dd = torch.load(f"../results/AL/dump_{base}.pt", weights_only=False)["dev"]
Xd, X0d, XPd = GT["dev"].float().clamp(0, 1), Dd["x0"].float(), Dd["xp"].float()
_, vBd = Z.variances(cal, Xd, X0d, XPd)
Ed = (Xd - X0d)                                                      # [37,28,H,W] cpu


def scene_stats(x0):
    """x0 [28,H,W] -> band variances [28], correlation [28,28] over the pixels (centred)."""
    z = x0.reshape(NC, -1).double()
    z = z - z.mean(1, keepdim=True)
    C = z @ z.t() / z.shape[1]
    s = C.diagonal().clamp_min(1e-12).sqrt()
    return C.diagonal().clamp_min(1e-12), C / s[:, None] / s[None, :]


# ---- SE: pooled second moment of the calibration errors
E = Ed.permute(1, 0, 2, 3).reshape(NC, -1).double().to(dev)
SE = E @ E.t() / E.shape[1]
se_v = SE.diagonal()
se_K = (SE / se_v.sqrt()[:, None] / se_v.sqrt()[None, :]).float()
del E

# ---- DS and SS parameters on the calibration crops
stats_d = [scene_stats(X0d[j].to(dev)) for j in range(len(X0d))]
nll_ds = {}
for a in ALPHAS:
    tot = 0.0
    for j in range(len(X0d)):
        tot += float(nll_joint(Ed[j:j + 1].to(dev), vBd[j:j + 1].to(dev), shrink(stats_d[j][1].float(), a))[0])
    nll_ds[a] = tot
a_ds = min(ALPHAS, key=lambda a: nll_ds[a])
nll_ss, c_ss = {}, {}
for a in ALPHAS:
    q, n = 0.0, 0
    for j in range(len(X0d)):          # ML scale: c = mean of e^T Sigma^-1 e / NC with Sigma = D_s^1/2 K D_s^1/2
        vs, Cs = stats_d[j]
        K = shrink(Cs.float(), a).double()
        z = (Ed[j].to(dev).reshape(NC, -1).double() / vs.sqrt()[:, None])
        q += float((z * torch.linalg.solve(K, z)).sum())
        n += z.numel()
    c = q / n
    tot = 0.0
    for j in range(len(X0d)):
        vs, Cs = stats_d[j]
        v = (c * vs).float()[None, :, None, None].expand(1, NC, *Ed.shape[-2:])
        tot += float(nll_joint(Ed[j:j + 1].to(dev), v, shrink(Cs.float(), a))[0])
    nll_ss[a], c_ss[a] = tot, c
a_ss = min(ALPHAS, key=lambda a: nll_ss[a])
LOG(base, "alpha DS", a_ds, "alpha SS", a_ss, "c SS", round(c_ss[a_ss], 4))

X, X0, XP, _ = Z.load_set(base, "kaist")
vA, vB = Z.variances(cal, X, X0, XP)
CAMS = {"pan": ["pan"], "rgbG": ["rgbG"], "three": ["rgbN", "ms6", "pan"]}
res = dict(base=base, alpha_DS=a_ds, alpha_SS=a_ss, c_SS=c_ss[a_ss], nll_DS={str(k): v for k, v in nll_ds.items()},
           nll_SS={str(k): v for k, v in nll_ss.items()})
with torch.no_grad():
    for cname, parts in CAMS.items():
        rows = {t: [] for t in ("A", "B", "AT", "C", "SE", "DS", "SS")}
        for s in range(3):
            for j in range(len(X)):
                xs, x0 = X[j:j + 1].to(dev), X0[j:j + 1].to(dev)
                y = Z.Phi(xs, Z.M4)
                G, g, R = Z.cameras(parts, xs, f"40dB/s{s}", 9000 if cname == "three" else 9500, j)
                vs, Cs = scene_stats(X0[j].to(dev))
                H, W = x0.shape[-2:]
                M = {"A": (vA[j:j + 1].to(dev), None), "B": (vB[j:j + 1].to(dev), None),
                     "AT": (vA[j:j + 1].to(dev), cal["KA"]), "C": (vB[j:j + 1].to(dev), cal["KC"]),
                     "SE": (se_v.float()[None, :, None, None].expand(1, NC, H, W).contiguous(), se_K),
                     "DS": (vB[j:j + 1].to(dev), shrink(Cs.float(), a_ds)),
                     "SS": ((c_ss[a_ss] * vs).float()[None, :, None, None].expand(1, NC, H, W).contiguous(),
                            shrink(Cs.float(), a_ss))}
                for t, (v, K) in M.items():
                    rows[t].append(Z.met(Z.reproj(Z.fuse(x0, v, K, G, g, R), y), xs))
        res[cname] = {t: float(np.mean(v)) for t, v in rows.items()}
        res[cname + "_per_scene"] = {t: np.mean(np.array(v).reshape(3, -1), 0).round(3).tolist() for t, v in rows.items()}
        LOG(base, cname, {t: round(v, 3) for t, v in res[cname].items()})
        json.dump(res, open(f"{Z.OUT}/x15_{base}.json", "w"), indent=1)
LOG("DONE", f"{time.time() - t0:.0f}s")
