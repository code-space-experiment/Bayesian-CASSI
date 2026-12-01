"""E2 (): calibration quality vs fusion error on real reconstruction errors.
Per backbone: existing calibration (Z.calibrate, unchanged), models A (vA, I), B (vB, I), AT (vA, KA), C (vB, KC).
KAIST 10 scenes x {pan, rgbG, three} x {40dB, 20dB} x seeds s0-s2; Harvard 34 first crops x 40dB/s0 (sb + 500), as X27.
Saves held-out joint NLL (nats/band), lambda_max(M_p) quantiles, pre-projection MSE, final MSE/PSNR, and the projected
backbone b.  Run (LRDUN root on 66): python ../experiments/probeFZ/fz_e2_calfuse.py <B> -> results/FZ/e2_<B>.json"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
import ai_calib as AIc  # noqa: E402
from fz_common import dev, LOG  # noqa: E402

base = sys.argv[1]
CAMS = {"pan": (["pan"], 9500), "rgbG": (["rgbG"], 9500), "three": (["rgbN", "ms6", "pan"], 9000)}
KAIST_NOISE = [f"{s}dB/s{i}" for s in (40, 20) for i in range(3)]


def mse(a, b):
    return float(((a.double() - b.double()) ** 2).mean())


@torch.no_grad()
def lam_stats(v, K):
    """lambda_max of M_p = D^1/2 K D^1/2 per pixel; returns array of per-pixel values (float64, cpu)."""
    sd = v[0].double().permute(1, 2, 0).reshape(-1, Z.NC).sqrt()
    Kd = (K.double() if K is not None else torch.eye(Z.NC, device=dev, dtype=torch.float64))
    out = []
    for s in range(0, len(sd), 8192):
        M = sd[s:s + 8192, :, None] * Kd[None] * sd[s:s + 8192, None, :]
        out.append(torch.linalg.eigvalsh(M)[:, -1].cpu())
    return torch.cat(out).numpy()


def models(vA, vB, cal):
    return {"A": (vA, None), "B": (vB, None), "AT": (vA, cal["KA"]), "C": (vB, cal["KC"])}


@torch.no_grad()
def scene_static(xs, x0, vA, vB, cal):
    e = xs - x0
    I = torch.eye(Z.NC, device=dev)
    out = {}
    lam_all = {}
    for k, (v, K) in models(vA, vB, cal).items():
        out[f"nll_{k}"] = float(AIc.nll_joint(e, v, K if K is not None else I)[0])
        lam = lam_stats(v, K)
        lam_all[k] = lam
        out[f"lam50_{k}"], out[f"lam99_{k}"], out[f"lammax_{k}"] = (float(np.quantile(lam, .5)),
                                                                     float(np.quantile(lam, .99)), float(lam.max()))
    return out


@torch.no_grad()
def one(xs, x0, vA, vB, cal, parts, noise, sb, j):
    y = Z.Phi(xs, Z.M4)
    G, g, R = Z.cameras(parts, xs, noise, sb, j)
    b = Z.reproj(x0, y)
    out = dict(mse_x0=mse(x0, xs), mse_b=mse(b, xs), psnr_b=Z.met(b, xs))
    for k, (v, K) in models(vA, vB, cal).items():
        x1 = Z.fuse(x0, v, K, G, g, R)
        xh = Z.reproj(x1, y)
        out[f"pre_{k}"] = mse(x1, xs)
        out[f"mse_{k}"] = mse(xh, xs)
        out[f"psnr_{k}"] = Z.met(xh, xs)
    return out


t0 = time.time()
cal = Z.calibrate(base, log=lambda *a: None)
res = dict(base=base, alpha=cal["info"]["alpha"], kaist=dict(static=[], rec={}),
           harvard=dict(static=[], rec={}))
X, X0, XP, _ = Z.load_set(base, "kaist")
vA, vB = Z.variances(cal, X, X0, XP)
for j in range(len(X)):
    res["kaist"]["static"].append(scene_static(X[j:j + 1].to(dev), X0[j:j + 1].to(dev), vA[j:j + 1].to(dev),
                                               vB[j:j + 1].to(dev), cal))
for cname, (parts, sb) in CAMS.items():
    for s in KAIST_NOISE:
        recs = []
        for j in range(len(X)):
            o = one(X[j:j + 1].to(dev), X0[j:j + 1].to(dev), vA[j:j + 1].to(dev), vB[j:j + 1].to(dev), cal, parts, s, sb, j)
            o.update(scene=j)
            recs.append(o)
        res["kaist"]["rec"][f"{cname}/{s}"] = recs
    LOG(base, "kaist", cname, round(time.time() - t0))
Xh, X0h, XPh, ids = Z.load_set(base, "hv34")
first = [int(np.where(ids == i)[0][0]) for i in range(int(ids.max()) + 1)]
Xh, X0h, XPh = Xh[first], X0h[first], XPh[first]
vAh, vBh = Z.variances(cal, Xh, X0h, XPh)
for j in range(len(Xh)):
    res["harvard"]["static"].append(scene_static(Xh[j:j + 1].to(dev), X0h[j:j + 1].to(dev), vAh[j:j + 1].to(dev),
                                                 vBh[j:j + 1].to(dev), cal))
for cname, (parts, sb) in CAMS.items():
    recs = []
    for j in range(len(Xh)):
        o = one(Xh[j:j + 1].to(dev), X0h[j:j + 1].to(dev), vAh[j:j + 1].to(dev), vBh[j:j + 1].to(dev), cal, parts,
                "40dB/s0", sb + 500, j)
        o.update(scene=j)
        recs.append(o)
    res["harvard"]["rec"][f"{cname}/40dB/s0"] = recs
    LOG(base, "harvard", cname, round(time.time() - t0))
json.dump(res, open(f"{Z.OUT}/e2_{base}.json", "w"), indent=1)
LOG("DONE", base, f"{time.time() - t0:.0f}s")
