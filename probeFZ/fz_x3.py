"""FZ X3 sensitivity on KAIST for one frozen backbone.  python ../experiments/probeFZ/fz_x3.py <B> [--subsets]
(a) shrinkage alpha of the template: KC(alpha) = (1-alpha) K0_C + alpha I, alpha in ALPHA; pan / rgbG / three, 40 dB x3.
(b) [--subsets] number of calibration images: every subset of the five dev images (31), calibration rule unchanged
    (k = 1: in-sample selection, no held-out fold); C and A; pan / rgbG at 40 dB x 3 seeds.
(c) camera SNR: pan / rgbG at 20..50 dB x 3 seeds; A, B, C.
(d) response error: the fusion assumes a perturbed response G' while the camera follows G:
    spectral shift of the response by d bands (linear interpolation, d in -2,-1,-0.5,0.5,1,2) and gain error of the
    image (g scaled by 1+e, e in -10,-5,5,10 %); A and C; pan / rgbG / in2set; 40 dB, 3 seeds.
All rows followed by the CASSI projection.  -> results/FZ/x3_<B>.json
"""
import itertools
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
from fz_common import dev, LOG, NC  # noqa: E402
import aj_calib as AJ  # noqa: E402

base = sys.argv[1]
DO_SUB = "--subsets" in sys.argv
ALPHA = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
SEEDS = ["40dB/s0", "40dB/s1", "40dB/s2"]
t0 = time.time()
cal = Z.calibrate(base)
X, X0, XP, _ = Z.load_set(base, "kaist")
vA, vB = Z.variances(cal, X, X0, XP)
K0C = torch.tensor(cal["info"]["K0_C"], device=dev)
res = dict(base=base, alpha_selected=cal["info"]["alpha"]["C"])


def fused(parts, noise, v, K, seed_base=9100, Gfuse=None, gain=0.0):
    out = []
    for j in range(len(X)):
        xs, x0 = X[j:j + 1].to(dev), X0[j:j + 1].to(dev)
        y = Z.Phi(xs, Z.M4)
        G, g, R = Z.cameras(parts, xs, noise, seed_base, j)
        if gain:
            g = g * (1 + gain)
        Gf = G if Gfuse is None else Gfuse
        out.append(Z.met(Z.reproj(Z.fuse(x0, v[j:j + 1].to(dev), K, Gf, g, R), y), xs))
    return float(np.mean(out))


def avg(parts, v, K, **kw):
    return float(np.mean([fused(parts, s, v, K, **kw) for s in SEEDS]))


THREE = ["rgbN", "ms6", "pan"]
with torch.no_grad():
    # (a)
    ra = {}
    for parts in (["pan"], ["rgbG"], THREE):
        k = "+".join(parts)
        ra[k] = {str(a): avg(parts, vB, AJ.shrink(K0C, a)) for a in ALPHA}
        ra[k]["A"] = avg(parts, vA, None)
        LOG(base, "alpha", k, json.dumps({a: round(v, 3) for a, v in ra[k].items()}))
    res["alpha"] = ra
    # (c)
    rc = {}
    for cam in ("pan", "rgbG"):
        for snr in (20, 25, 30, 35, 40, 45, 50):
            row = {}
            for m, (v, K) in {"A": (vA, None), "B": (vB, None), "C": (vB, cal["KC"])}.items():
                row[m] = float(np.mean([fused([cam], f"{snr}dB/s{s}", v, K) for s in range(3)]))
            rc[f"{cam}/{snr}"] = row
            LOG(base, "snr", cam, snr, json.dumps({m: round(v, 3) for m, v in row.items()}))
    res["snr"] = rc
    # (d)
    rd = {}
    b = torch.arange(NC, dtype=torch.float32, device=dev)

    def shifted(G, d):
        # response evaluated at band index c - d (linear interpolation, edge values held), rows renormalised
        src = (b - d).clamp(0, NC - 1)
        lo = src.floor().long()
        hi = (lo + 1).clamp(max=NC - 1)
        w = src - lo.float()
        Gs = G[:, lo] * (1 - w) + G[:, hi] * w
        return Gs / Gs.sum(1, keepdim=True)
    for cam in ("pan", "rgbG", "in2set"):
        G = Z.RESP[cam]
        for d in (-2, -1, -0.5, 0.5, 1, 2):
            rd[f"{cam}/shift{d}"] = {m: avg([cam], v, K, Gfuse=shifted(G, d))
                                     for m, (v, K) in {"A": (vA, None), "C": (vB, cal["KC"])}.items()}
        for e in (-0.10, -0.05, 0.05, 0.10):
            rd[f"{cam}/gain{e:+.2f}"] = {m: avg([cam], v, K, gain=e)
                                         for m, (v, K) in {"A": (vA, None), "C": (vB, cal["KC"])}.items()}
        rd[f"{cam}/exact"] = {m: avg([cam], v, K) for m, (v, K) in {"A": (vA, None), "C": (vB, cal["KC"])}.items()}
        LOG(base, "resp", cam, json.dumps({k: {m: round(x, 2) for m, x in r.items()} for k, r in rd.items()
                                           if k.startswith(cam)}))
    res["response_error"] = rd
    json.dump(res, open(f"{Z.OUT}/x3_{base}.json", "w"), indent=1)
    # (b)
    if DO_SUB:
        rb = {}
        for k in range(1, 6):
            for sub in itertools.combinations(range(5), k):   # AI dev image ids (meta 'img'), names Z.DEV_NAMES
                c = Z.calibrate(base, list(sub), log=lambda *a: None)
                sub = [Z.DEV_NAMES[i] for i in sub]
                va, vb = Z.variances(c, X, X0, XP)
                rb["+".join(sub)] = dict(k=k, alpha=c["info"]["alpha"]["C"],
                                         pan_C=avg(["pan"], vb, c["KC"]), pan_A=avg(["pan"], va, None),
                                         rgbG_C=avg(["rgbG"], vb, c["KC"]), rgbG_A=avg(["rgbG"], va, None))
                LOG(base, "subset", "+".join(sub), json.dumps({a: (round(x, 3) if isinstance(x, float) else x)
                                                              for a, x in rb["+".join(sub)].items()}))
                json.dump({**res, "subsets": rb}, open(f"{Z.OUT}/x3_{base}.json", "w"), indent=1)
        res["subsets"] = rb
json.dump(res, open(f"{Z.OUT}/x3_{base}.json", "w"), indent=1)
LOG("DONE", f"{time.time() - t0:.0f}s")
