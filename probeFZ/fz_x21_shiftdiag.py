"""FZ X21 (2026-11-01): why does the online translation correction of X16 miss its
tolerance?  The side image is formed from a translated scene in three ways:
  bilinear : fz_x14_reg_warps.warp (as X14 / X16), translations 0.25 / 0.5 / 1 / 2 px in a per-scene direction
  roll     : circular integer shift by round(d cos th), round(d sin th), d = 1, 2 (no resampling)
  fourier  : circular subpixel Fourier shift by d (cos th, sin th), d = 0.25 / 0.5 / 1 / 2 (band-limited, no smoothing)
Correction as X16 (phase correlation of the channel sum against G x_p, Fourier shift back); variant 'gate': no
correction when the estimated shift is below 0.1 px.  Models A and C, + CASSI projection; pan / rgbG (9500) and
rgbN+ms6+pan (9000), 40 dB x 3 seeds.
Run (LRDUN root on 66): python ../experiments/probeFZ/fz_x21_shiftdiag.py <B> -> results/FZ/x21_<B>.json"""
import json
import math
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
from fz_common import dev, LOG  # noqa: E402
from fz_x14_reg_warps import warp  # noqa: E402


def global_shift(u, v):
    """as fz_x16_nuisance.global_shift (that module runs its experiment on import)."""
    nz = lambda z: (z - z.mean()) / z.std()  # noqa: E731
    C = torch.fft.ifft2(torch.fft.fft2(nz(u)) * torch.conj(torch.fft.fft2(nz(v)))).real
    i, j = divmod(int(C.argmax()), C.shape[1])
    par = lambda a_, b_, c_: 0.5 * float(a_ - c_) / float(a_ - 2 * b_ + c_)  # noqa: E731
    sy = par(C[i - 1, j], C[i, j], C[(i + 1) % C.shape[0], j])
    sx = par(C[i, j - 1], C[i, j], C[i, (j + 1) % C.shape[1]])
    dy = i if i < C.shape[0] / 2 else i - C.shape[0]
    dx = j if j < C.shape[1] / 2 else j - C.shape[1]
    return dy + sy, dx + sx


def fourier_shift(z, dy, dx):
    ky = torch.fft.fftfreq(z.shape[-2], device=dev)[:, None]
    kx = torch.fft.fftfreq(z.shape[-1], device=dev)[None, :]
    return torch.fft.ifft2(torch.fft.fft2(z) * torch.exp(-2j * torch.pi * (ky * dy + kx * dx))).real


def blocks(parts):
    out, s = [], 0
    for p in parts:
        k = Z.RESP[p].shape[0]
        out.append(slice(s, s + k))
        s += k
    return out


base = sys.argv[1]
CAMS = {"pan": (["pan"], 9500), "rgbG": (["rgbG"], 9500), "three": (["rgbN", "ms6", "pan"], 9000)}
SEEDS = ["40dB/s0", "40dB/s1", "40dB/s2"]
SETS = [("none", 0.0)] + [("bilinear", d) for d in (0.25, 0.5, 1.0, 2.0)] + [("roll", d) for d in (1.0, 2.0)] + \
       [("fourier", d) for d in (0.25, 0.5, 1.0, 2.0)]


def direction(j):
    th = 2 * math.pi * float(torch.rand(1, generator=torch.Generator().manual_seed(9900 + j)))
    return math.cos(th), math.sin(th)


def move(xs, kind, d, j):
    if kind == "none":
        return xs
    if kind == "bilinear":
        return warp(xs, d, 0.0, j)
    c, s = direction(j)
    if kind == "roll":
        return torch.roll(xs, (int(round(d * s)), int(round(d * c))), (-2, -1))
    return fourier_shift(xs, d * s, d * c)


def correct(parts, G, g, xp, gate):
    gp = torch.einsum("kc,nchw->nkhw", G, xp)
    g, sh = g.clone(), []
    for sl in blocks(parts):
        dy, dx = global_shift(g[0, sl].sum(0), gp[0, sl].sum(0))
        sh.append((dy, dx))
        if gate and math.hypot(dy, dx) < 0.1:
            continue
        g[0, sl] = fourier_shift(g[0, sl], -dy, -dx)
    return g, sh


t0 = time.time()
cal = Z.calibrate(base, log=lambda *a: None)
X, X0, XP, _ = Z.load_set(base, "kaist")
vA, vB = Z.variances(cal, X, X0, XP)
MODELS = {"A": (vA, None), "C": (vB, cal["KC"])}
res = dict(base=base, rows={}, est={})
with torch.no_grad():
    for kind, d in SETS:
        for cname, (parts, sb) in CAMS.items():
            acc = {f"{m}/{k}": [] for m in MODELS for k in ("fix", "on", "gate")}
            est = []
            for s in SEEDS:
                for j in range(len(X)):
                    xs, x0 = X[j:j + 1].to(dev), X0[j:j + 1].to(dev)
                    y = Z.Phi(xs, Z.M4)
                    xp = Z.reproj(x0, y)
                    G, g, R = Z.cameras(parts, move(xs, kind, d, j), s, sb, j)
                    go, sh = correct(parts, G, g, xp, False)
                    gg, _ = correct(parts, G, g, xp, True)
                    est.append(sh)
                    for m, (v, K) in MODELS.items():
                        vj = v[j:j + 1].to(dev)
                        for k, gi in (("fix", g), ("on", go), ("gate", gg)):
                            acc[f"{m}/{k}"].append(Z.met(Z.reproj(Z.fuse(x0, vj, K, G, gi, R), y), xs))
            key = f"{kind}{d}/{cname}"
            res["rows"][key] = {k: float(np.mean(v)) for k, v in acc.items()}
            res["est"][key] = est
            LOG(base, key, {k: round(float(np.mean(v)), 3) for k, v in acc.items()})
        json.dump(res, open(f"{Z.OUT}/x21_{base}.json", "w"), indent=1)
json.dump(res, open(f"{Z.OUT}/x21_{base}.json", "w"), indent=1)
LOG("DONE", f"{time.time() - t0:.0f}s")
