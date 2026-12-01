"""FZ X16 (2026-11-01): camera gain and translation estimated online from the
measurements, then the usual update.  For one frozen backbone B on KAIST.
  gain : the side image is scaled by (1+e), e in GAINS; PAN / PAN' / RGB at 40 dB x 3 seeds (seed base 9100 = X3).
         online: gamma = <g, G x_p> / <G x_p, G x_p> per camera, x_p = CASSI projection of x0; update with g / gamma,
         R / gamma^2.
  shift: the side image is formed from a warped scene (fz_x14_reg_warps, translations and rotations); PAN / RGB /
         three cameras, 40 dB x 3 seeds and clean (seed bases as X14).  online: per camera, the sum of its channels
         is registered to G x_p by subpixel phase correlation (as the real-data script), and g is moved back by a
         Fourier shift.  Rotations are not estimated (reported only).
  both : e = +5 % and translation 0.5 px, PAN / RGB, 40 dB x 3.
Models A (isotropic) and C (ours), each with the nominal camera model ('fix') and with the online estimate ('on'),
all followed by the CASSI projection.
Run (LRDUN root on 66): python ../experiments/probeFZ/fz_x16_nuisance.py <B> -> results/FZ/x16_<B>.json"""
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
GAINS = [-0.10, -0.05, 0.0, 0.05, 0.10]
SEEDS40 = ["40dB/s0", "40dB/s1", "40dB/s2"]
CAMS_SHIFT = {"pan": (["pan"], 9500), "rgbG": (["rgbG"], 9500), "three": (["rgbN", "ms6", "pan"], 9000)}


def global_shift(u, v):
    """subpixel (dy, dx) such that rolling v by it best matches u (phase correlation + parabola)."""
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


def online_gain(parts, G, g, R, xp):
    gp = torch.einsum("kc,nchw->nkhw", G, xp)
    g, R, gam = g.clone(), list(R), []
    for sl in blocks(parts):
        c = float((g[:, sl] * gp[:, sl]).sum() / (gp[:, sl] * gp[:, sl]).sum())
        g[:, sl] = g[:, sl] / c
        for i in range(sl.start, sl.stop):
            R[i] = R[i] / c ** 2
        gam.append(c)
    return g, R, gam


def online_shift(parts, G, g, xp):
    gp = torch.einsum("kc,nchw->nkhw", G, xp)
    g, sh = g.clone(), []
    for sl in blocks(parts):
        dy, dx = global_shift(g[0, sl].sum(0), gp[0, sl].sum(0))
        g[0, sl] = fourier_shift(g[0, sl], -dy, -dx)
        sh.append((dy, dx))
    return g, sh


t0 = time.time()
cal = Z.calibrate(base, log=lambda *a: None)
X, X0, XP, _ = Z.load_set(base, "kaist")
vA, vB = Z.variances(cal, X, X0, XP)
MODELS = {"A": (vA, None), "C": (vB, cal["KC"])}
res = dict(base=base, gain={}, shift={}, both={}, est={})


def run(parts, noise, sb, gain=0.0, d=0.0, rot=0.0, do_gain=False, do_shift=False):
    rows = {f"{m}/{k}": [] for m in MODELS for k in ("fix", "on")}
    est = []
    for j in range(len(X)):
        xs, x0 = X[j:j + 1].to(dev), X0[j:j + 1].to(dev)
        y = Z.Phi(xs, Z.M4)
        xp = Z.reproj(x0, y)
        G, g, R = Z.cameras(parts, warp(xs, d, rot, j), noise, sb, j)
        if gain:
            g = g * (1 + gain)
        go, Ro, info = g, R, {}
        if do_shift:
            go, info["shift"] = online_shift(parts, G, go, xp)
        if do_gain:
            go, Ro, info["gain"] = online_gain(parts, G, go, Ro, xp)
        est.append(info)
        for m, (v, K) in MODELS.items():
            vj = v[j:j + 1].to(dev)
            rows[f"{m}/fix"].append(Z.met(Z.reproj(Z.fuse(x0, vj, K, G, g, R), y), xs))
            rows[f"{m}/on"].append(Z.met(Z.reproj(Z.fuse(x0, vj, K, G, go, Ro), y), xs))
    return rows, est


with torch.no_grad():
    for cam in ("pan", "in2set", "rgbG"):
        for e in GAINS:
            acc = {}
            for s in SEEDS40:
                rows, est = run([cam], s, 9100, gain=e, do_gain=True)
                for k, v in rows.items():
                    acc.setdefault(k, []).extend(v)
                res["est"][f"gain/{cam}/{e:+.2f}/{s}"] = est
            res["gain"][f"{cam}/{e:+.2f}"] = {k: float(np.mean(v)) for k, v in acc.items()}
            LOG(base, "gain", cam, e, {k: round(float(np.mean(v)), 3) for k, v in acc.items()})
        json.dump(res, open(f"{Z.OUT}/x16_{base}.json", "w"), indent=1)
    for wname, d, rot in WARPS:
        for cname, (parts, sb) in CAMS_SHIFT.items():
            for noise in SEEDS40 + ["clean"]:
                rows, est = run(parts, noise, sb, d=d, rot=rot, do_shift=True)
                res["shift"][f"{wname}/{cname}/{noise}"] = {k: float(np.mean(v)) for k, v in rows.items()}
                res["est"][f"shift/{wname}/{cname}/{noise}"] = est
            LOG(base, "shift", wname, cname,
                {k: round(float(np.mean([res["shift"][f"{wname}/{cname}/{n}"][k] for n in SEEDS40])), 3)
                 for k in rows})
        json.dump(res, open(f"{Z.OUT}/x16_{base}.json", "w"), indent=1)
    for cname in ("pan", "rgbG"):
        acc = {}
        for s in SEEDS40:
            rows, est = run([cname], s, 9500, gain=0.05, d=0.5, do_gain=True, do_shift=True)
            for k, v in rows.items():
                acc.setdefault(k, []).extend(v)
            res["est"][f"both/{cname}/{s}"] = est
        res["both"][cname] = {k: float(np.mean(v)) for k, v in acc.items()}
        LOG(base, "both", cname, {k: round(float(np.mean(v)), 3) for k, v in acc.items()})
json.dump(res, open(f"{Z.OUT}/x16_{base}.json", "w"), indent=1)
LOG("DONE", f"{time.time() - t0:.0f}s")
