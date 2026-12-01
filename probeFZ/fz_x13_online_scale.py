"""FZ X13 (2026-10-28): online scale estimation from the camera innovation, the classical
adaptive-Kalman / Desroziers-type remedy, as a baseline for the offline-calibrated covariance.
For each image the scale beta of M = beta M0 is chosen by the Gaussian innovation likelihood of r = g - G x0,
  NLL(beta) = sum_p [ r_p^T (beta G M0_p G^T + R)^-1 r_p + log det(beta G M0_p G^T + R) ],
on a log grid of 81 values in [1e-2, 1e3] (identifiable: it only involves G M G^T).  Models M0: isotropic (A_beta),
per-voxel variance (B_beta), ours (C_beta).  Then the fusion of fz_common with M = beta* M0 and the CASSI projection.
Cameras pan, rgbG, rgbN+ms6+pan; 40 dB x 3 seeds (fz_x10 seeds 9000 / 9500) and noiseless (60 dB floor).
Prediction (identifiability): online beta repairs the scale along the camera directions (single PAN) but cannot supply
the cross-band structure that multi-channel cameras need, so C stays ahead there.
Run (LRDUN root): python ../experiments/probeFZ/fz_x13_online_scale.py <B> -> results/FZ/x13_<B>.json"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
from fz_common import dev, LOG  # noqa: E402

base = sys.argv[1]
BETAS = torch.logspace(-2, 3, 81, dtype=torch.float64, device=dev)
t0 = time.time()
cal = Z.calibrate(base, log=lambda *a: None)
X, X0, XP, _ = Z.load_set(base, "kaist")
vA, vB = Z.variances(cal, X, X0, XP)
MODELS = {"A": (vA, None), "B": (vB, None), "C": (vB, cal["KC"])}
CAMS = {"pan": ["pan"], "rgbG": ["rgbG"], "three": ["rgbN", "ms6", "pan"]}


@torch.no_grad()
def fit_beta(x0, d, K, G, g, R):
    sd = d.sqrt()
    U = sd[:, None] * G[None, :, :, None, None]
    KU = torch.einsum("cd,nkdhw->nkchw", K, U) if K is not None else U
    S0 = torch.einsum("nkchw,njchw->nhwkj", U, KU).double().reshape(-1, G.shape[0], G.shape[0])
    r = (g - torch.einsum("kc,nchw->nkhw", G, x0)).permute(0, 2, 3, 1).reshape(-1, G.shape[0], 1).double()
    Rm = torch.diag(torch.as_tensor(R, dtype=torch.float64, device=dev))
    nll = []
    jit = 1e-9 * torch.diagonal(S0, dim1=-2, dim2=-1).mean(-1)[:, None, None] * torch.eye(G.shape[0], dtype=torch.float64,
                                                                                         device=dev)
    for b in BETAS:
        Sm = b * (S0 + jit) + Rm          # same jitter as fz_common.fuse
        L, info = torch.linalg.cholesky_ex(Sm)
        if int(info.max()) > 0:           # numerically singular pixels: symmetric eigenvalue floor
            w, V = torch.linalg.eigh(Sm)
            Sm = V @ torch.diag_embed(w.clamp_min(1e-12 * w.amax(-1, keepdim=True))) @ V.transpose(-1, -2)
            L = torch.linalg.cholesky(Sm)
        q = torch.cholesky_solve(r, L)
        nll.append(float((r * q).sum() + 2 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum()))
    return float(BETAS[int(np.argmin(nll))])


res = dict(base=base)
with torch.no_grad():
    for cname, parts in CAMS.items():
        for noise in ["40dB/s0", "40dB/s1", "40dB/s2", "clean"]:
            rows = {t: [] for t in ("A", "B", "C", "A_beta", "B_beta", "C_beta")}
            betas = {t: [] for t in ("A", "B", "C")}
            for j in range(len(X)):
                xs, x0 = X[j:j + 1].to(dev), X0[j:j + 1].to(dev)
                y = Z.Phi(xs, Z.M4)
                G, g, R = Z.cameras(parts, xs, noise, 9000 if cname == "three" else 9500, j)
                for t, (v, K) in MODELS.items():
                    vj = v[j:j + 1].to(dev)
                    rows[t].append(Z.met(Z.reproj(Z.fuse(x0, vj, K, G, g, R), y), xs))
                    b = fit_beta(x0, vj, K, G, g, R)
                    betas[t].append(b)
                    rows[f"{t}_beta"].append(Z.met(Z.reproj(Z.fuse(x0, b * vj, K, G, g, R), y), xs))
            res[f"{cname}/{noise}"] = dict(rows=rows, betas=betas)
            json.dump(res, open(f"{Z.OUT}/x13_{base}.json", "w"), indent=1)
            LOG(base, cname, noise, {t: round(float(np.mean(v)), 3) for t, v in rows.items()},
                "median beta", {t: round(float(np.median(v)), 2) for t, v in betas.items()})
json.dump(res, open(f"{Z.OUT}/x13_{base}.json", "w"), indent=1)
LOG("DONE", f"{time.time() - t0:.0f}s")
