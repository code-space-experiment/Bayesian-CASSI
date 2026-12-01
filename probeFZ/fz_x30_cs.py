"""FZ X30 (2026-11-05): component substitution (CS) in the configurations of Table 4 and of the
camera-noise sweep, SAM for every row, and the reliability of the posterior variance diag(P_M).
Same x0, calibration, cameras, seeds and CASSI projection as fz_x15 (Table 4: pan / rgbG seed base 9500, three cameras
9000; 40 dB x 3 seeds) and fz_x12 (noise sweep: pan and in2set at 20..50 dB, seed base 9900, 3 seeds), plus clean
cameras (60 dB variance floor for A and C, fz_common.cameras).  CS uses no noise level (it has no input for it).
Rows: x0 (CASSI only), CS (+proj), A isotropic (+proj), C ours (+proj).  Metrics PSNR / SSIM / SAM (fz_common.met).
Reliability (pan / rgbG / three at 40 dB, seed 0, all scenes, BEFORE the projection, models A and C):
  per voxel p = diag(P_M) with P_M = M - M G^T (G M G^T + R)^-1 G M, e = x* - x_fused;
  deciles of p pooled over scenes -> mean e^2 / mean p per decile, overall ratio, and the coverage of |e| <= 1.96 sqrt(p).
Run (LRDUN root): python ../experiments/probeFZ/fz_x30_cs.py <B> -> results/FZ/x30_<B>.json"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
from fz_common import dev, LOG, NC  # noqa: E402

base = sys.argv[1]
t0 = time.time()
cal = Z.calibrate(base, log=lambda *a: None)
X, X0, XP, _ = Z.load_set(base, "kaist")
vA, vB = Z.variances(cal, X, X0, XP)
MODELS = {"A": (vA, None), "C": (vB, cal["KC"])}


@torch.no_grad()
def fuse_var(x0, d, K, G, g, Rg):
    """fz_common.fuse, also returning diag(P_M) [1,28,H,W]."""
    sd = d.sqrt()
    U = sd[:, None] * G[None, :, :, None, None]
    KU = torch.einsum("cd,nkdhw->nkchw", K, U) if K is not None else U
    S = torch.einsum("nkchw,njchw->nhwkj", U, KU).double()
    k = G.shape[0]
    jit = 1e-9 * S.diagonal(dim1=-2, dim2=-1).mean(-1)
    Rv = torch.as_tensor(Rg, device=dev, dtype=torch.float64).reshape(-1).expand(k)
    S = S + torch.diag_embed(Rv.expand(S.shape[:-1]) + jit[..., None])
    r = (g - torch.einsum("kc,nchw->nkhw", G, x0)).permute(0, 2, 3, 1)[..., None].double()
    z = torch.linalg.solve(S, r)[..., 0].float()
    A = sd[:, None] * KU                                                  # = (M G^T) columns, [n,k,c,h,w]
    x = x0 + torch.einsum("nkchw,nhwk->nchw", A, z)
    Si = torch.linalg.inv(S).float()
    red = torch.einsum("nkchw,nhwkj,njchw->nchw", A, Si, A)
    diagK = torch.ones(NC, device=dev) if K is None else K.diagonal()
    p = d * diagK[None, :, None, None] - red
    return x, p.clamp_min(1e-12)


def row_metrics(j, xs, x0, y, G, g, R):
    out = {"x0": Z.met(x0, xs, full=True), "CS": Z.met(Z.reproj(Z.cs_inject(x0, G, g), y), xs, full=True)}
    for t, (v, K) in MODELS.items():
        out[t] = Z.met(Z.reproj(Z.fuse(x0, v[j:j + 1].to(dev), K, G, g, R), y), xs, full=True)
    return out


def mean_rows(rows):
    return {t: {m: float(np.mean([r[t][m] for r in rows])) for m in ("psnr", "ssim", "sam")} for t in rows[0]}


res = dict(base=base)
with torch.no_grad():
    # ---- Table 4 configurations (40 dB x 3 seeds) and clean
    CAMS = {"pan": (["pan"], 9500), "rgbG": (["rgbG"], 9500), "three": (["rgbN", "ms6", "pan"], 9000)}
    for cname, (parts, sb) in CAMS.items():
        for noise in ["40dB", "clean"]:
            rows = []
            for s in (range(3) if noise == "40dB" else [0]):
                for j in range(len(X)):
                    xs, x0 = X[j:j + 1].to(dev), X0[j:j + 1].to(dev)
                    y = Z.Phi(xs, Z.M4)
                    G, g, R = Z.cameras(parts, xs, f"40dB/s{s}" if noise == "40dB" else "clean", sb, j)
                    rows.append(row_metrics(j, xs, x0, y, G, g, R))
            res[f"{cname}/{noise}"] = mean_rows(rows)
            res[f"{cname}/{noise}/per_scene_psnr"] = {
                t: np.mean(np.array([q[t]["psnr"] for q in rows]).reshape(-1, len(X)), 0).round(3).tolist()
                for t in rows[0]}
            LOG(base, cname, noise, {t: round(v["psnr"], 3) for t, v in res[f"{cname}/{noise}"].items()})
            json.dump(res, open(f"{Z.OUT}/x30_{base}.json", "w"), indent=1)
    # ---- camera-noise sweep (fz_x12 seeds)
    for cam in ("pan", "in2set"):
        for snr in [20, 25, 30, 35, 40, 45, 50]:
            rows = []
            for s in range(3):
                for j in range(len(X)):
                    xs, x0 = X[j:j + 1].to(dev), X0[j:j + 1].to(dev)
                    y = Z.Phi(xs, Z.M4)
                    G, g, R = Z.cameras([cam], xs, f"{snr}dB/s{s}", 9900, j)
                    rows.append(row_metrics(j, xs, x0, y, G, g, R))
            res[f"sweep/{cam}/{snr}"] = mean_rows(rows)
            LOG(base, "sweep", cam, snr, {t: round(v["psnr"], 3) for t, v in res[f"sweep/{cam}/{snr}"].items()})
        json.dump(res, open(f"{Z.OUT}/x30_{base}.json", "w"), indent=1)
    # ---- reliability of diag(P_M), before projection
    for cname, (parts, sb) in CAMS.items():
        for t, (v, K) in MODELS.items():
            P, E2 = [], []
            for j in range(len(X)):
                xs, x0 = X[j:j + 1].to(dev), X0[j:j + 1].to(dev)
                G, g, R = Z.cameras(parts, xs, "40dB/s0", sb, j)
                x, p = fuse_var(x0, v[j:j + 1].to(dev), K, G, g, R)
                P.append(p.flatten().cpu())
                E2.append((xs - x).pow(2).flatten().cpu())
            P, E2 = torch.cat(P).double(), torch.cat(E2).double()
            q = torch.quantile(P[torch.randperm(len(P), generator=torch.Generator().manual_seed(0))[:2_000_000]],
                               torch.linspace(0, 1, 11, dtype=torch.float64)[1:-1])
            b = torch.bucketize(P, q)
            dec = [float(E2[b == i].mean() / P[b == i].mean()) for i in range(10)]
            cov = float((E2 <= 1.96 ** 2 * P).double().mean())
            res[f"rel/{cname}/{t}"] = dict(ratio_overall=float(E2.mean() / P.mean()), ratio_deciles=dec,
                                           coverage95=cov, p_deciles=q.tolist())
            LOG(base, "rel", cname, t, round(res[f"rel/{cname}/{t}"]["ratio_overall"], 3), round(cov, 4),
                [round(u, 2) for u in dec])
    json.dump(res, open(f"{Z.OUT}/x30_{base}.json", "w"), indent=1)
LOG("DONE", f"{time.time() - t0:.0f}s")
