"""FZ X33 (2026-11-08): component substitution (CS) strengthened.
  CS  : original (fz_common.cs_inject, B = Cov(x0,Gx0) Cov(Gx0)^-1), as X30
  CSn : noise-aware, Cov(Gx0) + diag(R) with the known camera noise variance R (no tuning)
  CSr : ridge, Cov(Gx0) + lam mean(diag Cov(Gx0)) I, lam chosen per configuration on the 37 Harvard dev crops
All followed by the CASSI projection, as X30.  Test: KAIST, same cameras and seeds as X30.
Run (LRDUN root on 66): python ../experiments/probeFZ/fz_x33_csreg.py <B> -> results/FZ/x33_<B>.json"""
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
LAMS = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]
X, X0, _, _ = Z.load_set(base, "kaist")
GT = torch.load("../results/AI/gt.pt", weights_only=False)
Xd = GT["dev"].float().clamp(0, 1)
X0d = torch.load(f"../results/AL/dump_{base}.pt", weights_only=False)["dev"]["x0"].float()


@torch.no_grad()
def cs_gen(x0, G, g, R=None, lam=0.0):
    I = torch.einsum("kc,nchw->nkhw", G, x0)
    xf = x0[0].reshape(NC, -1).double()
    If = I[0].reshape(G.shape[0], -1).double()
    xc, Ic = xf - xf.mean(1, keepdim=True), If - If.mean(1, keepdim=True)
    Cxi = xc @ Ic.t() / xc.shape[1]
    Cii = Ic @ Ic.t() / xc.shape[1]
    k = G.shape[0]
    A = Cii + 1e-12 * torch.eye(k, device=dev, dtype=torch.float64)
    if R is not None:
        A = A + torch.diag(torch.as_tensor(R, device=dev, dtype=torch.float64).reshape(-1).expand(k))
    if lam > 0:
        A = A + lam * Cii.diagonal().mean() * torch.eye(k, device=dev, dtype=torch.float64)
    B = (Cxi @ torch.linalg.inv(A)).float()
    return x0 + torch.einsum("ck,nkhw->nchw", B, g - I)


CFG = {"pan/40dB": (["pan"], 9500, 7700, "40dB"), "rgbG/40dB": (["rgbG"], 9500, 7700, "40dB"),
       "three/40dB": (["rgbN", "ms6", "pan"], 9000, 7700, "40dB")}
for cam in ("pan", "in2set"):
    for snr in [20, 25, 30, 35, 40, 45, 50]:
        CFG[f"sweep/{cam}/{snr}"] = ([cam], 9900, 7900, f"{snr}dB")

res = dict(base=base, lams=LAMS)
with torch.no_grad():
    for cname, (parts, sb, sbd, noise) in CFG.items():
        # ---- dev: choose lam (seed 0)
        dv = {lam: [] for lam in LAMS}
        dn = []
        for j in range(len(Xd)):
            xs, x0 = Xd[j:j + 1].to(dev), X0d[j:j + 1].to(dev)
            y = Z.Phi(xs, Z.M4)
            G, g, R = Z.cameras(parts, xs, f"{noise}/s0", sbd, j)
            for lam in LAMS:
                dv[lam].append(Z.met(Z.reproj(cs_gen(x0, G, g, lam=lam), y), xs))
            dn.append(Z.met(Z.reproj(cs_gen(x0, G, g, R=R), y), xs))
        dev_mean = {lam: float(np.mean(v)) for lam, v in dv.items()}
        lam_star = max(LAMS, key=lambda q: dev_mean[q])
        # ---- test: KAIST, 3 seeds
        rows = {"CS": [], "CSn": [], "CSr": []}
        curve = {lam: [] for lam in LAMS}
        for s in range(3):
            for j in range(len(X)):
                xs, x0 = X[j:j + 1].to(dev), X0[j:j + 1].to(dev)
                y = Z.Phi(xs, Z.M4)
                G, g, R = Z.cameras(parts, xs, f"{noise}/s{s}", sb, j)
                rows["CS"].append(Z.met(Z.reproj(Z.cs_inject(x0, G, g), y), xs, full=True))
                rows["CSn"].append(Z.met(Z.reproj(cs_gen(x0, G, g, R=R), y), xs, full=True))
                rows["CSr"].append(Z.met(Z.reproj(cs_gen(x0, G, g, lam=lam_star), y), xs, full=True))
                if s == 0:
                    for lam in LAMS:
                        curve[lam].append(Z.met(Z.reproj(cs_gen(x0, G, g, lam=lam), y), xs))
        res[cname] = dict(
            dev_lam=dev_mean, dev_noiseaware=float(np.mean(dn)), lam_star=lam_star,
            test={t: {mm: float(np.mean([r[mm] for r in v])) for mm in ("psnr", "ssim", "sam")} for t, v in rows.items()},
            test_curve_s0={str(lam): float(np.mean(v)) for lam, v in curve.items()})
        LOG(base, cname, "lam*", lam_star, {t: round(v["psnr"], 3) for t, v in res[cname]["test"].items()})
        json.dump(res, open(f"{Z.OUT}/x33_{base}.json", "w"), indent=1)
LOG("DONE", f"{time.time() - t0:.0f}s")
