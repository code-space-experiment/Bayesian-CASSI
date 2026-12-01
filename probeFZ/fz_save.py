"""FZ figure material (KAIST, noiseless cameras): fused cubes and mechanism statistics for one frozen backbone.
  cubes : x0, A+proj, B+proj, C+proj for pan / in2set / rgbG (float16)            -> results/FZ/cubes_<B>.pt
  mech  : K0_C, KC, alpha; per-camera ratio  E||G e||^2 / tr(G M G^T)  for A, B, C (true over predicted variance of the
          camera residual, KAIST, x0 errors) ; per-band RMSE of x0 and of each fusion           -> results/FZ/mech_<B>.json
Run (LRDUN root): python ../experiments/probeFZ/fz_save.py <B>
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
from fz_common import dev  # noqa: E402

base = sys.argv[1]
cal = Z.calibrate(base, log=lambda *a: None)
X, X0, XP, _ = Z.load_set(base, "kaist")
vA, vB = Z.variances(cal, X, X0, XP)
MOD = {"A": (vA, None), "B": (vB, None), "C": (vB, cal["KC"])}
cubes = {"x0": X0.half()}
mech = dict(base=base, K0_C=cal["info"]["K0_C"], KC=cal["KC"].cpu().tolist(), alpha=cal["info"]["alpha"], ratio={},
            band_rmse={})
with torch.no_grad():
    for cam in ("pan", "in2set", "rgbG"):
        G = Z.RESP[cam]
        for t, (v, K) in MOD.items():
            outs, num, den = [], 0.0, 0.0
            for j in range(len(X)):
                xs, x0, vj = X[j:j + 1].to(dev), X0[j:j + 1].to(dev), v[j:j + 1].to(dev)
                y = Z.Phi(xs, Z.M4)
                _, g, R = Z.cameras([cam], xs, "clean", 9500, j)
                outs.append(Z.reproj(Z.fuse(x0, vj, K, G, g, R), y).half().cpu())
                e = x0 - xs
                sd = vj.sqrt()
                U = sd[:, None] * G[None, :, :, None, None]
                KU = torch.einsum("cd,nkdhw->nkchw", K, U) if K is not None else U
                S = torch.einsum("nkchw,njchw->nhwkj", U, KU).double()
                num += float(torch.einsum("kc,nchw->nhwk", G, e).double().pow(2).sum())
                den += float(S.diagonal(dim1=-2, dim2=-1).sum())
            cubes[f"{cam}/{t}"] = torch.cat(outs)
            mech["ratio"][f"{cam}/{t}"] = num / den
            err = (cubes[f"{cam}/{t}"].float() - X).pow(2).mean(dim=(0, 2, 3)).sqrt()
            mech["band_rmse"][f"{cam}/{t}"] = err.tolist()
    mech["band_rmse"]["x0"] = (X0 - X).pow(2).mean(dim=(0, 2, 3)).sqrt().tolist()
torch.save(cubes, f"{Z.OUT}/cubes_{base}.pt")
json.dump(mech, open(f"{Z.OUT}/mech_{base}.json", "w"), indent=1)
Z.LOG(base, "ratio", json.dumps({k: round(v, 3) for k, v in mech["ratio"].items()}))
