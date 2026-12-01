"""FZ X17 (2026-11-01): test-time consistency check of the error model and fallback.
For every KAIST scene and camera configuration, the camera residual r_p = g_p - G x0_p is scored under model A
(isotropic) and C (ours) with V_p = G M_p G^T + R:
  NIS = sum_p r_p^T V_p^-1 r_p / (N m)   (1 when the model and R are right),
  NLL = sum_p [ r_p^T V_p^-1 r_p + log det V_p ].
Rule F: per image, use A if NLL_C > NLL_A, otherwise C.  Every update is followed by the CASSI projection.
Cameras pan / in2set / rgbG (seed base 9500) and rgbN+ms6+pan (9000), clean and 40 dB x 3 seeds.
Run (LRDUN root on 66): python ../experiments/probeFZ/fz_x17_consistency.py <B> -> results/FZ/x17_<B>.json"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
from fz_common import dev, LOG  # noqa: E402

base = sys.argv[1]
CAMS = {"pan": (["pan"], 9500), "in2set": (["in2set"], 9500), "rgbG": (["rgbG"], 9500),
        "three": (["rgbN", "ms6", "pan"], 9000)}
NOISES = ["clean", "40dB/s0", "40dB/s1", "40dB/s2"]


@torch.no_grad()
def innovation(x0, d, K, G, g, Rg):
    sd = d.sqrt()
    U = sd[:, None] * G[None, :, :, None, None]
    KU = torch.einsum("cd,nkdhw->nkchw", K, U) if K is not None else U
    S = torch.einsum("nkchw,njchw->nhwkj", U, KU).double()
    k = G.shape[0]
    jit = 1e-9 * S.diagonal(dim1=-2, dim2=-1).mean(-1)
    Rv = torch.as_tensor(Rg, device=dev, dtype=torch.float64).reshape(-1).expand(k)
    S = S + torch.diag_embed(Rv.expand(S.shape[:-1]) + jit[..., None])
    r = (g - torch.einsum("kc,nchw->nkhw", G, x0)).permute(0, 2, 3, 1)[..., None].double()
    q = float((r[..., 0] * torch.linalg.solve(S, r)[..., 0]).sum())
    ld = float(torch.linalg.slogdet(S)[1].sum())
    n = r[..., 0].numel()
    return q / n, q + ld


t0 = time.time()
cal = Z.calibrate(base, log=lambda *a: None)
X, X0, XP, _ = Z.load_set(base, "kaist")
vA, vB = Z.variances(cal, X, X0, XP)
MODELS = {"A": (vA, None), "C": (vB, cal["KC"])}
res = dict(base=base, rows={})
with torch.no_grad():
    for cname, (parts, sb) in CAMS.items():
        for noise in NOISES:
            rows = dict(A=[], C=[], F=[], nis_A=[], nis_C=[], nll_A=[], nll_C=[], pick=[])
            for j in range(len(X)):
                xs, x0 = X[j:j + 1].to(dev), X0[j:j + 1].to(dev)
                y = Z.Phi(xs, Z.M4)
                G, g, R = Z.cameras(parts, xs, noise, sb, j)
                p = {}
                for m, (v, K) in MODELS.items():
                    vj = v[j:j + 1].to(dev)
                    nis, nll = innovation(x0, vj, K, G, g, R)
                    rows[f"nis_{m}"].append(nis)
                    rows[f"nll_{m}"].append(nll)
                    p[m] = Z.met(Z.reproj(Z.fuse(x0, vj, K, G, g, R), y), xs)
                    rows[m].append(p[m])
                use_a = rows["nll_C"][-1] > rows["nll_A"][-1]
                rows["pick"].append("A" if use_a else "C")
                rows["F"].append(p["A"] if use_a else p["C"])
            res["rows"][f"{cname}/{noise}"] = rows
            LOG(base, cname, noise, {m: round(float(np.mean(rows[m])), 3) for m in ("A", "C", "F")},
                "nisC", round(float(np.median(rows["nis_C"])), 2), "picksA", rows["pick"].count("A"))
        json.dump(res, open(f"{Z.OUT}/x17_{base}.json", "w"), indent=1)
json.dump(res, open(f"{Z.OUT}/x17_{base}.json", "w"), indent=1)
LOG("DONE", f"{time.time() - t0:.0f}s")
