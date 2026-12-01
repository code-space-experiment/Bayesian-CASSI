"""FZ X18 (2026-11-01): are the band templates of the six reconstructors alike?
(a) Gamma_0 (cal info K0_C, unit diagonal) of every backbone: pairwise relative Frobenius difference, correlation of the
    off-diagonal entries, and the nearest AR(1) matrix rho^|b-c| (rho grid, Frobenius) with its relative distance.
(b) swap: target backbone B keeps its own variances D and shrinkage alpha, and uses the template of source B' (every
    backbone) or the AR(1) fit of its own template; PAN / RGB (seed base 9500) and rgbN+ms6+pan (9000), 40 dB x 3.
All updates followed by the CASSI projection.  Run (LRDUN root on 66): python ../experiments/probeFZ/fz_x18_templates.py
-> results/FZ/x18.json"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
from fz_common import dev, LOG, NC  # noqa: E402
import aj_calib as AJ  # noqa: E402

BASES = ["DPU", "SSR", "L9", "DAUHST", "RDLUF", "MSTPP"]
CAMS = {"pan": (["pan"], 9500), "rgbG": (["rgbG"], 9500), "three": (["rgbN", "ms6", "pan"], 9000)}
SEEDS = ["40dB/s0", "40dB/s1", "40dB/s2"]
RHOS = np.linspace(0.0, 0.995, 200)
t0 = time.time()
cals = {b: Z.calibrate(b, log=lambda *a: None) for b in BASES}
T = {b: torch.tensor(cals[b]["info"]["K0_C"], device=dev, dtype=torch.float32) for b in BASES}
idx = torch.arange(NC, device=dev, dtype=torch.float32)
lag = (idx[:, None] - idx[None, :]).abs()
off = ~torch.eye(NC, dtype=torch.bool, device=dev)
res = dict(pair={}, ar1={}, swap={})
for a in BASES:
    for b in BASES:
        res["pair"][f"{a}|{b}"] = dict(
            relfro=float(torch.linalg.norm(T[a] - T[b]) / torch.linalg.norm(T[b])),
            offcorr=float(np.corrcoef(T[a][off].cpu().numpy(), T[b][off].cpu().numpy())[0, 1]))
    errs = [float(torch.linalg.norm(T[a] - torch.tensor(r, device=dev) ** lag)) for r in RHOS]
    r = float(RHOS[int(np.argmin(errs))])
    res["ar1"][a] = dict(rho=r, relfro=min(errs) / float(torch.linalg.norm(T[a])))
LOG("templates", json.dumps(res["ar1"]))
with torch.no_grad():
    for tb in BASES:
        X, X0, XP, _ = Z.load_set(tb, "kaist")
        _, vB = Z.variances(cals[tb], X, X0, XP)
        alpha = cals[tb]["info"]["alpha"]["C"]
        temps = {f"src_{sb}": AJ.shrink(T[sb], alpha) for sb in BASES}
        temps["ar1"] = AJ.shrink(torch.tensor(res["ar1"][tb]["rho"], device=dev) ** lag, alpha)
        temps["own_KC"] = cals[tb]["KC"]
        out = {}
        for cname, (parts, sbase) in CAMS.items():
            for name, K in temps.items():
                vals = []
                for s in SEEDS:
                    for j in range(len(X)):
                        xs, x0 = X[j:j + 1].to(dev), X0[j:j + 1].to(dev)
                        y = Z.Phi(xs, Z.M4)
                        G, g, R = Z.cameras(parts, xs, s, sbase, j)
                        vals.append(Z.met(Z.reproj(Z.fuse(x0, vB[j:j + 1].to(dev), K, G, g, R), y), xs))
                out[f"{cname}/{name}"] = float(np.mean(vals))
            LOG(tb, cname, {k.split("/")[1]: round(v, 3) for k, v in out.items() if k.startswith(cname)})
        res["swap"][tb] = out
        json.dump(res, open(f"{Z.OUT}/x18.json", "w"), indent=1)
json.dump(res, open(f"{Z.OUT}/x18.json", "w"), indent=1)
LOG("DONE", f"{time.time() - t0:.0f}s")
