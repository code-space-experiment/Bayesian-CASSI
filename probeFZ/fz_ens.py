"""FZ ENS (2026-11-01): fuse the six released reconstructors before our update.
Fused estimate x0 = sum_b a_b x0_b (same weights for xp; MST++ has xp = x0).  Weights:
  U6    uniform over the six
  GLS   best linear unbiased combination of correlated estimates, a = Q^-1 1 / (1^T Q^-1 1),
        Q_bb' = sum <e_b, e_b'> over the 37 Harvard dev crops (the calibration crops), e_b = x0_b - x*
  GLSb  the same per band (28 weight vectors)
  ORC   GLS fitted on KAIST itself (reference only, uses the test truth)
Then the unchanged pipeline: error model C calibrated on the fused dev outputs (AL p1 rule), per-pixel update,
CASSI projection.  KAIST, x* = clip(gt), noiseless CASSI; cameras pan, in2set, rgbN, rgbN+ms6+pan (clean),
pan/in2set at 20 dB (3 seeds, seed base 9900 as x12).  SSR-L alone is rerun in the same code as a check
(table: CASSI 40.47, PAN 44.75, RGB_N 48.23, PAN 20 dB 41.98).
Run (LRDUN root on 66): python ../experiments/probeFZ/fz_ens.py -> results/FZ/ens.json"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
from fz_common import dev  # noqa: E402

BASES = ["DPU", "SSR", "L9", "DAUHST", "RDLUF", "MSTPP"]
NC = Z.NC
GT = torch.load("../results/AI/gt.pt", weights_only=False)
XD = GT["dev"].float().clamp(0, 1)
XK = GT["kaist"].float().clamp(0, 1)
D = {b: torch.load(f"../results/AL/dump_{b}.pt", weights_only=False) for b in BASES}
for b in BASES:
    assert D[b]["kaist"]["x0"].shape == XK.shape and D[b]["dev"]["x0"].shape == XD.shape, b
res = dict(bases=BASES)


@torch.no_grad()
def gram(split, X, per_band):
    """Q [B,B] or [28,B,B] = sum of products of the backbone errors over the set."""
    Q = torch.zeros((NC, len(BASES), len(BASES)) if per_band else (len(BASES), len(BASES)), dtype=torch.float64, device=dev)
    for j in range(len(X)):
        E = torch.stack([D[b][split]["x0"][j].to(dev).double() - X[j].to(dev).double() for b in BASES])  # [B,28,H,W]
        E = E.reshape(len(BASES), NC, -1)
        Q += torch.einsum("bcp,dcp->cbd", E, E) if per_band else torch.einsum("bcp,dcp->bd", E, E)
    return Q


def gls(Q):
    one = torch.ones(Q.shape[-1], 1, dtype=Q.dtype, device=Q.device)
    w = torch.linalg.solve(Q, one.expand(*Q.shape[:-1], 1))[..., 0]
    return (w / w.sum(-1, keepdim=True)).float()


Qd, Qdb, Qk = gram("dev", XD, False), gram("dev", XD, True), gram("kaist", XK, False)
nrm = lambda Q: (Q / torch.sqrt(torch.outer(Q.diagonal(), Q.diagonal()))).cpu().numpy().round(3).tolist()
res["err_corr_dev"], res["err_corr_kaist"] = nrm(Qd), nrm(Qk)
W = {"U6": torch.full((len(BASES),), 1 / len(BASES), device=dev), "GLS": gls(Qd), "GLSb": gls(Qdb), "ORC": gls(Qk),
     "SSR": torch.tensor([0., 1, 0, 0, 0, 0], device=dev)}
res["weights"] = {k: v.cpu().numpy().round(4).tolist() for k, v in W.items()}
Z.LOG("weights", {k: res["weights"][k] for k in ("U6", "GLS", "ORC")})


def combine(split, w):
    out = {}
    for key in ("x0", "xp"):
        S = torch.stack([D[b][split][key].float() for b in BASES])     # [B,N,28,H,W] cpu
        wc = w.cpu()
        out[key] = (torch.einsum("bc,bnchw->nchw", wc, S) if wc.dim() == 2 else torch.einsum("b,bnchw->nchw", wc, S))
    return out


wcols = {k: (v.t().contiguous() if v.dim() == 2 else v) for k, v in W.items()}   # GLSb: [28,B] -> [B,28]
CAMS = {"pan": ["pan"], "in2set": ["in2set"], "rgbN": ["rgbN"], "three": ["rgbN", "ms6", "pan"]}
for name, w in wcols.items():
    Fk, Fd = combine("kaist", w), combine("dev", w)
    cal = Z.calibrate(None, log=lambda *a: None, dev_out=Fd)
    vA, vB = Z.variances(cal, XK, Fk["x0"], Fk["xp"])
    r = {}
    with torch.no_grad():
        acc = {"raw": [], "proj": []}
        for j in range(len(XK)):
            xs, x0 = XK[j:j + 1].to(dev), Fk["x0"][j:j + 1].to(dev)
            y = Z.Phi(xs, Z.M4)
            acc["raw"].append(Z.met(x0, xs, True))
            acc["proj"].append(Z.met(Z.reproj(x0, y), xs, True))
        for k, rows in acc.items():
            r[f"cassi/{k}"] = {m: float(np.mean([q[m] for q in rows])) for m in rows[0]}
            r[f"cassi/{k}"]["per_scene"] = [round(q["psnr"], 3) for q in rows]
        for cn, parts in CAMS.items():
            for noise in (["clean", "20dB"] if cn in ("pan", "in2set") else ["clean"]):
                ps = []
                for s in (range(3) if noise != "clean" else [0]):
                    for j in range(len(XK)):
                        xs, x0 = XK[j:j + 1].to(dev), Fk["x0"][j:j + 1].to(dev)
                        y = Z.Phi(xs, Z.M4)
                        G, g, R = Z.cameras(parts, xs, noise if noise == "clean" else f"{noise}/s{s}", 9900, j)
                        ps.append(Z.met(Z.reproj(Z.fuse(x0, vB[j:j + 1].to(dev), cal["KC"], G, g, R), y), xs))
                r[f"{cn}/{noise}"] = float(np.mean(ps))
                if noise == "clean":
                    r[f"{cn}/clean/per_scene"] = [round(p, 3) for p in ps]
    res[name] = r
    Z.LOG(name, {k: (round(v["psnr"], 3) if isinstance(v, dict) else round(v, 3))
                 for k, v in r.items() if "per_scene" not in k})
    json.dump(res, open("../results/FZ/ens.json", "w"), indent=1)
print("DONE", flush=True)
