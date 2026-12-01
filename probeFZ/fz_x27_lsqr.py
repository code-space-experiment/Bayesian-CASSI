"""FZ X27 (2026-11-03): the X26 null-space mechanism controls recomputed with
the exact null-space projector (fz_nullproj.NullProj) for every record (6 backbones, KAIST all cameras/noises, Harvard 34 crops).  Same models, images, seeds and rows as X26
(fz_x26_mechanism.py); GSM / Cs rows are projection-free and are not recomputed.
Two eigenvalue thresholds: primary 1e-12 (keys without suffix) and alternative 1e-14 (suffix _s).
Run (LRDUN root on 66): python ../experiments/probeFZ/fz_x27_lsqr.py <B> -> results/FZ/x27_<B>.json"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
from fz_common import dev, LOG, M4, DD  # noqa: E402
from fz_nullproj import NullProj  # noqa: E402
from model.simu.physical_op import Phi, PhiT  # noqa: E402

base = sys.argv[1]
CAMS = {"pan": (["pan"], 9500), "rgbG": (["rgbG"], 9500), "three": (["rgbN", "ms6", "pan"], 9000)}
NOISE = {"clean": ["clean"], "20dB": [f"20dB/s{i}" for i in range(3)], "30dB": [f"30dB/s{i}" for i in range(3)],
         "40dB": [f"40dB/s{i}" for i in range(3)]}
M4d = M4.double()
DDc = Phi(M4d.expand(1, Z.NC, -1, -1).contiguous(), M4d).clamp_min(1e-8)   # diag(Phi Phi^T) in double
PHI2 = float(DDc.max()) ** 0.5
TOLS = [1e-12, 1e-14]   # eigenvalue thresholds of the direct projector (primary, alternative)
SUF = ["", "_s"]


def Pn(x):
    return x - PhiT(Phi(x, M4d) / DDc, M4d)


def Gf(G, x):
    return torch.einsum("kc,nchw->nkhw", G, x)


def Gt(G, z):
    return torch.einsum("kc,nkhw->nchw", G, z)


NP, PROJ = {}, []


def nullN(G, w):
    key = tuple(G.flatten().tolist())
    if key not in NP:
        NP[key] = NullProj(lambda x: Phi(x, M4d), lambda y: PhiT(y, M4d), G, 256, DDc.shape[-1], Z.NC, dev, taus=TOLS)
        LOG("projector", G.shape[0], "rank", NP[key].kg, NP[key].gap)
        PROJ.append(dict(k=G.shape[0], rank_G=NP[key].kg, gap={str(t): v for t, v in NP[key].gap.items()}))
    return [(NP[key](w, t), dict(it=2, exit="direct", est=0.0)) for t in TOLS]


def mse(a, b):
    return float(((a - b) ** 2).sum())


def rel(a, b):
    return float((a - b).norm() / b.norm())


@torch.no_grad()
def one(xs, x0, vA, vB, parts, noise, sb, j):
    y = Z.Phi(xs, Z.M4)
    G, g, R = Z.cameras(parts, xs, noise, sb, j)
    Gd = G.double()
    G2 = float(torch.linalg.matrix_norm(Gd, 2))
    rows_k = np.cumsum([0] + [Z.RESP[p].shape[0] for p in parts])
    wR = 1.0 / torch.as_tensor(R, device=dev, dtype=torch.float64).view(1, -1, 1, 1)
    b = Z.reproj(x0, y)
    xA = Z.reproj(Z.fuse(x0, vA, None, G, g, R), y)
    xB = Z.reproj(Z.fuse(x0, vB, None, G, g, R), y)
    xC = Z.reproj(Z.fuse(x0, vB, KC, G, g, R), y)
    sol = dict(vC=nullN(Gd, xC - b), vD=nullN(Gd, xB - b), Ne=nullN(Gd, xs - b))
    xsd, xCd, gd = xs.double(), xC.double(), g.double()
    out = dict()
    for k, x in dict(base=b.double(), A=xA.double(), B=xB.double(), R2=xCd).items():
        out[f"psnr_{k}"] = Z.met(x.float(), xs)
        out[f"mse_{k}"] = mse(x, xsd)
    pC, qC = Phi(xCd, M4d), Gf(Gd, xCd)
    JC = float((wR * (gd - qC) ** 2).sum())
    for ti, sf in enumerate(SUF):
        vC, vD, Ne = (sol[k][ti][0] for k in ("vC", "vD", "Ne"))
        for k in ("vC", "vD", "Ne"):
            info = sol[k][ti][1]
            out[f"it_{k}{sf}"], out[f"exit_{k}{sf}"], out[f"est_{k}{sf}"] = info["it"], info["exit"], info["est"]
            v = sol[k][ti][0]
            vn = float(v.norm()) + 1e-300
            out[f"phires_{k}{sf}"] = float(Phi(v, M4d).norm()) / (PHI2 * vn)
            out[f"gres_{k}{sf}"] = float(Gf(Gd, Pn(v)).norm()) / (G2 * vn)
            out[f"finite_{k}{sf}"] = bool(torch.isfinite(v).all())
        R0 = xCd - vC
        R1 = R0 + vD
        for k, x in (("R0", R0), ("R1", R1)):
            out[f"psnr_{k}{sf}"] = Z.met(x.float(), xs)
            out[f"mse_{k}{sf}"] = mse(x, xsd)
        # error in the common null space: N(x* - x) = Ne - N(x - b); for R0/R1/R2 N(x - b) = 0 / vD / vC
        out[f"nmse_R0{sf}"] = float((Ne ** 2).sum())
        out[f"nmse_R1{sf}"] = float(((Ne - vD) ** 2).sum())
        out[f"nmse_R2{sf}"] = float(((Ne - vC) ** 2).sum())
        for k, x in (("R0", R0), ("R1", R1)):
            pk, qk = Phi(x, M4d), Gf(Gd, x)
            out[f"pred_rel_{k}{sf}"] = float(torch.cat([(pk - pC).flatten(), (qk - qC).flatten()]).norm()
                                            / torch.cat([pC.flatten(), qC.flatten()]).norm())
            out[f"pred_cassi_{k}{sf}"] = rel(pk, pC)
            for pi, p in enumerate(parts):
                sl = slice(int(rows_k[pi]), int(rows_k[pi + 1]))
                out[f"pred_{p}_{k}{sf}"] = rel(qk[:, sl], qC[:, sl])
            out[f"dJ_{k}{sf}"] = abs(float((wR * (gd - qk) ** 2).sum()) - JC) / JC
    return out


t0 = time.time()
cal = Z.calibrate(base, log=lambda *a: None)
KC = cal["KC"]
X, X0, XP, _ = Z.load_set(base, "kaist")
vA, vB = Z.variances(cal, X, X0, XP)
res = dict(base=base, solver=dict(method="direct structured projector, applied twice", taus=TOLS), kaist={}, harvard={}, projector=PROJ)


def summ(key, recs):
    LOG(base, key, {k: round(float(np.mean([r[f"psnr_{k}"] for r in recs])), 3) for k in ("A", "R0", "R1", "R2")},
        dict(pred=f"{max(max(r['pred_rel_R0'], r['pred_rel_R1']) for r in recs):.1e}",
             gres=f"{max(max(r['gres_vC'], r['gres_vD'], r['gres_Ne']) for r in recs):.1e}",
             it=max(max(r['it_vC_s'], r['it_vD_s'], r['it_Ne_s']) for r in recs),
             exits=sorted({r[f'exit_{k}{s}'] for r in recs for k in ('vC', 'vD', 'Ne') for s in SUF})))


for cname, (parts, sb) in CAMS.items():
    for nname, ns in NOISE.items():
        recs = []
        for si, s in enumerate(ns):
            for j in range(len(X)):
                o = one(X[j:j + 1].to(dev), X0[j:j + 1].to(dev), vA[j:j + 1].to(dev), vB[j:j + 1].to(dev), parts, s, sb, j)
                o.update(scene=j, seed=si)
                recs.append(o)
        key = f"{cname}/{nname}"
        res["kaist"][key] = recs
        summ(key, recs)
        json.dump(res, open(f"{Z.OUT}/x27_{base}.json", "w"), indent=1)
# Harvard held-out direction check: first crop of each of the 34 images, 40dB/s0 (as X26)
Xh, X0h, XPh, ids = Z.load_set(base, "hv34")
first = [int(np.where(ids == i)[0][0]) for i in range(int(ids.max()) + 1)]
Xh, X0h, XPh = Xh[first], X0h[first], XPh[first]
vAh, vBh = Z.variances(cal, Xh, X0h, XPh)
for cname, (parts, sb) in CAMS.items():
    recs = []
    for j in range(len(Xh)):
        o = one(Xh[j:j + 1].to(dev), X0h[j:j + 1].to(dev), vAh[j:j + 1].to(dev), vBh[j:j + 1].to(dev), parts,
                "40dB/s0", sb + 500, j)
        o.update(scene=j, seed=0)
        recs.append(o)
    res["harvard"][cname] = recs
    summ(f"hv34/{cname}", recs)
    json.dump(res, open(f"{Z.OUT}/x27_{base}.json", "w"), indent=1)
LOG("DONE", f"{time.time() - t0:.0f}s")
