"""ENS-R (2026-11-01): cache, for every split (dev = 37 AI dev crops, hv = 102 hv34
crops, kaist = 10 scenes) and each of the six released backbones,
  X0  raw backbone output x0                    (for test-time residuals)
  P0  projected x0 (CASSI only posterior)
  P1  PAN clean posterior (own error model C, then CASSI projection)
  P2  RGB_N clean posterior
  V   calibrated per-voxel variance vB
dev posteriors / variances use leave-one-dev-image-out calibration (as fz_ens_a); hv and kaist use all five dev images.
Inference only.  Run from the LRDUN root on 66:  python ../experiments/probeENS/ens_r_cache.py
-> ../results/ENS_robust/cache_<split>.pt"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
from fz_common import dev  # noqa: E402

OUT = "../results/ENS_robust"
os.makedirs(OUT, exist_ok=True)
BASES = ["DPU", "SSR", "L9", "DAUHST", "RDLUF", "MSTPP"]
NB = len(BASES)
GT = torch.load("../results/AI/gt.pt", weights_only=False)
XD = GT["dev"].float().clamp(0, 1)
XK = GT["kaist"].float().clamp(0, 1)
IMG = np.array([c["img"] for c in GT["meta"]])
FOLDS = sorted(set(IMG.tolist()))
MODE = sys.argv[1] if len(sys.argv) > 1 else "post"
SPLITS = ("dev", "hv", "kaist")


def load_backbone(b):
    d = torch.load(f"../results/AL/dump_{b}.pt", weights_only=False)
    h = Z.load_set(b, "hv34")
    d["hv"] = dict(x0=h[1], xp=h[2])
    return d, h[0], h[3]


if MODE == "cal":   # python ens_r_cache.py cal B1 B2 ... -> cal_<B>.pt (vB on the three splits, KC per crop)
    for b in sys.argv[2:]:
        d, XH, _ = load_backbone(b)
        SPL = {"dev": XD, "hv": XH, "kaist": XK}
        Vb = {s: torch.zeros(X.shape, dtype=torch.float16) for s, X in SPL.items()}
        Kb = {s: [None] * len(X) for s, X in SPL.items()}
        Xd0, Xdp = d["dev"]["x0"].float(), d["dev"]["xp"].float()
        for f in FOLDS:
            cal = Z.calibrate(b, dev_images=[i for i in FOLDS if i != f], log=lambda *a: None)
            sel = np.where(IMG == f)[0]
            Vb["dev"][sel] = Z.variances(cal, XD[sel], Xd0[sel], Xdp[sel])[1].half()
            for j in sel:
                Kb["dev"][j] = cal["KC"].cpu()
        cal = Z.calibrate(b, log=lambda *a: None)
        for s in ("hv", "kaist"):
            Vb[s] = Z.variances(cal, SPL[s], d[s]["x0"].float(), d[s]["xp"].float())[1].half()
            Kb[s] = [cal["KC"].cpu()] * len(SPL[s])
        torch.save(dict(V=Vb, K=Kb), f"{OUT}/cal_{b}.pt")
        Z.LOG("calibrated", b)
    sys.exit(0)

D, XH, SID_H = {}, None, None
for b in BASES:
    D[b], XH, SID_H = load_backbone(b)
SPL = {"dev": XD, "hv": XH, "kaist": XK}
V = {s: torch.zeros((len(X), NB) + tuple(X.shape[1:]), dtype=torch.float16) for s, X in SPL.items()}
K = {s: [[None] * NB for _ in range(len(X))] for s, X in SPL.items()}
for bi, b in enumerate(BASES):
    cb = torch.load(f"{OUT}/cal_{b}.pt", weights_only=False)
    for s in SPLITS:
        V[s][:, bi] = cb["V"][s]
        for j in range(len(SPL[s])):
            K[s][j][bi] = cb["K"][s][j].to(dev)
    del cb

CAMS = {"P1": ["pan"], "P2": ["rgbN"]}
for s, X in SPL.items():
    dt = torch.float32 if s == "kaist" else torch.float16
    sh = (len(X), NB) + tuple(X.shape[1:])
    C = {k: torch.zeros(sh, dtype=dt) for k in ("X0", "P0", "P1", "P2")}
    with torch.no_grad():
        for j in range(len(X)):
            xs = X[j:j + 1].to(dev)
            y = Z.Phi(xs, Z.M4)
            cams = {k: Z.cameras(p, xs, "clean", 0, j) for k, p in CAMS.items()}
            for bi, b in enumerate(BASES):
                x0 = D[b][s]["x0"][j:j + 1].to(dev).float()
                C["X0"][j, bi] = x0[0].to(dt).cpu()
                C["P0"][j, bi] = Z.reproj(x0, y)[0].to(dt).cpu()
                v = V[s][j:j + 1, bi].to(dev).float()
                for k, (G, g, R) in cams.items():
                    C[k][j, bi] = Z.reproj(Z.fuse(x0, v, K[s][j][bi], G, g, R), y)[0].to(dt).cpu()
    C.update(X=X, V=V[s], bases=BASES)
    if s == "dev":
        C["img"] = IMG
    if s == "hv":
        C["img"] = SID_H
    torch.save(C, f"{OUT}/cache_{s}.pt")
    # sanity: single-backbone PSNR
    ps = {k: [float(np.mean([Z.met(C[k][j, bi:bi + 1].float().to(dev), X[j:j + 1].to(dev)) for j in range(len(X))]))
              for bi in range(NB)] for k in ("P0", "P1", "P2")}
    Z.LOG(s, {k: [round(p, 3) for p in v] for k, v in ps.items()})
    del C
print("DONE", flush=True)
