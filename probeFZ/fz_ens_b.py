"""FZ ENS-B (2026-11-01): ENS-A with weight rules that do not use KAIST truth and are not
dominated by one divergent crop (LRDUN-9 diverges on dev image img1, 
  Arob  dev crops, each crop's Gram matrix divided by its trace (every crop counts equally)
  H     the 102 crops of the 34 other Harvard images (hv34, seen neither by the backbones nor by the calibration),
        posteriors with the error model calibrated on the five dev images
  Hrob  hv34 with per-crop normalised Gram matrices
Below: the ENS-A description.
FZ ENS-A (2026-11-01): update each released reconstructor with its own error model,
then combine the six posteriors.  Weights a = Q^-1 1 / (1^T Q^-1 1), Q = Gram matrix of the posterior errors on the
37 Harvard dev crops, fitted per camera configuration.  The dev posteriors are out of sample: the error model of
each backbone is calibrated with the dev image of the crop left out (AL p1 rule on the other four images).
KAIST posteriors use the error model calibrated on all five dev images (as in Table 1).
Also: CASSI only (projected x0) with the same weight rule, and two references that use KAIST truth:
  ORC  weights fitted on all ten KAIST scenes;  LOO  weights for each scene fitted on the other nine.
Cameras: pan, in2set, rgbN, three (rgbN+ms6+pan) clean; pan, in2set at 20 dB (KAIST 3 seeds, base 9900 as x12;
dev seed 0, base 9000).  Run (LRDUN root on 66): python ../experiments/probeFZ/fz_ens_a.py -> results/FZ/ens_a.json"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
from fz_common import dev  # noqa: E402

BASES = ["DPU", "SSR", "L9", "DAUHST", "RDLUF", "MSTPP"]
NB = len(BASES)
GT = torch.load("../results/AI/gt.pt", weights_only=False)
XD = GT["dev"].float().clamp(0, 1)
XK = GT["kaist"].float().clamp(0, 1)
IMG = np.array([c["img"] for c in GT["meta"]])
FOLDS = sorted(set(IMG.tolist()))
D = {b: torch.load(f"../results/AL/dump_{b}.pt", weights_only=False) for b in BASES}
CONF = [("cassi", None, "clean"), ("pan", ["pan"], "clean"), ("in2set", ["in2set"], "clean"),
        ("rgbN", ["rgbN"], "clean"), ("three", ["rgbN", "ms6", "pan"], "clean"),
        ("pan", ["pan"], "20dB"), ("in2set", ["in2set"], "20dB")]
CK = [f"{c}/{n}" for c, _, n in CONF]

# ---- error models: dev (leave one image out) and KAIST (all five)
vdev = {b: torch.zeros(XD.shape, dtype=torch.float16) for b in BASES}
Kdev = {b: [None] * len(XD) for b in BASES}
vK, KK = {}, {}
for b in BASES:
    Xd0, Xdp = D[b]["dev"]["x0"].float(), D[b]["dev"]["xp"].float()
    for f in FOLDS:
        cal = Z.calibrate(b, dev_images=[i for i in FOLDS if i != f], log=lambda *a: None)
        sel = np.where(IMG == f)[0]
        _, vB = Z.variances(cal, XD[sel], Xd0[sel], Xdp[sel])
        vdev[b][sel] = vB.half()
        for j in sel:
            Kdev[b][j] = cal["KC"]
    cal = Z.calibrate(b, log=lambda *a: None)
    _, vK[b] = Z.variances(cal, XK, D[b]["kaist"]["x0"].float(), D[b]["kaist"]["xp"].float())
    KK[b] = cal["KC"]
    Z.LOG("calibrated", b)


@torch.no_grad()
def posteriors(split, j, xs, conf, noise, seeds, seed_base):
    """-> list over seeds of [NB,28,H,W] posteriors (projected)."""
    y = Z.Phi(xs, Z.M4)
    out = []
    for s in seeds:
        P = []
        if conf is not None:
            G, g, R = Z.cameras(conf, xs, noise if noise == "clean" else f"{noise}/s{s}", seed_base, j)
        for b in BASES:
            x0 = D[b][split]["x0"][j:j + 1].to(dev).float()
            if conf is None:
                P.append(Z.reproj(x0, y)[0])
                continue
            v = (vdev[b][j:j + 1] if split == "dev" else vK[b][j:j + 1]).to(dev).float()
            K = Kdev[b][j] if split == "dev" else KK[b]
            P.append(Z.reproj(Z.fuse(x0, v, K, G, g, R), y)[0])
        out.append(torch.stack(P))
    return out


def gls(Q):
    w = torch.linalg.solve(Q, torch.ones(NB, 1, dtype=Q.dtype))[:, 0]
    return (w / w.sum()).float()


HV = {b: Z.load_set(b, "hv34") for b in BASES}
XH = HV[BASES[0]][0]
for b in BASES:
    D[b]["hv"] = dict(x0=HV[b][1], xp=HV[b][2])
    cal = Z.calibrate(b, log=lambda *a: None)
    vH_b = Z.variances(cal, XH, HV[b][1], HV[b][2])[1]
    vK.setdefault("hv", {})[b] = vH_b
_post = posteriors


def posteriors(split, j, xs, conf, noise, seeds, seed_base):
    if split != "hv":
        return _post(split, j, xs, conf, noise, seeds, seed_base)
    y = Z.Phi(xs, Z.M4)
    out = []
    for s in seeds:
        P = []
        if conf is not None:
            G, g, R = Z.cameras(conf, xs, noise if noise == "clean" else f"{noise}/s{s}", seed_base, j)
        for b in BASES:
            x0 = D[b]["hv"]["x0"][j:j + 1].to(dev).float()
            if conf is None:
                P.append(Z.reproj(x0, y)[0])
                continue
            P.append(Z.reproj(Z.fuse(x0, vK["hv"][b][j:j + 1].to(dev).float(), KK[b], G, g, R), y)[0])
        out.append(torch.stack(P))
    return out


def grams(split, X, conf, noise, seed_base):
    Q = torch.zeros(len(X), NB, NB, dtype=torch.float64)
    for j in range(len(X)):
        xs = X[j:j + 1].to(dev)
        for P in posteriors(split, j, xs, conf, noise, [0], seed_base):
            E = (P - xs).reshape(NB, -1).double()
            Q[j] += (E @ E.t()).cpu()
    return Q


rob = lambda Q: (Q / Q.diagonal(dim1=1, dim2=2).sum(-1)[:, None, None]).sum(0)
res = dict(bases=BASES)
for (cn, conf, noise), key in zip(CONF, CK):
    Qdj, Qhj = grams("dev", XD, conf, noise, 9000), grams("hv", XH, conf, noise, 9200)
    Qd = Qdj.sum(0)
    mse_img = lambda f, i: float(Qdj[IMG == f][:, i, i].sum()) / ((IMG == f).sum() * XD[0].numel())
    r0 = {"dev_psnr_per_image": {f: [round(-10 * np.log10(mse_img(f, i)), 2) for i in range(NB)] for f in FOLDS}}
    ks = [0] if noise == "clean" else [0, 1, 2]
    QK = torch.zeros(len(XK), NB, NB, dtype=torch.float64)
    PK = []
    for j in range(len(XK)):
        xs = XK[j:j + 1].to(dev)
        Ps = posteriors("kaist", j, xs, conf, noise, ks, 9900)
        for P in Ps:
            E = (P - xs).reshape(NB, -1).double()
            QK[j] += (E @ E.t()).cpu()
        PK.append([P.cpu() for P in Ps])
    W = {"A": gls(Qd), "Arob": gls(rob(Qdj)), "H": gls(Qhj.sum(0)), "Hrob": gls(rob(Qhj)), "ORC": gls(QK.sum(0))}
    r = {"weights": {k: v.numpy().round(4).tolist() for k, v in W.items()}, **r0}
    for t, w in list(W.items()) + [("LOO", None)]:
        ps = []
        for j in range(len(XK)):
            wj = gls(QK.sum(0) - QK[j]) if t == "LOO" else w
            for P in PK[j]:
                ps.append(Z.met(torch.einsum("b,bchw->chw", wj, P)[None].to(dev), XK[j:j + 1].to(dev)))
        r[t] = float(np.mean(ps))
        r[t + "/per_scene"] = [round(float(np.mean(ps[j * len(ks):(j + 1) * len(ks)])), 3) for j in range(len(XK))]
    for bi, b in enumerate(BASES):
        r[b] = float(np.mean([Z.met(P[bi:bi + 1].to(dev), XK[j:j + 1].to(dev)) for j in range(len(XK)) for P in PK[j]]))
    res[key] = r
    Z.LOG(key, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, "w", r["weights"])
    json.dump(res, open("../results/FZ/ens_b.json", "w"), indent=1)
print("DONE", flush=True)
