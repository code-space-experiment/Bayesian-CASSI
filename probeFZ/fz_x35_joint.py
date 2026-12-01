"""FZ X35 (2026-11-08): joint vs sequential treatment of the CASSI snapshot in our update.
X34 selected, for SSR-L + PnP from x0, the first data step x0 + H^T (H H^T + gamma I)^-1 (z - H x0), H = [Phi; sqrt(mu) G],
which is our update with M = I, the snapshot entering the same system as the camera, and the fixed noise terms
(gamma, gamma/mu).  This script separates the two differences from our isotropic update (camera update, then Pi_y):
  seqA / seqC     : paper pipeline, Z.reproj(Z.fuse(x0, v, K, G, g, R), y)   (A = isotropic vA, C = structured vB, KC)
  jointA / jointC : x0 + M H0^T (H0 M H0^T + blkdiag(r_y I, R))^-1 (z - H0 x0), H0 = [Phi; G], same M and R as seqA/seqC,
                    r_y = (1e-3 rms(y))^2 (the 60 dB floor used for noiseless cameras); reported with and without a final Pi_y
  proj            : M = I, r_y = gamma = 0.01, R_g = gamma / mu, mu = 3 mu_rownorm (the X34 choice); no final Pi_y
Cameras: noiseless pan, in2set (PAN'), rgbN; 20 dB pan, in2set (3 seeds, base 9900 as X12).  KAIST, noiseless CASSI.
Solver: PCG on the dual variable, Jacobi preconditioner, float64, tol 1e-8 relative, maxit 3000; iterations and the
true relative residual are recorded.
Run (LRDUN root on 66): python ../experiments/probeFZ/fz_x35_joint.py <B>  -> results/FZ/x35_<B>.json"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
from fz_common import Phi, PhiT, dev, NC  # noqa: E402

base = sys.argv[1]
TOL, MAXIT, GAMMA, MUF = 1e-8, 3000, 0.01, 3.0
t0 = time.time()
cal = Z.calibrate(base, log=lambda *a: None)
X, X0, XP, _ = Z.load_set(base, "kaist")
vA, vB = Z.variances(cal, X, X0, XP)
KC = cal["KC"].double().to(dev)
M4d = Z.M4.double()
ONES = torch.ones_like(M4d)


def mu_rownorm(G):
    d = Phi(M4d.expand(1, NC, -1, -1) ** 2, ONES)
    return float(d.mean() / (G.double() ** 2).sum(1).mean())


@torch.no_grad()
def joint(x0, sd, K, G, g, Rg, y, ry):
    """x0 + M H0^T (H0 M H0^T + blkdiag(ry, Rg))^-1 (z - H0 x0); sd = sqrt of the variance map, K = band correlation
    (None = identity)."""
    x0, sd, G, g, y = x0.double(), sd.double(), G.double(), g.double(), y.double()
    Rg = torch.as_tensor(Rg, device=dev, dtype=torch.float64).reshape(1, -1, 1, 1)

    def Mm(u):
        return sd * (torch.einsum("cd,ndhw->nchw", K, sd * u) if K is not None else sd * u)

    def A(x):
        return [Phi(x, M4d), torch.einsum("kc,nchw->nkhw", G, x)]

    def AT(z):
        return PhiT(z[0], M4d) + torch.einsum("kc,nkhw->nchw", G, z[1])

    def S(z):
        a = A(Mm(AT(z)))
        return [a[0] + ry * z[0], a[1] + Rg * z[1]]

    dm = sd ** 2 * (K.diagonal()[None, :, None, None] if K is not None else 1.0)
    if K is not None:
        Mfull = sd[:, None] * K[None, :, :, None, None] * sd[:, :, None]
        dcam = torch.einsum("kc,ncdhw,kd->nkhw", G, Mfull, G)
        del Mfull
    else:
        dcam = torch.einsum("kc,nchw->nkhw", G ** 2, dm)
    pd = [Phi(dm, M4d ** 2) + ry, dcam + Rg]

    def dot(u, v):
        return float(sum((a * c).sum() for a, c in zip(u, v)))
    a0 = A(x0)
    b = [y - a0[0], g - a0[1]]
    nb = dot(b, b) ** 0.5
    z = [torch.zeros_like(v) for v in b]
    r = [v.clone() for v in b]
    s = [ri / di for ri, di in zip(r, pd)]
    p = [v.clone() for v in s]
    rs = dot(r, s)
    it = 0
    while it < MAXIT:
        Ap = S(p)
        al = rs / dot(p, Ap)
        z = [zi + al * pi for zi, pi in zip(z, p)]
        r = [ri - al * ai for ri, ai in zip(r, Ap)]
        it += 1
        if dot(r, r) ** 0.5 / nb <= TOL:
            break
        s = [ri / di for ri, di in zip(r, pd)]
        rn = dot(r, s)
        p = [si + (rn / rs) * pi for si, pi in zip(s, p)]
        rs = rn
    tr = [bi - si for bi, si in zip(b, S(z))]
    return (x0 + Mm(AT(z))).float(), it, dot(tr, tr) ** 0.5 / nb


CFG = {"pan/clean": ("pan", "clean"), "in2set/clean": ("in2set", "clean"), "rgbN/clean": ("rgbN", "clean"),
       "pan/20": ("pan", "20dB"), "in2set/20": ("in2set", "20dB")}
res = dict(base=base, tol=TOL, maxit=MAXIT)
with torch.no_grad():
    for cname, (cam, noise) in CFG.items():
        seeds = [0] if noise == "clean" else [0, 1, 2]
        rows = {t: [] for t in ("seqA", "seqC", "jointA", "jointA_pi", "jointC", "jointC_pi", "proj")}
        its = {t: [] for t in ("jointA", "jointC", "proj")}
        rels = {t: [] for t in ("jointA", "jointC", "proj")}
        for s in seeds:
            for j in range(len(X)):
                xs, x0 = X[j:j + 1].to(dev), X0[j:j + 1].to(dev)
                y = Phi(xs, Z.M4)
                G, g, R = Z.cameras([cam], xs, "clean" if noise == "clean" else f"{noise}/s{s}", 9900, j)
                ry = (1e-3 * float(y.double().pow(2).mean().sqrt())) ** 2
                a, c = vA[j:j + 1].to(dev), vB[j:j + 1].to(dev)
                rows["seqA"].append(Z.met(Z.reproj(Z.fuse(x0, a, None, G, g, R), y), xs))
                rows["seqC"].append(Z.met(Z.reproj(Z.fuse(x0, c, cal["KC"], G, g, R), y), xs))
                for t, v, K in (("jointA", a, None), ("jointC", c, KC)):
                    xj, it, rel = joint(x0, v.sqrt(), K, G, g, R, y, ry)
                    rows[t].append(Z.met(xj, xs))
                    rows[t + "_pi"].append(Z.met(Z.reproj(xj, y), xs))
                    its[t].append(it)
                    rels[t].append(rel)
                mu = MUF * mu_rownorm(G)
                xp_, it, rel = joint(x0, torch.ones_like(x0), None, G, g, [GAMMA / mu] * G.shape[0], y, GAMMA)
                rows["proj"].append(Z.met(xp_, xs))
                its["proj"].append(it)
                rels["proj"].append(rel)
        res[cname] = dict(psnr={t: float(np.mean(v)) for t, v in rows.items()},
                          per_scene_s0={t: v[:len(X)] for t, v in rows.items()},
                          iters={t: [int(min(v)), int(max(v))] for t, v in its.items()},
                          max_rel_residual={t: float(max(v)) for t, v in rels.items()})
        Z.LOG(base, cname, {t: round(v, 3) for t, v in res[cname]["psnr"].items()}, "its", res[cname]["iters"],
              "rel", {t: f"{v:.1e}" for t, v in res[cname]["max_rel_residual"].items()})
        json.dump(res, open(f"{Z.OUT}/x35_{base}.json", "w"), indent=1)
Z.LOG("DONE", f"{time.time() - t0:.0f}s")
