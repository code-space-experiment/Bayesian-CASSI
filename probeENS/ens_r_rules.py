"""ENS-R1 (2026-11-01): truth-free combination rules for the six released
backbones, evaluated on KAIST (evaluation only), with Harvard (hv34, dev) as the only place where hyperparameters
are chosen.  Input: ../results/ENS_robust/cache_<split>.pt (ens_r_cache.py).
Configurations: P0 CASSI only (projected x0), P1 PAN clean posterior, P2 RGB_N clean posterior.
Rules (all followed by the CASSI projection with the test measurement y):
  single_<b>   each backbone alone
  GLSH         fixed GLS weights fitted on hv34 (per-crop trace-normalised Gram; = ENS-B Hrob), control
  NCH          N-cornered hat per scene: pairwise mean square differences D_bc = s_b + s_c (least squares, s >= 0),
               weights a_b = (1/s_b) / sum(1/s), s floored at f * mean(s)
  NCHp<P>f<f>  the same per P x P pixel patch (all bands); (P, f) chosen on hv34 (mean PSNR), per configuration
  IV           per-voxel inverse calibrated prior variance a_b = (1/vB_b) / sum(1/vB)
  OBSR         per-scene GLS on the test-time residual Gram  <y - Phi x0_b, y - Phi x0_c>  (+1e-3 ridge)
  OBSG         (P1, P2) per-scene GLS on the camera residual Gram <g - G x0_b, g - G x0_c> (+1e-3 ridge)
  OBSRG        sum of both Grams
Run (LRDUN root on 66): python ../experiments/probeENS/ens_r_rules.py -> ../results/ENS_robust/r1.json"""
import itertools
import json
import sys

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
from fz_common import dev  # noqa: E402

OUT = "../results/ENS_robust"
CF = ["P0", "P1", "P2"]
CAMP = {"P1": ["pan"], "P2": ["rgbN"]}
PS = [8, 16, 32, 64]
FL = [0.01, 0.05, 0.2]
NB = 6
SUBSETS = [list(s) for r in range(1, NB + 1) for s in itertools.combinations(range(NB), r)]
PAIRS = [(b, c) for b in range(NB) for c in range(b + 1, NB)]
A = torch.zeros(len(PAIRS), NB, dtype=torch.float64)
for i, (b, c) in enumerate(PAIRS):
    A[i, b] = A[i, c] = 1


def nnls_pairs(Dv):
    """Dv [M,15] -> s [M,6] >= 0 minimising ||A s - D||, exact by enumerating the free sets."""
    Dv = Dv.double()
    best, bres = torch.zeros(Dv.shape[0], NB, dtype=torch.float64, device=Dv.device), \
        (Dv ** 2).sum(1)  # s = 0
    Ad = A.to(Dv.device)
    for S in SUBSETS:
        As = Ad[:, S]
        sol = torch.linalg.lstsq(As, Dv.t()).solution.t()       # [M,|S|]
        ok = (sol >= 0).all(1)
        s = torch.zeros_like(best)
        s[:, S] = sol
        res = ((s @ Ad.t() - Dv) ** 2).sum(1)
        upd = ok & (res < bres - 1e-30)
        best[upd], bres[upd] = s[upd], res[upd]
    return best


def nch_weights(P, patch, floor):
    """P [6,C,H,W] -> weights [6,1,H,W] (patch=None: one weight per scene)."""
    C, H, W = P.shape[1:]
    D = torch.stack([((P[b] - P[c]) ** 2).mean(0) for b, c in PAIRS])      # [15,H,W]
    if patch is None:
        Dv = D.mean((1, 2))[None]
    else:
        Dp = Fn.avg_pool2d(D[None], patch, patch, ceil_mode=True)[0]
        hp, wp = Dp.shape[1:]
        Dv = Dp.reshape(len(PAIRS), -1).t()
    s = nnls_pairs(Dv)
    s = torch.maximum(s, floor * s.mean(1, keepdim=True).clamp_min(1e-20))
    w = (1 / s) / (1 / s).sum(1, keepdim=True)                          # [M,6]
    if patch is None:
        return w[0].float()[:, None, None, None].expand(NB, 1, H, W)
    w = w.t().reshape(NB, 1, hp, wp).float()
    return w.repeat_interleave(patch, 2).repeat_interleave(patch, 3)[..., :H, :W]


def gls(Q, ridge=1e-3):
    Q = Q.double() + ridge * Q.diagonal().mean() * torch.eye(NB, dtype=torch.float64, device=Q.device)
    w = torch.linalg.solve(Q, torch.ones(NB, 1, dtype=Q.dtype, device=Q.device))[:, 0]
    return (w / w.sum()).float()


def gram(R):
    R = R.reshape(NB, -1).double()
    return R @ R.t()


def combine(P, w, y):
    """w [6] or [6,1|C,H,W]"""
    if w.dim() == 1:
        x = torch.einsum("b,bchw->chw", w, P)
    else:
        x = (w * P).sum(0)
    return Z.reproj(x[None], y)


def load(split):
    C = torch.load(f"{OUT}/cache_{split}.pt", weights_only=False, mmap=True)
    return C


def per_crop(C, j, k):
    xs = C["X"][j:j + 1].float().to(dev)
    P = C[k][j].float().to(dev)
    return xs, P


def glsh_weights(Ch):
    W = {}
    for k in CF:
        Q = torch.zeros(NB, NB, dtype=torch.float64)
        for j in range(len(Ch["X"])):
            xs, P = per_crop(Ch, j, k)
            Qj = gram(P - xs).cpu()
            Q += Qj / Qj.trace()
        W[k] = gls(Q, ridge=0.0).to(dev)
    return W


@torch.no_grad()
def evaluate(C, k, rules, WG, idx=None):
    """-> dict rule -> list of per-crop PSNR."""
    out = {r: [] for r in rules}
    idx = range(len(C["X"])) if idx is None else idx
    for j in idx:
        xs, P = per_crop(C, j, k)
        y = Z.Phi(xs, Z.M4)
        X0 = C["X0"][j].float().to(dev)
        rr = torch.stack([Z.PhiT(y - Z.Phi(X0[b:b + 1], Z.M4), Z.M4)[0] for b in range(NB)])   # back-projected
        res_raw = torch.stack([(y - Z.Phi(X0[b:b + 1], Z.M4))[0] for b in range(NB)])
        if k in CAMP:
            G, g, _ = Z.cameras(CAMP[k], xs, "clean", 0, j)
            rg = torch.stack([(g - torch.einsum("kc,nchw->nkhw", G, X0[b:b + 1]))[0] for b in range(NB)])
        for r in rules:
            if r.startswith("single_"):
                x = Z.reproj(P[int(r[7:])][None], y)
            elif r == "GLSH":
                x = combine(P, WG[k], y)
            elif r == "NCH":
                x = combine(P, nch_weights(P, None, 0.05), y)
            elif r.startswith("NCHp"):
                p, f = r[4:].split("f")
                x = combine(P, nch_weights(P, int(p), float(f)), y)
            elif r == "IV":
                V = C["V"][j].float().to(dev).clamp_min(1e-10)
                x = combine(P, (1 / V) / (1 / V).sum(0, keepdim=True), y)
            elif r == "OBSR":
                x = combine(P, gls(gram(res_raw)), y)
            elif r == "OBSG":
                x = combine(P, gls(gram(rg)), y)
            elif r == "OBSRG":
                Qr, Qg = gram(res_raw), gram(rg)
                x = combine(P, gls(Qr / Qr.trace() + Qg / Qg.trace()), y)
            out[r].append(Z.met(x, xs))
        del rr
    return out


def main():
    Ch = load("hv")
    WG = glsh_weights(Ch)
    Z.LOG("GLSH weights", {k: v.cpu().numpy().round(3).tolist() for k, v in WG.items()})
    grid = [f"NCHp{p}f{f}" for p in PS for f in FL]
    base = [f"single_{b}" for b in range(NB)] + ["GLSH", "NCH", "IV", "OBSR"]
    res = {"bases": Ch["bases"], "GLSH_weights": {k: v.cpu().tolist() for k, v in WG.items()}}
    sel = {}
    for k in CF:
        rules = base + grid + (["OBSG", "OBSRG"] if k in CAMP else [])
        rh = evaluate(Ch, k, rules, WG)
        mh = {r: float(np.mean(v)) for r, v in rh.items()}
        sel[k] = max(grid, key=lambda r: mh[r])
        res.setdefault("hv", {})[k] = mh
        Z.LOG("hv", k, {r: round(v, 3) for r, v in mh.items()}, "selected", sel[k])
    res["selected"] = sel
    del Ch
    for split in ("dev", "kaist"):
        C = load(split)
        for k in CF:
            rules = base + grid + (["OBSG", "OBSRG"] if k in CAMP else [])
            rk = evaluate(C, k, rules, WG)
            res.setdefault(split, {})[k] = {r: float(np.mean(v)) for r, v in rk.items()}
            if split == "kaist":
                res.setdefault("kaist_per_scene", {})[k] = {r: [round(p, 3) for p in v] for r, v in rk.items()}
            Z.LOG(split, k, {r: round(float(np.mean(v)), 3) for r, v in rk.items()})
        json.dump(res, open(f"{OUT}/r1.json", "w"), indent=1)
        del C
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
