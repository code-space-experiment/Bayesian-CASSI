"""E1 (): controlled covariance model with KNOWN S.
Per backbone: true S_p = D_p^1/2 G* D_p^1/2 with D = calibrated variance map vB on KAIST and G* = unit-diagonal uncentred
second moment of the KAIST whitened errors (test-set template).  Models: A (vA, I), B (vB, I), AT (vA, KA), C (vB, KC) and
the fixed path M_t = vB^1/2 [(1-t) G* + t I] vB^1/2.  Cameras pan / rgbG / three at 40 / 20 dB with
R = (rms(G x*) 10^(-SNR/20))^2.  Exact per-pixel quantities summed over pixels and scenes:
excess = tr(D V_S D^T), bound_cam = 2 lmax(C_M)[l - KL(V_S||V_M)], bound_free = 2 lmax(M) l, ideal gain I_G, tr S.
Non-Gaussian check (first backbone only): Laplace draws with the same second moments.
Run (LRDUN root on 66): python ../experiments/probeFZ/fz_e1_controlled.py <B> -> results/FZ/e1_<B>.json"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
import ai_calib as AIc  # noqa: E402
from fz_common import dev, LOG  # noqa: E402

base = sys.argv[1]
MC = "--mc" in sys.argv
CAMS = {"pan": ["pan"], "rgbG": ["rgbG"], "three": ["rgbN", "ms6", "pan"]}
SNRS = [40, 20]
TS = [round(0.1 * i, 1) for i in range(11)]
NC = Z.NC
DT = torch.float64


def logdet(A):
    return torch.linalg.slogdet(A)[1]


def kl(A, B):
    """KL(N(0,A)||N(0,B)) batched"""
    n = A.shape[-1]
    return 0.5 * (torch.linalg.solve(B, A).diagonal(dim1=-2, dim2=-1).sum(-1) - n + logdet(B) - logdet(A))


@torch.no_grad()
def quantities(S, M, G, R):
    """S, M [p,n,n]; G [k,n]; R [k] -> dict of per-pixel sums"""
    Rm = torch.diag(R)
    GS, GM = G[None] @ S, G[None] @ M
    VS, VM = GS @ G.T[None] + Rm, GM @ G.T[None] + Rm
    KS = torch.linalg.solve(VS, GS).transpose(-1, -2)
    KM = torch.linalg.solve(VM, GM).transpose(-1, -2)
    D = KM - KS
    exc = (D @ VS @ D.transpose(-1, -2)).diagonal(dim1=-2, dim2=-1).sum(-1)
    CM = M - KM @ GM
    CM = 0.5 * (CM + CM.transpose(-1, -2))
    ell = kl(S, M)
    klv = kl(VS, VM)
    lcm = torch.linalg.eigvalsh(CM)[:, -1]
    lm = torch.linalg.eigvalsh(M)[:, -1]
    ig = (KS @ GS).diagonal(dim1=-2, dim2=-1).sum(-1)          # tr(S G^T V^-1 G S)
    b_cam = 2 * lcm * (ell - klv)
    b_free = 2 * lm * ell
    return dict(excess=float(exc.sum()), bound_cam=float(b_cam.sum()), bound_free=float(b_free.sum()),
                ideal=float(ig.sum()), trS=float(S.diagonal(dim1=-2, dim2=-1).sum()), ell=float(ell.sum()),
                viol_cam=int((exc > b_cam * (1 + 1e-9) + 1e-30).sum()), viol_free=int((b_cam > b_free * (1 + 1e-9) + 1e-30).sum()),
                pix_ok_cam=int((b_cam <= ig).sum()), pix_ok_free=int((b_free <= ig).sum()), npix=int(len(S)))


def add(acc, d):
    for k, v in d.items():
        acc[k] = acc.get(k, 0) + v


t0 = time.time()
cal = Z.calibrate(base, log=lambda *a: None)
X, X0, XP, _ = Z.load_set(base, "kaist")
vA, vB = Z.variances(cal, X, X0, XP)
E = (X - X0).to(dev)
Gstar = AIc.estimate_K0(E, vB.to(dev)).double()
I = torch.eye(NC, device=dev, dtype=DT)
TM = {"A": ("vA", I), "B": ("vB", I), "AT": ("vA", cal["KA"].double()), "C": ("vB", cal["KC"].double())}
TM.update({f"t{t}": ("vB", (1 - t) * Gstar + t * I) for t in TS})
res = dict(base=base, Gstar_eig=[float(x) for x in torch.linalg.eigvalsh(Gstar)[[0, -1]]], cells={})
for j in range(len(X)):
    xs = X[j:j + 1].to(dev)
    sv = {"vA": vA[j].to(dev).double().permute(1, 2, 0).reshape(-1, NC).sqrt(),
          "vB": vB[j].to(dev).double().permute(1, 2, 0).reshape(-1, NC).sqrt()}
    for cname, parts in CAMS.items():
        G = torch.cat([Z.RESP[p] for p in parts], 0).double()
        rms2 = []
        for p in parts:
            gc = torch.einsum("kc,nchw->nkhw", Z.RESP[p], xs)
            rms2 += [float(gc.pow(2).mean())] * Z.RESP[p].shape[0]
        for snr in SNRS:
            R = torch.tensor(rms2, device=dev, dtype=DT) * 10 ** (-snr / 10)
            for s in range(0, sv["vB"].shape[0], 4096):
                sdS = sv["vB"][s:s + 4096]
                S = sdS[:, :, None] * Gstar[None] * sdS[:, None, :]
                for m, (vk, K) in TM.items():
                    sd = sv[vk][s:s + 4096]
                    M = sd[:, :, None] * K[None] * sd[:, None, :]
                    add(res["cells"].setdefault(f"{cname}/{snr}/{m}", {}), quantities(S, M, G, R))
    LOG(base, "scene", j, round(time.time() - t0))

if MC:   # non-Gaussian check: scene 0, 1000 random pixels, pan 40 dB, model B, Laplace draws
    gen = torch.Generator(device=dev).manual_seed(11)
    idx = torch.randperm(sv["vB"].shape[0], generator=gen, device=dev)[:1000]
    xs = X[0:1].to(dev)
    sdS = vB[0].to(dev).double().permute(1, 2, 0).reshape(-1, NC).sqrt()[idx]
    S = sdS[:, :, None] * Gstar[None] * sdS[:, None, :]
    M = sdS[:, :, None] * I[None] * sdS[:, None, :]
    G = Z.RESP["pan"].double()
    R = torch.tensor([float(torch.einsum("kc,nchw->nkhw", Z.RESP["pan"], xs).pow(2).mean())], device=dev, dtype=DT) * 1e-4
    q = quantities(S, M, G, R)
    L = torch.linalg.cholesky(S)
    KS = torch.linalg.solve(G[None] @ S @ G.T[None] + torch.diag(R), G[None] @ S).transpose(-1, -2)
    KM = torch.linalg.solve(G[None] @ M @ G.T[None] + torch.diag(R), G[None] @ M).transpose(-1, -2)
    lap = torch.distributions.Laplace(torch.tensor(0., device=dev, dtype=DT), torch.tensor(2 ** -0.5, device=dev, dtype=DT))
    diffs = []
    for _ in range(4):
        u = lap.sample((1000, NC, 1000))                       # [p, n, draws], unit variance
        e = L @ u
        nz = lap.sample((1000, 1, 1000)) * R.sqrt()
        r = G[None] @ e + nz
        rM = ((e - KM @ r) ** 2).sum(1).mean(-1)
        rS = ((e - KS @ r) ** 2).sum(1).mean(-1)
        diffs.append(float((rM - rS).sum()))
    res["mc"] = dict(exact_excess=q["excess"], mc_excess=float(np.mean(diffs)), mc_batches=diffs)
json.dump(res, open(f"{Z.OUT}/e1_{base}.json", "w"), indent=1)
LOG("DONE", base, f"{time.time() - t0:.0f}s")
