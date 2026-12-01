"""FZ (frozen-only rewrite, 2026-10-28): shared helpers.  Inference only; run from the LRDUN root on 66.

Data
  kaist : results/AI/gt.pt 'kaist' (10 scenes), x* = clip(gt, 0, 1); backbone outputs results/AL/dump_<B>.pt.
  hv34  : Harvard crops of datasets/harvard_cal39_AJ/gtX.pt whose image is NOT one of the five AI dev images used for
          calibration (34 images x 3 crops = 102 crops); x* = clip(gt, 0, 1); backbone outputs results/FZ/dump_hv34_<B>.pt
          (fz_dump.py).  Neither the backbones (trained on CAVE) nor the calibration (5 AI dev images) saw these images.
Calibration
  Unchanged AL p1 rule (aj_calib.calibrate on the 37 AI dev crops, leave-one-image-out), recomputed in-process
  because the fitted variance model (not only its KAIST maps) is needed on new data.  Optionally on a subset of the
  five dev images (sensitivity).
Error models (all followed by the CASSI projection unless stated):
  A  constant variance, identity correlation          (vA, I)
  B  calibrated variance, identity correlation        (vB, I)      = diagonal model
  AT constant variance with the template              (vA, KA)
  C  calibrated variance with the template (ours)     (vB, KC)
Camera noise: 40 dB = sigma rms(Gx*) 1e-2 per camera; 'clean' uses the same fusion with a variance floor
  R = (1e-3 rms(g))^2 (60 dB below the camera signal) for EVERY model, because the noiseless per-pixel system is
  near singular when several cameras are stacked.
"""
import json
import sys
import time

import numpy as np
import scipy.io as sio
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "../experiments")
import aj_calib as AJ  # noqa: E402  (unchanged)
import ai_calib as AIc  # noqa: E402  (unchanged)
from ai_calib import NC, dev  # noqa: E402
from model.simu.physical_op import Phi, PhiT  # noqa: E402
from kp_utils import side_weights, psnr_paper  # noqa: E402
from kp_utils import sam, ssim  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
OUT = "../results/FZ"
MASK = torch.from_numpy(sio.loadmat("data/mask/simu/mask.mat")["mask"]).float().to(dev)[None]   # [1,H,W] as al_fuse
M4 = MASK.unsqueeze(1)
DD = Phi(M4.expand(1, NC, -1, -1).contiguous(), M4)
DEV_NAMES = ["imgf3", "imgf7", "imge1", "imge3", "img1"]


def LOG(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _resp():
    b = torch.arange(NC, dtype=torch.float32)
    rgbN = torch.from_numpy(np.load("../experiments/probeMM/rgb_ntire_28.npy")).float()
    ms6 = torch.from_numpy(np.load("../experiments/probeMM/ms_ntire_28.npy")).float()
    mono = rgbN.sum(0, keepdim=True)
    gauss = torch.exp(-0.5 * ((b - 13.5) / 5.0) ** 2)[None]
    R = {"pan": side_weights("pan"), "in2set": side_weights("in2set"), "rgbG": side_weights("rgb"),
         "rgbN": rgbN, "ms6": ms6, "mono": mono / mono.sum(), "gauss": gauss / gauss.sum()}
    return {k: v.to(dev) for k, v in R.items()}


RESP = _resp()


def hv34_index():
    X = torch.load("../datasets/harvard_cal39_AJ/gtX.pt", weights_only=False)
    names = [m["name"] for m in X["meta"]]
    keep = [i for i, n in enumerate(names) if n not in DEV_NAMES]
    assert len(set(names[i] for i in keep)) == 34, len(set(names[i] for i in keep))
    return X, keep, [names[i] for i in keep]


def load_set(base, name):
    """-> x* [N,28,H,W] cpu, x0, xp (cpu float32), scene ids (np)"""
    if name == "kaist":
        GT = torch.load("../results/AI/gt.pt", weights_only=False)
        D = torch.load(f"../results/AL/dump_{base}.pt", weights_only=False)["kaist"]
        X = GT["kaist"].float().clamp(0, 1)
        return X, D["x0"].float(), D["xp"].float(), np.arange(len(X))
    X, keep, names = hv34_index()
    D = torch.load(f"{OUT}/dump_hv34_{base}.pt", weights_only=False)
    u = sorted(set(names))
    return X["cal"][keep].float().clamp(0, 1), D["x0"].float(), D["xp"].float(), np.array([u.index(n) for n in names])


def calibrate(base, dev_images=None, log=LOG, dev_out=None):
    """AL p1 calibration (unchanged rule) on the AI dev crops of the listed dev images (default: all five).
    dev_out: optional dict(x0, xp) of backbone outputs on the 37 dev crops (e.g. under CASSI noise)."""
    GT = torch.load("../results/AI/gt.pt", weights_only=False)
    D = dev_out if dev_out is not None else torch.load(f"../results/AL/dump_{base}.pt", weights_only=False)["dev"]
    img = np.array([c["img"] for c in GT["meta"]])
    sel = np.arange(len(img)) if dev_images is None else np.where(np.isin(img, dev_images))[0]
    img = img[sel]
    gtd = GT["dev"].float().clamp(0, 1)[sel]
    Fd = AJ.features_lean(D["x0"][sel], D["xp"][sel], gtd, MASK)
    u = sorted(set(img.tolist()))
    if len(u) >= 2:
        folds = [(np.where(img != i)[0], np.where(img == i)[0]) for i in u]
    else:   # one image: no held-out fold exists; in-sample selection (reported as such)
        folds = [(np.arange(len(img)), np.arange(len(img)))]
    scene = np.array([u.index(i) for i in img])
    cal = AJ.calibrate(Fd, folds, scene, False, log)
    del Fd
    torch.cuda.empty_cache()
    return cal


@torch.no_grad()
def variances(cal, X, X0, XP, chunk=8):
    """vA, vB on a set (cpu float32), computed in chunks."""
    vA, vB = [], []
    for s in range(0, len(X), chunk):
        F = AIc.features(X0[s:s + chunk], XP[s:s + chunk], X[s:s + chunk], MASK, None)
        vA.append(cal["A"].v(F).float().cpu())
        vB.append(cal["B"].v(F).float().cpu())
        del F
    return torch.cat(vA), torch.cat(vB)


@torch.no_grad()
def fuse(x0, d, K, G, g, Rg):
    """ai_calib.fuse (per-pixel exact update), Rg may be a per-camera vector [k] (block-diagonal R)."""
    sd = d.sqrt()
    U = sd[:, None] * G[None, :, :, None, None]
    KU = torch.einsum("cd,nkdhw->nkchw", K, U) if K is not None else U
    S = torch.einsum("nkchw,njchw->nhwkj", U, KU).double()
    k = G.shape[0]
    jit = 1e-9 * S.diagonal(dim1=-2, dim2=-1).mean(-1)
    Rv = torch.as_tensor(Rg, device=dev, dtype=torch.float64).reshape(-1).expand(k)
    S = S + torch.diag_embed(Rv.expand(S.shape[:-1]) + jit[..., None])
    r = (g - torch.einsum("kc,nchw->nkhw", G, x0)).permute(0, 2, 3, 1)[..., None].double()
    z = torch.linalg.solve(S, r)[..., 0].float()
    return x0 + torch.einsum("nkchw,nhwk->nchw", sd[:, None] * KU, z)


def reproj(x, y):
    return x + PhiT((y - Phi(x, M4)) / DD.clamp_min(1e-8), M4)


def cameras(parts, xg, noise, seed_base, j):
    """stacked responses G, observation g, per-camera noise variance vector."""
    G = torch.cat([RESP[p] for p in parts], 0)
    gs, R = [], []
    for pi, p in enumerate(parts):
        gc = torch.einsum("kc,nchw->nkhw", RESP[p], xg)
        rms = float(gc.pow(2).mean().sqrt())
        if noise == "clean":
            R += [(1e-3 * rms) ** 2] * RESP[p].shape[0]
        else:
            snr, s = noise.split("/s")
            sig = rms * 10 ** (-float(snr.replace("dB", "")) / 20)
            gen = torch.Generator(device=dev).manual_seed(seed_base + 1000 * int(s) + 10 * pi + j)
            gc = gc + sig * torch.randn(gc.shape, device=dev, generator=gen)
            R += [sig ** 2] * RESP[p].shape[0]
        gs.append(gc)
    return G, torch.cat(gs, 1), R


@torch.no_grad()
def cs_inject(x0, G, g):
    """component-substitution / global-regression detail injection (GSA-type, known response):
    x = x0 + B (g - G x0), B = Cov(x0, Gx0) Cov(Gx0)^-1 estimated over the pixels of this image."""
    I = torch.einsum("kc,nchw->nkhw", G, x0)
    xf = x0[0].reshape(NC, -1).double()
    If = I[0].reshape(G.shape[0], -1).double()
    xc, Ic = xf - xf.mean(1, keepdim=True), If - If.mean(1, keepdim=True)
    Cxi = xc @ Ic.t() / xc.shape[1]
    Cii = Ic @ Ic.t() / xc.shape[1] + 1e-12 * torch.eye(G.shape[0], device=dev, dtype=torch.float64)
    B = (Cxi @ torch.linalg.inv(Cii)).float()
    return x0 + torch.einsum("ck,nkhw->nchw", B, g - I)


@torch.no_grad()
def brovey(x0, G, g):
    I = torch.einsum("kc,nchw->nkhw", G, x0)
    return x0 * (g / I.clamp_min(1e-6))


def met(x, xs, full=False):
    p = psnr_paper(x[0], xs[0])
    if not full:
        return p
    return dict(psnr=p, ssim=ssim(x, xs), sam=sam(x, xs))


# ------------------------------------------------------------------ features from the ACTUAL measurement (10-28 fix)
@torch.no_grad()
def features_y(x0, xp, gt, y, mask):
    """= ai_calib.features, except that the residual feature uses the measurement y the backbone actually received
    (ai_calib.features rebuilds y = Phi(gt), which is only right for noiseless CASSI).  gt enters only through the
    calibration target e.  x0, xp, gt: [N,28,H,W]; y: [N,H,W+54]; mask: [1,H,W]."""
    import torch.nn.functional as Fn
    m4 = mask.unsqueeze(1)
    out = {}
    for j in range(len(x0)):
        x = x0[j:j + 1].to(dev).float()
        t = gt[j:j + 1].to(dev).float()
        yj = y[j:j + 1].to(dev).float()
        gh = Fn.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))
        gw = Fn.pad(x[..., :, 1:] - x[..., :, :-1], (0, 1, 0, 0))
        f = dict(e=x - t, bright=torch.log(x.clamp(min=0) + 1e-3), grad=torch.log(AIc.box5(gh ** 2 + gw ** 2) + 1e-7),
                 mask=m4.expand_as(x).clone(), resid=torch.log(PhiT(yj - Phi(x, m4), m4).abs() + 1e-6),
                 stage=torch.log((x - xp[j:j + 1].to(dev).float()).abs() + 1e-6))
        for k, v in f.items():
            out.setdefault(k, []).append(v if k == "e" else v.half())
    return {k: torch.cat(v) for k, v in out.items()}


def calibrate_y(dev_x0, dev_xp, dev_y, log=LOG):
    """AL p1 rule on the 37 AI dev crops with features from the given measurements (e.g. noisy CASSI)."""
    GT = torch.load("../results/AI/gt.pt", weights_only=False)
    img = np.array([c["img"] for c in GT["meta"]])
    gtd = GT["dev"].float().clamp(0, 1)
    Fd = None
    for j in range(len(gtd)):
        f = features_y(dev_x0[j:j + 1], dev_xp[j:j + 1], gtd[j:j + 1], dev_y[j:j + 1], MASK)
        if Fd is None:
            Fd = {k: torch.empty((len(gtd),) + tuple(v.shape[1:]), dtype=v.dtype, device=v.device) for k, v in f.items()}
        for k, v in f.items():
            Fd[k][j] = v[0]
    u = sorted(set(img.tolist()))
    folds = [(np.where(img != i)[0], np.where(img == i)[0]) for i in u]
    cal = AJ.calibrate(Fd, folds, np.array([u.index(i) for i in img]), False, log)
    del Fd
    torch.cuda.empty_cache()
    return cal


@torch.no_grad()
def variances_y(cal, X, X0, XP, Y, mask=None, chunk=8):
    mask = MASK if mask is None else mask
    vA, vB = [], []
    for s in range(0, len(X), chunk):
        F = features_y(X0[s:s + chunk], XP[s:s + chunk], X[s:s + chunk], Y[s:s + chunk], mask)
        vA.append(cal["A"].v(F).float().cpu())
        vB.append(cal["B"].v(F).float().cpu())
        del F
    return torch.cat(vA), torch.cat(vB)
