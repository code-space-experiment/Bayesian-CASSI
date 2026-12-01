"""Standalone implementation of the measurement update with a calibrated error model (no dependency on any
reconstructor repository).  Needs only torch, numpy and scipy.

  load_calibration(path)        -> calibrated error model of one reconstructor (files cal_<name>.pt of this package)
  features(x0, xp, y, mask)     -> the five per-voxel features used by the variance predictor
  ErrorModel.variances(F)       -> isotropic (A) and calibrated per-voxel (B) error variances
  fuse(x0, d, K, G, g, R)       -> per-pixel update x0 + M G^T (G M G^T + R)^{-1} (g - G x0),  M_p = D_p^1/2 K D_p^1/2
  project(x, y, mask)           -> Euclidean projection onto {z : Phi z = y}
  camera(name)                  -> spectral response of the simulated cameras of the paper

Tensors are [N, 28, H, W] (scenes, bands, rows, columns), values in [0, 1].  The CASSI model is the shift-and-sum
simulation model (dispersion step of 2 pixels, 28 bands), as in the KAIST benchmark."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

NC, STEP = 28, 2
HERE = Path(__file__).parent


# ------------------------------------------------------------------ CASSI operator
def Phi(x, mask):
    """x [N,28,H,W], mask [H,W] -> snapshot [N,H,W+54]."""
    n, c, h, w = x.shape
    y = x.new_zeros(n, h, w + STEP * (c - 1))
    xm = x * mask
    for b in range(c):
        y[:, :, STEP * b:STEP * b + w] += xm[:, b]
    return y


def PhiT(y, mask):
    h, w = mask.shape
    return torch.stack([y[:, :, STEP * b:STEP * b + w] for b in range(NC)], 1) * mask


def project(x, y, mask):
    """Projection onto {z : Phi z = y} for an exact snapshot (Phi Phi^T is diagonal)."""
    dd = Phi(mask.expand(1, NC, *mask.shape), mask)
    return x + PhiT((y - Phi(x, mask)) / dd.clamp_min(1e-8), mask)


# ------------------------------------------------------------------ simulated cameras (rows sum to one)
def camera(name):
    b = torch.arange(NC, dtype=torch.float32)
    if name == "pan":
        return torch.full((1, NC), 1.0 / NC)
    if name == "rgb":        # three Gaussian bands (RGB in the paper)
        w = torch.stack([torch.exp(-0.5 * ((b - c) / 4.0) ** 2) for c in (22, 13, 4)])
        return w / w.sum(1, keepdim=True)
    if name == "pan_in2set":  # PAN' (the In2SET camera response)
        r = torch.from_numpy(np.load(HERE / "resp_in2set.npy")).float()[None]
        return r / r.sum()
    if name in ("rgbN", "ms"):  # NTIRE 2022 sensor responses
        return torch.from_numpy(np.load(HERE / f"resp_{name}.npy")).float()
    raise ValueError(name)


# ------------------------------------------------------------------ features (as in the paper, stored in float16)
def _box5(t):
    return F.avg_pool2d(F.pad(t, (2, 2, 2, 2), mode="reflect"), 5, 1)


@torch.no_grad()
def features(x0, xp, y, mask):
    """x0: reconstruction, xp: output of its previous stage, y: snapshot."""
    gh = F.pad(x0[..., 1:, :] - x0[..., :-1, :], (0, 0, 0, 1))
    gw = F.pad(x0[..., :, 1:] - x0[..., :, :-1], (0, 1, 0, 0))
    m4 = mask[None, None].expand_as(x0)
    f = dict(bright=torch.log(x0.clamp(min=0) + 1e-3),
             grad=torch.log(_box5(gh ** 2 + gw ** 2) + 1e-7),
             mask=m4.clone(),
             resid=torch.log(PhiT(y - Phi(x0, mask), mask).abs() + 1e-6),
             stage=torch.log((x0 - xp).abs() + 1e-6))
    return {k: v.half() for k, v in f.items()}


# ------------------------------------------------------------------ calibrated error model
class ErrorModel:
    def __init__(self, cal, device):
        self.c = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in cal.items()}
        for k in ("ll", "iso"):
            if isinstance(self.c.get(k), dict):
                self.c[k] = {a: (b.to(device) if torch.is_tensor(b) else b) for a, b in self.c[k].items()}
        self.KC, self.KA = self.c["KC"], self.c["KA"]

    def _score(self, Fm):
        c = self.c
        if c["B_kind"] == "B1":
            return Fm[c["B_feature"]].reshape(-1).double()
        X = torch.stack([Fm[k].reshape(-1) for k in c["features"]], 1).float()
        n, ch, h, w = Fm[c["features"][0]].shape
        b = torch.arange(ch, device=X.device).view(1, ch, 1, 1).expand(n, ch, h, w).reshape(-1)
        ll = c["ll"]
        Z = torch.cat([((X - ll["mu"]) / ll["sd"]).double(), F.one_hot(b, NC).double()], 1)
        return (Z @ ll["th"]).float().double()

    @torch.no_grad()
    def variances(self, Fm):
        """-> (isotropic variances vA, calibrated per-voxel variances vB), both [N,28,H,W]."""
        shp = Fm["bright"].shape
        vA = torch.full(shp, self.c["sigma2"], device=Fm["bright"].device)
        iso = self.c["iso"]
        vB = iso["vals"][torch.bucketize(self._score(Fm), iso["inner"])].float().view(shp)
        return vA, vB


def load_calibration(path, device="cpu"):
    return ErrorModel(torch.load(path, map_location="cpu", weights_only=False), device)


# ------------------------------------------------------------------ update
@torch.no_grad()
def fuse(x0, d, K, G, g, R):
    """Per-pixel update with M_p = D_p^1/2 K D_p^1/2 (K = None: identity).
    G [k,28] camera responses, g [N,k,H,W] camera images, R [k] noise variances."""
    sd = d.sqrt()
    U = sd[:, None] * G[None, :, :, None, None]
    KU = torch.einsum("cd,nkdhw->nkchw", K.float(), U) if K is not None else U
    S = torch.einsum("nkchw,njchw->nhwkj", U, KU).double()
    k = G.shape[0]
    jit = 1e-9 * S.diagonal(dim1=-2, dim2=-1).mean(-1)
    Rv = torch.as_tensor(R, device=x0.device, dtype=torch.float64).reshape(-1).expand(k)
    S = S + torch.diag_embed(Rv.expand(S.shape[:-1]) + jit[..., None])
    r = (g - torch.einsum("kc,nchw->nkhw", G, x0)).permute(0, 2, 3, 1)[..., None].double()
    z = torch.linalg.solve(S, r)[..., 0].float()
    return x0 + torch.einsum("nkchw,nhwk->nchw", sd[:, None] * KU, z)


def psnr(x, ref):
    """PSNR as in the KAIST benchmark code of MST (8-bit rounding, mean over bands)."""
    x, ref = (x * 256).round(), (ref * 256).round()
    mse = ((x - ref) ** 2).mean(dim=(-1, -2))
    return float((10 * torch.log10(255 * 255 / mse)).mean())
