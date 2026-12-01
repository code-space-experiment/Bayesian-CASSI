"""Shared helpers: band count, side-camera responses, metrics (as in the MST evaluation code)."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

NC = 28


def side_weights(kind):
    """Side-camera spectral response (k x 28, rows sum to 1).  'pan': flat; 'in2set': the In2SET camera response;
    'rgb': three Gaussian bands centred at bands 22 / 13 / 4 (sigma 4 bands)."""
    if kind == "pan":
        return torch.full((1, NC), 1.0 / NC)
    if kind == "in2set":
        r = torch.from_numpy(np.load(Path(__file__).with_name("in2set_resp.npy"))).float()[None]
        return r / r.sum()
    b = torch.arange(NC, dtype=torch.float32)
    wm = torch.stack([torch.exp(-0.5 * ((b - c) / 4.0) ** 2) for c in (22, 13, 4)])
    return wm / wm.sum(1, keepdim=True)


def psnr_paper(img, ref):
    img = (img * 256).round()
    ref = (ref * 256).round()
    mse = ((img - ref) ** 2).mean(dim=(-1, -2))
    return (10 * torch.log10(255 * 255 / mse)).mean().item()


def _gauss_win(c, size=11, sigma=1.5):
    g = torch.exp(-((torch.arange(size, dtype=torch.float32) - size // 2) ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    w = (g[:, None] @ g[None, :])[None, None]
    return w.expand(c, 1, size, size).contiguous()


def ssim(a, b):
    w = _gauss_win(a.shape[1]).to(a.device)
    c = a.shape[1]
    m1, m2 = Fn.conv2d(a, w, padding=5, groups=c), Fn.conv2d(b, w, padding=5, groups=c)
    s1 = Fn.conv2d(a * a, w, padding=5, groups=c) - m1 ** 2
    s2 = Fn.conv2d(b * b, w, padding=5, groups=c) - m2 ** 2
    s12 = Fn.conv2d(a * b, w, padding=5, groups=c) - m1 * m2
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return float((((2 * m1 * m2 + C1) * (2 * s12 + C2)) / ((m1 ** 2 + m2 ** 2 + C1) * (s1 + s2 + C2))).mean())


def sam(x, ref):
    num = (x * ref).sum(1)
    den = x.norm(dim=1) * ref.norm(dim=1)
    ok = den > 0
    return float(torch.rad2deg(torch.arccos((num[ok] / den[ok]).clamp(-1, 1))).mean())
