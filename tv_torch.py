"""Torch port of skimage 0.24 restoration.denoise_tv_chambolle(image, weight, eps=2e-4, max_num_iter, channel_axis=-1)
for a (C, H, W) tensor: each channel is denoised separately by _denoise_tv_chambolle_nd (2-D), with its own stopping
test, exactly as the skimage loop over channels.  float64.  Checked against skimage by tv_torch_check.py (2026-11-09)."""
import torch


@torch.no_grad()
def _tv2d(image, weight, eps, max_num_iter):
    p = torch.zeros((2,) + image.shape, dtype=image.dtype, device=image.device)
    g = torch.zeros_like(p)
    d = torch.zeros_like(image)
    out = image
    i = 0
    E_init = E_previous = None
    while i < max_num_iter:
        if i > 0:
            d = -p.sum(0)
            d[1:, :] += p[0, :-1, :]
            d[:, 1:] += p[1, :, :-1]
            out = image + d
        else:
            out = image
        E = (d ** 2).sum()
        g[0, :-1, :] = out[1:, :] - out[:-1, :]
        g[1, :, :-1] = out[:, 1:] - out[:, :-1]
        norm = torch.sqrt((g ** 2).sum(0))[None]
        E = E + weight * norm.sum()
        tau = 1.0 / 4.0
        norm = norm * (tau / weight) + 1.0
        p = (p - tau * g) / norm
        E = E / float(image.numel())
        if i == 0:
            E_init = E
            E_previous = E
        else:
            if torch.abs(E_previous - E) < eps * E_init:
                break
            E_previous = E
        i += 1
    return out


@torch.no_grad()
def denoise_tv_chambolle(x, weight=0.1, max_num_iter=200, eps=2.0e-4):
    """x: (C, H, W) float64 tensor (channel first; skimage call used channel_axis=-1 on the H, W, C array)."""
    return torch.stack([_tv2d(x[c], weight, eps, max_num_iter) for c in range(x.shape[0])])
