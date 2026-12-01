"""Warps shared by fz_x14_reg.py and fz_x14_rivals.py (see fz_x14_reg.py)."""
import math

import torch
import torch.nn.functional as Fn

WARPS = [("t0", 0.0, 0.0), ("t0.25", 0.25, 0.0), ("t0.5", 0.5, 0.0), ("t1", 1.0, 0.0), ("t2", 2.0, 0.0),
         ("r0.5", 0.0, 0.5), ("r1", 0.0, 1.0)]


def warp(x, d, rot_deg, j):
    if d == 0 and rot_deg == 0:
        return x
    H, W = x.shape[-2:]
    th = 2 * math.pi * float(torch.rand(1, generator=torch.Generator().manual_seed(9900 + j)))
    a = math.radians(rot_deg)
    A = torch.tensor([[math.cos(a), -math.sin(a) * H / W, 2 * d * math.cos(th) / W],
                      [math.sin(a) * W / H, math.cos(a), 2 * d * math.sin(th) / H]], dtype=x.dtype, device=x.device)
    grid = Fn.affine_grid(A[None], list(x.shape), align_corners=False)
    return Fn.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
