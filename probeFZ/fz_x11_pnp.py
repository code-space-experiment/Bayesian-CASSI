"""FZ X11: a reusable fusion baseline of the plug-and-play family, warm-started from a frozen backbone output.
PnP-CASSI (ao_pnp.py, unchanged functions: DataStep, cnn_denoise, tv_denoise, side_obs, mu_rownorm, band_windows,
HSI-SDeCNN weights sha256-checked) with the stacked data step H = [Phi; sqrt(mu) G], the AO main-row settings for side
cameras (no acceleration, CNN sigma 10/255, TV 130/255, clip, gamma 0.01, scale 1, mu row-normalised x 1), and
  x(start) = x0 of the frozen backbone instead of Phi^T y.
Pre-registered variants (both reported):
  sched : the AO schedule from k = 83 (first CNN iteration) to k = 121 (39 iterations: CNN at the official k, TV else)
  cnn20 : 20 iterations, HSI-SDeCNN at every iteration
Output: the last data step (as the AO main rows with an auxiliary camera) and the last denoised iterate.
Noiseless cameras pan / rgb (= rgbG) / in2set, KAIST x10, x* = clip(gt, 0, 1).
Run (LRDUN root): python ../experiments/probeFZ/fz_x11_pnp.py <B> -> results/FZ/x11_<B>.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

base = sys.argv[1]
sys.path.insert(0, "../experiments")
import ao_pnp as AO  # noqa: E402

AO.ROOT = Path("..").resolve()
AO.WEIGHT = Path("../external/pnp_cassi/deep_denoiser.pth").resolve()
AO.OPTS.update(accel=False, cnn_sigma=10.0, clip=True, tv_weight=130.0)
dev = AO.dev
m = AO.load_mask()
net = AO.load_denoiser()
win = AO.band_windows()
names, gts = AO.load_kaist()
X0 = torch.load(f"../results/AL/dump_{base}.pt", weights_only=False)["kaist"]["x0"].double()
CNN = AO.gap_cnn_iters()


def warm(x0, y, g, ds, ks, all_cnn):
    x = x0.clone()
    y1, g1 = torch.zeros_like(y), torch.zeros_like(g)
    xd = x
    for k in ks:
        y1 = y1 + (y - AO.Phi(x, m)) if AO.OPTS["accel"] else y
        g1 = g1 + (g - torch.einsum("kc,chw->khw", ds.G, x)) if AO.OPTS["accel"] else g
        xd = ds(x, y1, g1)
        x = AO.cnn_denoise(net, xd, win) if (all_cnn or k in CNN) else AO.tv_denoise(xd, AO.OPTS["tv_weight"] / 255., 5)
        x = x.clamp(0, 1)
    return x, xd


res = dict(base=base, variants={"sched": "k=83..121 official schedule", "cnn20": "20 x CNN"})
with torch.no_grad():
    for cam in ("pan", "rgb", "in2set"):
        for var, ks, allc in (("sched", range(83, 122), False), ("cnn20", range(20), True)):
            rows = dict(x0=[], data=[], den=[], sec=[])
            for j, gt in enumerate(gts):
                xs = gt.clamp(0, 1)
                y = AO.Phi(xs, m)
                G, g = AO.side_obs(cam, xs, j, None)
                ds = AO.DataStep(m, G, AO.mu_rownorm(m, G), gamma=0.01)
                x0 = X0[j].to(dev)
                torch.cuda.synchronize(); t = time.time()
                x, xd = warm(x0, y, g, ds, ks, allc)
                torch.cuda.synchronize()
                rows["sec"].append(time.time() - t)
                rows["x0"].append(AO.psnr_paper(x0.float(), xs.float()))
                rows["data"].append(AO.psnr_paper(xd.float(), xs.float()))
                rows["den"].append(AO.psnr_paper(x.float(), xs.float()))
            res[f"{cam}/{var}"] = rows
            print(base, cam, var, {k: round(float(np.mean(v)), 3) for k, v in rows.items()}, flush=True)
json.dump(res, open(f"../results/FZ/x11_{base}.json", "w"), indent=1)
print("DONE", flush=True)
