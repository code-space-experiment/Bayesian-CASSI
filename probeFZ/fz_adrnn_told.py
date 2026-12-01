"""ADRNN-XST (released weights) on KAIST with the actual side-camera response given through its PhiP input.
  python fz_adrnn_told.py eval released <out.json>      (cwd: the ADRNN-XST repository)
Eval (KAIST x10, its torch_psnr): flat PAN clean and 20..50 dB x 3 seeds; PAN', mono, gauss clean and at 20 dB."""
import json
import math
import os
import sys
import time

import numpy as np
import scipy.io as sio
import torch

ROOT = os.path.expanduser("~/kp_root")
mode = sys.argv[1]
src = open(f"{ROOT}/experiments/eval_adrnn.py", encoding="utf-8").read()
src = src[:src.index("MODE = os.environ")]
ARGS = sys.argv[2:]
sys.argv = ["eval_adrnn.py", f"{ROOT}/LRDUN/data/simu", f"{ROOT}/LRDUN/data/mask/simu/mask.mat"]
ns = {"__name__": "eval_adrnn_partial"}
exec(compile(src, "eval_adrnn.py", "exec"), ns)
model, truths, torch_psnr, torch_ssim = ns["model"], ns["truths"], ns["torch_psnr"], ns["torch_ssim"]
dev, nC, step, H, W = "cuda", 28, 2, 256, 256

mask = torch.from_numpy(sio.loadmat(f"{ROOT}/LRDUN/data/mask/simu/mask.mat")["mask"]).float().to(dev)
phi = torch.zeros(1, nC, H, W + (nC - 1) * step, device=dev)
for c in range(nC):
    phi[0, c, :, step * c: step * c + W] = mask

b = torch.arange(nC, dtype=torch.float32)
r_in = torch.from_numpy(np.load(f"{ROOT}/experiments/in2set_resp.npy")).float().flatten()
mono = torch.from_numpy(np.load(f"{ROOT}/experiments/probeMM/rgb_ntire_28.npy")).float().sum(0)
gauss = torch.exp(-0.5 * ((b - 13.5) / 5.0) ** 2)
RESP = {k: (nC * v / v.sum()).to(dev) for k, v in
        {"pan": torch.ones(nC), "in2set": r_in, "mono": mono, "gauss": gauss}.items()}   # flat -> ones


def measure(gt, resp, snr, gen):
    sh = torch.zeros(1, nC, H, W + (nC - 1) * step, device=dev)
    for c in range(nC):
        sh[:, c, :, step * c: step * c + W] = gt[:, c]
    meas_c = (phi * sh).sum(1)
    meas_h = torch.stack([meas_c[:, :, step * c: step * c + W] for c in range(nC)], 1)
    w = RESP[resp]
    meas_p = (gt * w[None, :, None, None]).sum(1)
    if snr is not None:
        meas_p = meas_p + meas_p.pow(2).mean().sqrt() * 10 ** (-snr / 20) * torch.randn(meas_p.shape, device=dev,
                                                                                        generator=gen)
    return {"hsi": gt, "MeasC": meas_c, "MeasH": meas_h, "mask": phi, "PhiC": phi, "MeasP": meas_p,
            "PhiP": w[None, :, None, None].expand(1, nC, H, W).contiguous()}


if True:
    ck, out_json = ARGS[0], ARGS[1]
    if ck != "released":
        st = torch.load(ck, map_location=dev)
        params = [p for p in model.parameters() if p.requires_grad]
        with torch.no_grad():
            for p, s in zip(params, st["ema"]):
                p.copy_(s.to(dev))
    model.eval()

    def score(resp, snr, seed):
        ps = []
        with torch.no_grad():
            for j, gt in enumerate(truths):
                gen = torch.Generator(device=dev).manual_seed(1000 * seed + 200 + j)
                out = model(measure(gt, resp, snr, gen))
                out = out[-1] if isinstance(out, (list, tuple)) else out
                ps.append(float(torch_psnr(out[0], gt[0])))
        return float(np.mean(ps))

    res = dict(ckpt=ck)
    for resp in ["pan", "in2set", "mono", "gauss"]:
        res[f"{resp}/clean"] = score(resp, None, 0)
        snrs = [20, 25, 30, 35, 40, 45, 50] if resp == "pan" else [20]
        for snr in snrs:
            res[f"{resp}/{snr}"] = float(np.mean([score(resp, snr, s) for s in range(3)]))
        print(resp, {k: round(v, 2) for k, v in res.items() if k.startswith(resp)}, flush=True)
    json.dump(res, open(out_json, "w"), indent=1)
