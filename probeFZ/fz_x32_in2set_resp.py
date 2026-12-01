"""FZ X32 (2026-11-05): In2SET-9 told the actual side-camera response through its own response input.
Same as fz_x7_rivals (in2set part: KAIST x10, responses rescaled to its total gain 19.686) except that the network's
response argument is the response that forms the side image, instead of its training curve.  Clean and 20 dB x 3
seeds (seed 9900 + 1000 s + j, as fz_x12).  ADRNN-XST with PhiP = response is in fz_x31 eval of the released weights.
Run (cwd external/In2SET_code): python fz_x32_in2set_resp.py -> results/FZ/x32_in2set_resp.json"""
import glob
import json
import os

import numpy as np
import scipy.io as sio
import torch

ROOT = os.path.expanduser("~/kp_root")
os.chdir(f"{ROOT}/external/In2SET_code")
import sys  # noqa: E402
sys.path.insert(0, ".")
from net import PGU  # noqa: E402
from physical_model import get_AAt_dual, get_cameraSpectralResponse_cuda  # noqa: E402


def psnr_paper(img, ref):
    img, ref = (img * 256).round(), (ref * 256).round()
    return (10 * torch.log10(255 * 255 / ((img - ref) ** 2).mean(dim=(-1, -2)))).mean().item()


class Option:
    batch_size = 1


NC = 28
dual_A, dual_At, shift, shift_back = get_AAt_dual(Option())
resp = get_cameraSpectralResponse_cuda()
GAIN = float(resp.sum())
m = sio.loadmat("./data/mask_3d_shift.mat")["mask_3d_shift"]
Phi_batch = torch.from_numpy(np.transpose(m, [2, 0, 1])).expand([1, 28, 256, 310]).cuda().float()
model = PGU(num_iterations=9, physical_operator=(dual_A, dual_At, shift, shift_back)).cuda()
model.load_state_dict(torch.load("../in2set9_unzip/In2SET_9stg.pth", map_location="cpu", weights_only=True), strict=True)
model.eval()
K = [torch.from_numpy(sio.loadmat(f)["img"]).float().permute(2, 0, 1).clamp(0, 1)
     for f in sorted(glob.glob(f"{ROOT}/LRDUN/data/simu/*.mat"))]
b = torch.arange(NC, dtype=torch.float32)
rgbN = torch.from_numpy(np.load(f"{ROOT}/experiments/probeMM/rgb_ntire_28.npy")).float()
r_in = torch.from_numpy(np.load(f"{ROOT}/experiments/in2set_resp.npy")).float().flatten()
RESP = {"pan": torch.ones(NC), "in2set": r_in, "mono": rgbN.sum(0), "gauss": torch.exp(-0.5 * ((b - 13.5) / 5.0) ** 2)}
RESP = {k: v / v.sum() for k, v in RESP.items()}
print("resp shape", tuple(resp.shape), "gain", GAIN, flush=True)
res = dict(gain=GAIN, resp_shape=list(resp.shape))
with torch.no_grad():
    for rname, w in RESP.items():
        wt = (w * GAIN).cuda()
        r_arg = wt.reshape(resp.shape).to(resp.dtype)
        for told in (False, True):
            for snr in (None, 20):
                vals = []
                for s in (range(3) if snr else [0]):
                    ps = []
                    for j, x in enumerate(K):
                        x = x[None].cuda()
                        y = dual_A(x).clone()
                        y2 = (x * wt[None, :, None, None]).sum(1)
                        if snr:
                            gen = torch.Generator(device="cuda").manual_seed(9900 + 1000 * s + j)
                            y2 = y2 + float(y2.pow(2).mean().sqrt()) * 10 ** (-snr / 20) * torch.randn(
                                y2.shape, device="cuda", generator=gen)
                        y[:, :, 310:] = y2
                        ps.append(psnr_paper(model(y, (Phi_batch, r_arg if told else resp))[0], x[0]))
                    vals.append(float(np.mean(ps)))
                key = f"{rname}/{'told' if told else 'train_resp'}/{snr or 'clean'}"
                res[key] = float(np.mean(vals))
                print(key, round(res[key], 2), flush=True)
json.dump(res, open(f"{ROOT}/results/FZ/x32_in2set_resp.json", "w"), indent=1)
