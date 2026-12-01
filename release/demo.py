"""One-minute demo: apply the calibrated update to a released reconstructor on the KAIST scenes.

Inputs
  --cal   cal_<B>.pt of this package (e.g. cal_SSR.pt)
  --rec   reconstructor outputs on the ten KAIST scenes: a .pt file with tensors x0 and xp of shape [10,28,256,256]
          (final output and output of the previous stage, from the released weights; see aj_dump.py)
  --gt    folder with the KAIST test scenes scene01.mat ... scene10.mat (variable 'img', 256x256x28), as distributed
          with TSA-Net / MST, or a .pt file with a [10,28,256,256] tensor
  --mask  simulation aperture mask.mat (variable 'mask', 256x256), as distributed with TSA-Net / MST
  --camera pan | pan_in2set | rgb | rgbN | ms   (noiseless camera, as in Table 1)
Prints the mean PSNR of the reconstructor alone, with the isotropic update, and with the structured update; for SSR-L
and PAN this is the CASSI-only and PAN entries of Table 1 (40.47 and 44.75 dB)."""
import argparse
from pathlib import Path

import scipy.io as sio
import torch

import kp_model as K

ap = argparse.ArgumentParser()
ap.add_argument("--cal", required=True)
ap.add_argument("--rec", required=True)
ap.add_argument("--gt", required=True)
ap.add_argument("--mask", required=True)
ap.add_argument("--camera", default="pan")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args()
dev = a.device

if a.gt.endswith(".pt"):
    GT = torch.load(a.gt, weights_only=False)
    GT = (GT["kaist"] if isinstance(GT, dict) else GT).float()
else:
    GT = torch.stack([torch.from_numpy(sio.loadmat(str(Path(a.gt) / f"scene{j:02d}.mat"))["img"]).permute(2, 0, 1)
                      for j in range(1, 11)]).float()
GT = GT.clamp(0, 1)
R = torch.load(a.rec, weights_only=False)
R = R.get("kaist", R)
X0, XP = R["x0"].float(), R["xp"].float()
mask = torch.from_numpy(sio.loadmat(a.mask)["mask"]).float().to(dev)
model = K.load_calibration(a.cal, dev)
G = K.camera(a.camera).to(dev)

res = {"reconstructor alone": [], "isotropic update": [], "structured update": []}
for j in range(len(GT)):
    xs, x0, xp = GT[j:j + 1].to(dev), X0[j:j + 1].to(dev), XP[j:j + 1].to(dev)
    y = K.Phi(xs, mask)                                   # noiseless snapshot
    g = torch.einsum("kc,nchw->nkhw", G, xs)              # noiseless camera image
    Rg = [(1e-3 * float(g[:, i].pow(2).mean().sqrt())) ** 2 for i in range(G.shape[0])]   # variance floor
    vA, vB = model.variances(K.features(x0, xp, y, mask))
    res["reconstructor alone"].append(K.psnr(x0[0], xs[0]))
    res["isotropic update"].append(K.psnr(K.project(K.fuse(x0, vA, None, G, g, Rg), y, mask)[0], xs[0]))
    res["structured update"].append(K.psnr(K.project(K.fuse(x0, vB, model.KC, G, g, Rg), y, mask)[0], xs[0]))
print(f"{model.c['reconstructor']}, camera {a.camera}, KAIST mean PSNR (dB):")
for k, v in res.items():
    print(f"  {k:20s} {sum(v) / len(v):.2f}")
