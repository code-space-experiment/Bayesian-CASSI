"""Evaluate the released ADRNN-XST checkpoint (Dong et al., TIP 2025; github ShawnDong98/ADRNN-XST) on our KAIST x10
protocol, following its own test_simu.py: shift-then-mask measurement with the 3-D shifted TSA mask (step 2), PAN =
plain band sum (its gen_meas_torch_batch, no noise), EMA weights, its own torch_psnr (x256 round, peak 255, band mean).
fvcore / torch_ema are not installed on the servers, so the config is rebuilt with a minimal attribute-dict and the EMA
shadow parameters are copied by hand.
Run from the ADRNN-XST repo root:  python eval_adrnn.py <KAIST truth dir> <simulation mask.mat> [pan_snr]"""
import glob
import os
import sys
import types

import numpy as np
import scipy.io as sio
import torch
import yaml

root = os.getcwd()
sys.path.insert(0, root)


class CN(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


def merge(dst, src):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            merge(dst[k], v)
        else:
            dst[k] = CN(v) if isinstance(v, dict) else v


# defaults.py with the fvcore-based CfgNode replaced by CN
src = open(os.path.join(root, "csi/config/defaults.py"), encoding="utf-8").read()
src = src.replace("from .config import CfgNode as CN", "")
ns = {"CN": CN}
exec(compile(src, "defaults.py", "exec"), ns)
cfg = ns["_C"]
merge(cfg, yaml.safe_load(open(os.path.join(root, "configs/adrnn_xst.yaml"))))

# import the architecture package without csi/__init__ side effects needing fvcore
_box = types.ModuleType("box")   # python-box is only used by the training data loader
_box.Box = CN
sys.modules.setdefault("box", _box)
for name in ("fvcore", "fvcore.nn", "fvcore.common", "fvcore.common.config", "torch_ema"):   # profiling / training only
    _m = types.ModuleType(name)
    _m.__getattr__ = lambda attr: None
    sys.modules.setdefault(name, _m)
for name in ("csi", "csi.config"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["csi"].__path__ = [os.path.join(root, "csi")]
from csi.architectures.adrnn_xst import ADRNN_XST  # noqa: E402
from csi.metrics.metrics import torch_psnr, torch_ssim  # noqa: E402

dev = "cuda"
truth_dir, mask_path = sys.argv[1], sys.argv[2]
pan_snr = float(sys.argv[3]) if len(sys.argv) > 3 else None
model = ADRNN_XST(cfg).to(dev).eval()
st = torch.load("checkpoints/adrnn_xst.pth", map_location=dev)
model.load_state_dict(st["model"])
shadow = st["ema"]["shadow_params"]
params = [p for p in model.parameters() if p.requires_grad]
assert len(shadow) == len(params), (len(shadow), len(params))
with torch.no_grad():
    for p, s in zip(params, shadow):
        p.copy_(s)
print("params (M):", sum(p.numel() for p in model.parameters()) / 1e6, flush=True)

nC, step, H, W = 28, 2, 256, 256
truths = [torch.from_numpy(sio.loadmat(f)["img"]).float().permute(2, 0, 1)[None].to(dev)
          for f in sorted(glob.glob(os.path.join(truth_dir, "*.mat")))]
MODE = os.environ.get("ADRNN_MODE", "")   # '' | 'gst' (100 real-mask crops) | 'cassi_noise'


def run(mask, cassi_snr=None, pan_snr=pan_snr, quiet=False, seed=0):
    phi = torch.zeros(1, nC, H, W + (nC - 1) * step, device=dev)                   # 3-D shifted mask
    for c in range(nC):
        phi[0, c, :, step * c: step * c + W] = mask
    ps, ss = [], []
    with torch.no_grad():
      for gt in truths:
        sh = torch.zeros(1, nC, H, W + (nC - 1) * step, device=dev)
        for c in range(nC):
            sh[:, c, :, step * c: step * c + W] = gt[:, c]
        meas_c = (phi * sh).sum(1)
        if cassi_snr is not None:
            g0 = torch.Generator(device=dev).manual_seed(1000 * seed + 100 + len(ps))
            meas_c = meas_c + meas_c.pow(2).mean().sqrt() * 10 ** (-cassi_snr / 20) * torch.randn(meas_c.shape, device=dev, generator=g0)
        meas_h = torch.stack([meas_c[:, :, step * c: step * c + W] for c in range(nC)], 1)
        meas_p = gt.sum(1)
        if pan_snr is not None:
            g = torch.Generator(device=dev).manual_seed(1000 * seed + 200 + len(ps))
            meas_p = meas_p + meas_p.pow(2).mean().sqrt() * 10 ** (-pan_snr / 20) * torch.randn(meas_p.shape, device=dev, generator=g)
        data = {"hsi": gt, "MeasC": meas_c, "MeasH": meas_h, "mask": phi, "PhiC": phi, "MeasP": meas_p,
                "PhiP": torch.ones(1, nC, H, W, device=dev)}
        out = model(data)
        out = out[-1] if isinstance(out, (list, tuple)) else out
        ps.append(float(torch_psnr(out[0], gt[0])))
        ss.append(float(torch_ssim(out[0], gt[0])))   # its torch_ssim takes [28, H, W]
    if not quiet:
        print("per-scene PSNR:", " ".join(f"{v:.2f}" for v in ps))
        print(f"ADRNN-XST KAIST x10: PSNR {np.mean(ps):.2f}  SSIM {np.mean(ss):.4f}"
              + (f"  (PAN SNR {pan_snr:g} dB)" if pan_snr else "") + (f"  (CASSI SNR {cassi_snr:g} dB)" if cassi_snr else ""), flush=True)
    return float(np.mean(ps))


mask = torch.from_numpy(sio.loadmat(mask_path)["mask"]).float().to(dev)          # 256 x 256
if MODE == "gst":   # GST protocol, same 100 crops (seed 0) as our diag_crossmask.py gst
    real = torch.from_numpy(sio.loadmat(os.environ["REAL_MASK"])["mask"]).float().to(dev)
    g2 = torch.Generator().manual_seed(0)
    vals = []
    for k in range(100):
        i, j = (int(v) for v in torch.randint(0, 660 - 256 + 1, (2,), generator=g2))
        vals.append(run(real[i:i + 256, j:j + 256].contiguous(), quiet=True))
    base = run(mask, quiet=True)
    print(f"ADRNN-XST GST 100 crops {np.mean(vals):.2f} +- {np.std(vals):.2f} (train mask {base:.2f}, drop {base - np.mean(vals):.2f})")
elif MODE == "table":   # same conditions and seeds as eval_uni_robust.py
    import json
    real = torch.from_numpy(sio.loadmat(os.environ["REAL_MASK"])["mask"]).float().to(dev)
    g2 = torch.Generator().manual_seed(0)
    crops = []
    for k in range(100):
        i, j = (int(v) for v in torch.randint(0, 660 - 256 + 1, (2,), generator=g2))
        crops.append(real[i:i + 256, j:j + 256].contiguous())
    r = {"clean_pan": run(mask, pan_snr=None, quiet=True)}
    for snr in (40, 30):
        v = [run(mask, cassi_snr=snr, pan_snr=None, quiet=True, seed=sd) for sd in range(3)]
        r[f"cassi{snr}"], r[f"cassi{snr}_sd"] = float(np.mean(v)), float(np.std(v))
    v = [run(mask, pan_snr=30, quiet=True, seed=sd) for sd in range(3)]
    r["side30"], r["side30_sd"] = float(np.mean(v)), float(np.std(v))
    v = [run(c, pan_snr=None, quiet=True) for c in crops]
    r["mask"], r["mask_sd"] = float(np.mean(v)), float(np.std(v))
    r["mask_noise30"] = float(np.mean([run(c, cassi_snr=30, pan_snr=None, quiet=True, seed=0) for c in crops[:20]]))
    print("ADRNN-XST", " ".join(f"{k} {v:.2f}" for k, v in r.items()), flush=True)
    json.dump(r, open("adrnn_table.json", "w"), indent=1)
elif MODE == "cassi_noise":
    for snr in (50, 40, 35, 30):
        run(mask, cassi_snr=snr)
else:
    run(mask)
