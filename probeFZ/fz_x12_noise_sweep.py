"""FZ X12 (2026-10-28): side-camera noise sweep, ours vs dual-camera networks, KAIST x10.
Camera noise: white Gaussian, sigma = rms(g) 10^(-SNR/20), SNR in 20..50 dB, 3 seeds, the side image only (CASSI noiseless).
  part ours  (cwd LRDUN root):  python fz_x12_noise_sweep.py ours <B>     frozen backbone + A / C (+projection),
             cameras pan (flat) and in2set (PAN'), camera noise known to the update  -> results/FZ/x12_ours_<B>.json
  part adrnn (cwd external/adrnn_xst): python fz_x12_noise_sweep.py adrnn   official eval run(mask, pan_snr, seed)
             (flat PAN = band sum, its own seeds)                                      -> results/FZ/x12_adrnn.json
  part in2set (cwd external/In2SET_code): python fz_x12_noise_sweep.py in2set  its own response, noise on y2 only
             (seed 9900 + 1000 s + j)                                                  -> results/FZ/x12_in2set.json
Neither network was trained with side-camera noise; they receive no noise level (they have no input for it)."""
import glob
import json
import os
import sys

import numpy as np
import scipy.io as sio
import torch

part = sys.argv[1]
ROOT = os.path.expanduser("~/kp_root")
SNRS = [20, 25, 30, 35, 40, 45, 50]
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def psnr_paper(img, ref):
    img, ref = (img * 256).round(), (ref * 256).round()
    return (10 * torch.log10(255 * 255 / ((img - ref) ** 2).mean(dim=(-1, -2)))).mean().item()


res = dict(part=part, snrs=SNRS)
if part == "ours":
    base = sys.argv[2]
    sys.path.insert(0, f"{ROOT}/experiments/probeFZ")
    import fz_common as Z  # noqa: E402
    cal = Z.calibrate(base, log=lambda *a: None)
    X, X0, XP, _ = Z.load_set(base, "kaist")
    vA, vB = Z.variances(cal, X, X0, XP)
    with torch.no_grad():
        for cam in ("pan", "in2set"):
            for snr in SNRS:
                rows = {"A": [], "C": []}
                for s in range(3):
                    for j in range(len(X)):
                        xs, x0 = X[j:j + 1].to(dev), X0[j:j + 1].to(dev)
                        y = Z.Phi(xs, Z.M4)
                        G, g, R = Z.cameras([cam], xs, f"{snr}dB/s{s}", 9900, j)
                        for t, (v, K) in {"A": (vA, None), "C": (vB, cal["KC"])}.items():
                            rows[t].append(Z.met(Z.reproj(Z.fuse(x0, v[j:j + 1].to(dev), K, G, g, R), y), xs))
                res[f"{cam}/{snr}"] = {t: float(np.mean(v)) for t, v in rows.items()}
                Z.LOG(base, cam, snr, res[f"{cam}/{snr}"])
    out = f"{ROOT}/results/FZ/x12_ours_{base}.json"
elif part == "adrnn":
    src = open(f"{ROOT}/experiments/eval_adrnn.py", encoding="utf-8").read()
    src = src[:src.index("mask = torch.from_numpy(sio.loadmat(mask_path)")]
    sys.argv = ["eval_adrnn.py", f"{ROOT}/LRDUN/data/simu", f"{ROOT}/LRDUN/data/mask/simu/mask.mat"]
    ns = {"__name__": "eval_adrnn_partial"}
    exec(compile(src, "eval_adrnn.py", "exec"), ns)
    mask = torch.from_numpy(sio.loadmat(f"{ROOT}/LRDUN/data/mask/simu/mask.mat")["mask"]).float().to(dev)
    res["clean"] = ns["run"](mask, pan_snr=None, quiet=True)
    for snr in SNRS:
        res[f"pan/{snr}"] = float(np.mean([ns["run"](mask, pan_snr=snr, quiet=True, seed=s) for s in range(3)]))
        print("adrnn", snr, res[f"pan/{snr}"], flush=True)
    out = f"{ROOT}/results/FZ/x12_adrnn.json"
else:
    os.chdir(f"{ROOT}/external/In2SET_code")
    sys.path.insert(0, ".")
    from net import PGU  # noqa: E402
    from physical_model import get_AAt_dual, get_cameraSpectralResponse_cuda  # noqa: E402

    class Option:
        batch_size = 1
    dual_A, dual_At, shift, shift_back = get_AAt_dual(Option())
    resp = get_cameraSpectralResponse_cuda()
    m = sio.loadmat("./data/mask_3d_shift.mat")["mask_3d_shift"]
    Phi_batch = torch.from_numpy(np.transpose(m, [2, 0, 1])).expand([1, 28, 256, 310]).cuda().float()
    model = PGU(num_iterations=9, physical_operator=(dual_A, dual_At, shift, shift_back)).cuda()
    model.load_state_dict(torch.load("../in2set9_unzip/In2SET_9stg.pth", map_location="cpu", weights_only=True), strict=True)
    model.eval()
    K = [torch.from_numpy(sio.loadmat(f)["img"]).float().permute(2, 0, 1).clamp(0, 1)
         for f in sorted(glob.glob(f"{ROOT}/LRDUN/data/simu/*.mat"))]
    with torch.no_grad():
        def one(snr, s):
            ps = []
            for j, x in enumerate(K):
                x = x[None].cuda()
                y = dual_A(x).clone()
                if snr is not None:
                    y2 = y[:, :, 310:]
                    gen = torch.Generator(device="cuda").manual_seed(9900 + 1000 * s + j)
                    sig = float(y2.pow(2).mean().sqrt()) * 10 ** (-snr / 20)
                    y[:, :, 310:] = y2 + sig * torch.randn(y2.shape, device="cuda", generator=gen)
                ps.append(psnr_paper(model(y, (Phi_batch, resp))[0], x[0]))
            return float(np.mean(ps))
        res["clean"] = one(None, 0)
        for snr in SNRS:
            res[f"in2set/{snr}"] = float(np.mean([one(snr, s) for s in range(3)]))
            print("in2set", snr, res[f"in2set/{snr}"], flush=True)
    out = f"{ROOT}/results/FZ/x12_in2set.json"
json.dump(res, open(out, "w"), indent=1)
print("DONE", flush=True)
