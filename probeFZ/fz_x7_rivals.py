"""FZ X7 / X2 rivals: released dual-camera networks under side-camera responses they were or were not trained on.
Inference only, official weights, official forward code (imported / exec'd unchanged except the side image line).

  python fz_x7_rivals.py adrnn   (cwd = external/adrnn_xst)
  python fz_x7_rivals.py in2set  (cwd = external/In2SET_code)

Responses (all 28-band, rescaled to the total gain each network was trained with: ADRNN-XST sum 28 = plain band sum,
In2SET sum 19.686 = its cameraSpectralResponse):  pan (flat), in2set (In2SET curve), mono (sum of NTIRE RGB curves),
gauss (Gaussian at band 13.5, sigma 5).  Sets: KAIST x10 (LRDUN data/simu, x* = clip(img, 0, 1)) and hv34 (102 crops).
Metric: psnr_paper (x256 round, band mean) on the raw output against x*; SSIM / SAM as fz_common.
-> results/FZ/x7_<net>.json, outputs for the trained response kept as results/FZ/out_<net>_<set>.pt
"""
import glob
import json
import os
import sys

import numpy as np
import scipy.io as sio
import torch

NET = sys.argv[1]
ROOT = os.path.expanduser("~/kp_root")
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
NC = 28


def responses():
    sys.path.insert(0, f"{ROOT}/experiments")
    b = torch.arange(NC, dtype=torch.float32)
    rgbN = torch.from_numpy(np.load(f"{ROOT}/experiments/probeMM/rgb_ntire_28.npy")).float()
    r_in = torch.from_numpy(np.load(f"{ROOT}/experiments/in2set_resp.npy")).float().flatten()
    R = {"pan": torch.ones(NC), "in2set": r_in, "mono": rgbN.sum(0), "gauss": torch.exp(-0.5 * ((b - 13.5) / 5.0) ** 2)}
    return {k: v / v.sum() for k, v in R.items()}


def psnr_paper(img, ref):
    img, ref = (img * 256).round(), (ref * 256).round()
    mse = ((img - ref) ** 2).mean(dim=(-1, -2))
    return (10 * torch.log10(255 * 255 / mse)).mean().item()


def sets():
    K = [torch.from_numpy(sio.loadmat(f)["img"]).float().permute(2, 0, 1).clamp(0, 1)
         for f in sorted(glob.glob(f"{ROOT}/LRDUN/data/simu/*.mat"))]
    X = torch.load(f"{ROOT}/datasets/harvard_cal39_AJ/gtX.pt", weights_only=False)
    dev5 = ["imgf3", "imgf7", "imge1", "imge3", "img1"]
    keep = [i for i, m in enumerate(X["meta"]) if m["name"] not in dev5]
    return {"kaist": torch.stack(K), "hv34": X["cal"][keep].float().clamp(0, 1)}


RESP = responses()
S = sets()


def _gauss_win(ch, ws=11, sigma=1.5):   # = kp_utils (copied: that module needs the LRDUN root on the path)
    import math
    g = torch.tensor([math.exp(-(x - ws // 2) ** 2 / (2 * sigma ** 2)) for x in range(ws)])
    g = (g / g.sum())[:, None]
    return (g @ g.t()).float()[None, None].expand(ch, 1, ws, ws).contiguous().to(dev)


def ssim(a, b):
    import torch.nn.functional as Fn
    w = _gauss_win(a.shape[1])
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

if NET == "adrnn":
    src = open(f"{ROOT}/experiments/eval_adrnn.py", encoding="utf-8").read()   # function version (run())
    src = src[:src.index("mask = torch.from_numpy(sio.loadmat(mask_path)")]
    src = src.replace("meas_p = gt.sum(1)", "meas_p = (gt * WRESP[None, :, None, None]).sum(1)")
    src = src.replace("ps.append(float(torch_psnr(out[0], gt[0])))", "ps.append(float(torch_psnr(out[0], gt[0]))); OUTS.append(out.detach().float())")
    assert "WRESP" in src and "OUTS" in src
    tmp = "/tmp/fz_truth_dummy"
    os.makedirs(tmp, exist_ok=True)
    sys.argv = ["eval_adrnn.py", tmp, f"{ROOT}/LRDUN/data/mask/simu/mask.mat"]
    ns = {"__name__": "eval_adrnn_partial"}
    exec(compile(src, "eval_adrnn.py", "exec"), ns)
    mask = torch.from_numpy(sio.loadmat(f"{ROOT}/LRDUN/data/mask/simu/mask.mat")["mask"]).float().to(dev)
    GAIN = 28.0

    def forward(Xset, w):
        ns["truths"] = [x[None].to(dev) for x in Xset]
        ns["WRESP"] = (w * GAIN).to(dev)
        ns["OUTS"] = []
        ns["run"](mask, quiet=True)
        return torch.cat(ns["OUTS"]).cpu()
    trained = "pan"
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
    GAIN = float(resp.sum())

    @torch.no_grad()
    def forward(Xset, w):
        outs = []
        for x in Xset:
            x = x[None].cuda()
            y = dual_A(x).clone()
            y[:, :, 310:] = (x * (w * GAIN).cuda()[None, :, None, None]).sum(1)
            outs.append(model(y, (Phi_batch, resp)).float().cpu())
        return torch.cat(outs)
    trained = "in2set"

res = dict(net=NET, gain=GAIN, trained_response=trained)
with torch.no_grad():
    for sname, Xset in S.items():
        for rname, w in RESP.items():
            if sname == "hv34" and rname not in (trained, "pan", "in2set"):
                continue
            O = forward(Xset, w)
            rows = [dict(psnr=psnr_paper(O[j].to(dev), Xset[j].to(dev)),
                         ssim=ssim(O[j:j + 1].to(dev), Xset[j:j + 1].to(dev)),
                         sam=sam(O[j:j + 1].to(dev), Xset[j:j + 1].to(dev))) for j in range(len(Xset))]
            res[f"{sname}/{rname}"] = dict(mean={k: float(np.mean([r[k] for r in rows])) for k in rows[0]},
                                           psnr=[r["psnr"] for r in rows])
            print(NET, sname, rname, json.dumps(res[f"{sname}/{rname}"]["mean"]), flush=True)
            if rname == trained:
                torch.save(O, f"{ROOT}/results/FZ/out_{NET}_{sname}.pt")
json.dump(res, open(f"{ROOT}/results/FZ/x7_{NET}.json", "w"), indent=1)
print("DONE", flush=True)
