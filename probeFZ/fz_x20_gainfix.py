"""FZ X20 (2026-11-01): camera-gain correction, rerun with the noise weight of the observed
image and applied to every method.
The side image is g = c (G x + n), c = 1 + e, n with variance R0 (seed base 9100, 40 dB x 3, as fz_x3 (d)).
  ours <B>  (LRDUN root): our update with the online gain c_hat = <g, G x_p> / <G x_p, G x_p> (x_p: CASSI projection of
            x0), using g / c_hat and the noise weight of the observed image divided by c_hat^2, i.e. c^2 R0 / c_hat^2.
            Models A and C; PAN, PAN', RGB.                                           -> results/FZ/x20_<B>.json
  adrnn     (cwd external/adrnn_xst): ADRNN-XST flat PAN at 40 dB, side image divided by the same c_hat as ours
            (per scene and seed, from results/FZ/x16_SSR.json, i.e. SSR-L's projected output).
                                                                                       -> results/FZ/x20_adrnn.json
  in2set    (any cwd): In2SET-9 PAN' at 40 dB, the same correction (c_hat of camera 'in2set' from x16_SSR.json).
                                                                                       -> results/FZ/x20_in2set.json
c_hat depends only on the side image and the projected reconstruction, not on the noise weight, so the X16 estimates
are reused for the two networks."""
import glob
import json
import os
import sys

import numpy as np
import scipy.io as sio
import torch

part = sys.argv[1]
ROOT = os.path.expanduser("~/kp_root")
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
GAINS = [-0.10, -0.05, 0.0, 0.05, 0.10]
SEEDS = ["40dB/s0", "40dB/s1", "40dB/s2"]
EST = json.load(open(f"{ROOT}/results/FZ/x16_SSR.json"))["est"]


def chat(cam, e, s):
    """c_hat per scene (list of 10) for camera cam, gain e, seed index s, from SSR-L."""
    return [x["gain"][0] for x in EST[f"gain/{cam}/{e:+.2f}/40dB/s{s}"]]


def psnr_paper(img, ref):
    img, ref = (img * 256).round(), (ref * 256).round()
    mse = ((img - ref) ** 2).mean(dim=(-1, -2))
    return (10 * torch.log10(255 * 255 / mse)).mean().item()


def kaist():
    return [torch.from_numpy(sio.loadmat(f)["img"]).float().permute(2, 0, 1).clamp(0, 1)
            for f in sorted(glob.glob(f"{ROOT}/LRDUN/data/simu/*.mat"))]


res = dict(part=part, gain={})
if part == "ours":
    base = sys.argv[2]
    sys.path.insert(0, "../experiments/probeFZ")
    import fz_common as Z  # noqa: E402
    cal = Z.calibrate(base, log=lambda *a: None)
    X, X0, XP, _ = Z.load_set(base, "kaist")
    vA, vB = Z.variances(cal, X, X0, XP)
    MODELS = {"A": (vA, None), "C": (vB, cal["KC"])}
    res["base"] = base
    with torch.no_grad():
        for cam in ("pan", "in2set", "rgbG"):
            for e in GAINS:
                acc = {m: [] for m in MODELS}
                for s in SEEDS:
                    for j in range(len(X)):
                        xs, x0 = X[j:j + 1].to(dev), X0[j:j + 1].to(dev)
                        y = Z.Phi(xs, Z.M4)
                        xp = Z.reproj(x0, y)
                        G, g, R = Z.cameras([cam], xs, s, 9100, j)
                        c = 1 + e
                        g = g * c
                        hp = torch.einsum("kc,nchw->nkhw", G, xp)
                        ch = float((g * hp).sum() / (hp * hp).sum())
                        Ro = [r * c ** 2 / ch ** 2 for r in R]
                        for m, (v, K) in MODELS.items():
                            acc[m].append(Z.met(Z.reproj(Z.fuse(x0, v[j:j + 1].to(dev), K, G, g / ch, Ro), y), xs))
                res["gain"][f"{cam}/{e:+.2f}"] = {m: float(np.mean(v)) for m, v in acc.items()}
                print(base, cam, e, {m: round(float(np.mean(v)), 3) for m, v in acc.items()}, flush=True)
    out = f"{ROOT}/results/FZ/x20_{base}.json"

elif part == "adrnn":
    K = kaist()
    src = open(f"{ROOT}/experiments/eval_adrnn.py", encoding="utf-8").read()
    src = src[:src.index("mask = torch.from_numpy(sio.loadmat(mask_path)")]
    for old, new in [("meas_p = gt.sum(1)", "meas_p = (gt * WRESP[None, :, None, None]).sum(1)"),
                     ("manual_seed(1000 * seed + 200 + len(ps))", "manual_seed(SEED_BASE + 1000 * seed + len(ps))"),
                     ("torch.randn(meas_p.shape, device=dev, generator=g)",
                      "torch.randn(meas_p.shape, device=dev, generator=g)\n        meas_p = meas_p * (1 + GAIN) / CHAT[seed][len(ps)]")]:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    tmp = "/tmp/fz_truth_dummy"
    os.makedirs(tmp, exist_ok=True)
    sys.argv = ["eval_adrnn.py", tmp, f"{ROOT}/LRDUN/data/mask/simu/mask.mat"]
    ns = {"__name__": "eval_adrnn_partial"}
    exec(compile(src, "eval_adrnn.py", "exec"), ns)
    mask = torch.from_numpy(sio.loadmat(f"{ROOT}/LRDUN/data/mask/simu/mask.mat")["mask"]).float().to(dev)
    ns["truths"] = [x[None].to(dev) for x in K]
    ns.update(WRESP=torch.ones(28, device=dev), SEED_BASE=9100)
    for e in GAINS:
        ns.update(GAIN=e, CHAT={s: chat("pan", e, s) for s in range(3)})
        res["gain"][f"{e:+.2f}"] = float(np.mean([ns["run"](mask, pan_snr=40, quiet=True, seed=s) for s in range(3)]))
        print("adrnn corrected gain", e, round(res["gain"][f"{e:+.2f}"], 3), flush=True)
    out = f"{ROOT}/results/FZ/x20_adrnn.json"

elif part == "in2set":
    K = kaist()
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
    with torch.no_grad():
        for e in GAINS:
            v = []
            for s in range(3):
                ch = chat("in2set", e, s)
                ps = []
                for j, x in enumerate(K):
                    x = x[None].cuda()
                    y = dual_A(x).clone()
                    y2 = y[:, :, 310:]
                    gen = torch.Generator(device="cuda").manual_seed(9100 + 1000 * s + j)
                    sig = float(y2.pow(2).mean().sqrt()) * 10 ** (-40 / 20)
                    y[:, :, 310:] = (y2 + sig * torch.randn(y2.shape, device="cuda", generator=gen)) * (1 + e) / ch[j]
                    ps.append(psnr_paper(model(y, (Phi_batch, resp))[0], x[0]))
                v.append(float(np.mean(ps)))
            res["gain"][f"{e:+.2f}"] = float(np.mean(v))
            print("in2set corrected gain", e, round(res["gain"][f"{e:+.2f}"], 3), flush=True)
    out = f"{ROOT}/results/FZ/x20_in2set.json"

json.dump(res, open(out, "w"), indent=1)
print("DONE", out, flush=True)
