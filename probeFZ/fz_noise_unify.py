"""FZ noise unification (2026-11-01): rerun the methods whose side-camera noise was drawn with
their own seeds, so that every method receives the same noise images as our update.
Our update (fz_common.cameras): noise = rms(g) 10^(-SNR/20) * randn(shape [1,1,H,W], CUDA generator seeded
SEED_BASE + 1000 s + 10 pi + j), pi = 0 for one camera; In2SET (fz_x12, fz_fill_table1) and TVDS already use it.
  adrnn   (cwd external/adrnn_xst): ADRNN-XST flat PAN, SNR 20..50 dB x 3 seeds (base 9900)  -> x12_adrnn_u.json
                                    ADRNN-XST PAN' at 20 dB x 3 seeds (base 9900)            -> (same file) in2set/20
                                    ADRNN-XST flat PAN at 40 dB with the side image scaled by 1+e, e in 0, +-5, +-10 %
                                    (base 9100, as fz_x3 (d))                                   -> (same file) gain
  in2set  (any cwd): In2SET-9 PAN' at 40 dB with the scaled side image (base 9100)            -> x12_in2set_gain.json
  pnp <cam> <s> (LRDUN root): PnP-CASSI and SSR-L + PnP from x0 at 20 dB, seed s (base 9900)   -> fill_pnp_u_<cam>_<s>.json
  check: the noise of a [1,H,W] draw equals that of a [1,1,H,W] draw with the same generator (printed)."""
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
SNRS = [20, 25, 30, 35, 40, 45, 50]
GAINS = [0.0, -0.05, 0.05, -0.10, 0.10]


def psnr_paper(img, ref):
    img, ref = (img * 256).round(), (ref * 256).round()
    mse = ((img - ref) ** 2).mean(dim=(-1, -2))
    return (10 * torch.log10(255 * 255 / mse)).mean().item()


def kaist():
    return [torch.from_numpy(sio.loadmat(f)["img"]).float().permute(2, 0, 1).clamp(0, 1)
            for f in sorted(glob.glob(f"{ROOT}/LRDUN/data/simu/*.mat"))]


a = torch.randn((1, 256, 256), device=dev, generator=torch.Generator(device=dev).manual_seed(9900))
b = torch.randn((1, 1, 256, 256), device=dev, generator=torch.Generator(device=dev).manual_seed(9900))
print("noise draw identical across shapes:", bool(torch.equal(a.flatten(), b.flatten())), flush=True)
res = dict(part=part)

if part == "adrnn":
    K = kaist()
    r_in = torch.from_numpy(np.load(f"{ROOT}/experiments/in2set_resp.npy")).float().flatten()
    src = open(f"{ROOT}/experiments/eval_adrnn.py", encoding="utf-8").read()
    src = src[:src.index("mask = torch.from_numpy(sio.loadmat(mask_path)")]
    for old, new in [("meas_p = gt.sum(1)", "meas_p = (gt * WRESP[None, :, None, None]).sum(1)"),
                     ("manual_seed(1000 * seed + 200 + len(ps))", "manual_seed(SEED_BASE + 1000 * seed + len(ps))"),
                     ("torch.randn(meas_p.shape, device=dev, generator=g)",
                      "torch.randn(meas_p.shape, device=dev, generator=g)\n        meas_p = meas_p * (1 + GAIN)")]:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    tmp = "/tmp/fz_truth_dummy"
    os.makedirs(tmp, exist_ok=True)
    sys.argv = ["eval_adrnn.py", tmp, f"{ROOT}/LRDUN/data/mask/simu/mask.mat"]
    ns = {"__name__": "eval_adrnn_partial"}
    exec(compile(src, "eval_adrnn.py", "exec"), ns)
    mask = torch.from_numpy(sio.loadmat(f"{ROOT}/LRDUN/data/mask/simu/mask.mat")["mask"]).float().to(dev)
    ns["truths"] = [x[None].to(dev) for x in K]
    flat = torch.ones(28, device=dev)
    ns.update(WRESP=flat, SEED_BASE=9900, GAIN=0.0)
    res["clean"] = ns["run"](mask, pan_snr=None, quiet=True)
    for snr in SNRS:
        res[f"pan/{snr}"] = float(np.mean([ns["run"](mask, pan_snr=snr, quiet=True, seed=s) for s in range(3)]))
        print("adrnn pan", snr, round(res[f"pan/{snr}"], 3), flush=True)
    ns["WRESP"] = (r_in / r_in.sum() * 28.0).to(dev)
    res["in2set/20"] = float(np.mean([ns["run"](mask, pan_snr=20, quiet=True, seed=s) for s in range(3)]))
    print("adrnn in2set 20", round(res["in2set/20"], 3), flush=True)
    ns.update(WRESP=flat, SEED_BASE=9100)
    res["gain"] = {}
    for e in GAINS:
        ns["GAIN"] = e
        res["gain"][f"{e:+.2f}"] = float(np.mean([ns["run"](mask, pan_snr=40, quiet=True, seed=s) for s in range(3)]))
        print("adrnn gain", e, round(res["gain"][f"{e:+.2f}"], 3), flush=True)
    out = f"{ROOT}/results/FZ/x12_adrnn_u.json"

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
    res["gain"] = {}
    with torch.no_grad():
        for e in GAINS:
            v = []
            for s in range(3):
                ps = []
                for j, x in enumerate(K):
                    x = x[None].cuda()
                    y = dual_A(x).clone()
                    y2 = y[:, :, 310:]
                    gen = torch.Generator(device="cuda").manual_seed(9100 + 1000 * s + j)
                    sig = float(y2.pow(2).mean().sqrt()) * 10 ** (-40 / 20)
                    y[:, :, 310:] = (y2 + sig * torch.randn(y2.shape, device="cuda", generator=gen)) * (1 + e)
                    ps.append(psnr_paper(model(y, (Phi_batch, resp))[0], x[0]))
                v.append(float(np.mean(ps)))
            res["gain"][f"{e:+.2f}"] = float(np.mean(v))
            print("in2set gain", e, round(res["gain"][f"{e:+.2f}"], 3), flush=True)
    out = f"{ROOT}/results/FZ/x12_in2set_gain.json"

elif part == "pnp":
    cam, s = sys.argv[2], int(sys.argv[3])
    from pathlib import Path
    sys.path.insert(0, "../experiments")
    import ao_pnp as AO  # noqa: E402
    AO.ROOT = Path("..").resolve()
    AO.WEIGHT = Path("../external/pnp_cassi/deep_denoiser.pth").resolve()
    AO.OPTS.update(accel=False, cnn_sigma=10.0, clip=True, tv_weight=130.0)

    def side_obs20(cam_, xs, j, noise_seed=None, base=9900):   # as fz_fill_table1.side_obs20, our seeds
        G = AO.side_weights(cam_).double().to(dev)
        g = torch.einsum("kc,chw->khw", G, xs)
        if noise_seed is not None:
            gen = torch.Generator(device=dev).manual_seed(base + 1000 * noise_seed + j)
            gf = g.float()[None]
            sig = float(gf.pow(2).mean().sqrt()) * 10 ** (-20 / 20)
            g = (gf + sig * torch.randn(gf.shape, device=dev, generator=gen))[0].double()
        return G, g
    AO.side_obs = side_obs20
    m = AO.load_mask()
    net = AO.load_denoiser()
    win = AO.band_windows()
    names, gts = AO.load_kaist()
    X0 = torch.load("../results/AL/dump_SSR.pt", weights_only=False)["kaist"]["x0"].double()
    CNN = AO.gap_cnn_iters()

    def warm(x0, y, g, ds, ks):
        x, xd = x0.clone(), x0
        for k in ks:
            xd = ds(x, y, g)
            x = AO.cnn_denoise(net, xd, win) if k in CNN else AO.tv_denoise(xd, AO.OPTS["tv_weight"] / 255., 5)
            x = x.clamp(0, 1)
        return x, xd
    cold, hot = [], []
    with torch.no_grad():
        for j, gt in enumerate(gts):
            xs = gt.clamp(0, 1)
            r = AO.run_one(cam + "40", xs, j, m, net, win, mu_factor=1.0, seed=s, iters=122, alg="gap",
                           gamma=0.01, scale=1.0)
            cold.append(r["psnr"])
            y = AO.Phi(xs, m)
            G, g = AO.side_obs(cam, xs, j, s)
            ds = AO.DataStep(m, G, AO.mu_rownorm(m, G), gamma=0.01)
            _, xd = warm(X0[j].to(dev), y, g, ds, range(83, 122))
            hot.append(AO.psnr_paper(xd.float(), xs.float()))
    res.update(cam=cam, seed=s, pnp_cassi=float(np.mean(cold)), ssr_pnp=float(np.mean(hot)), cold=cold, hot=hot)
    print("pnp", cam, s, round(res["pnp_cassi"], 3), round(res["ssr_pnp"], 3), flush=True)
    out = f"{ROOT}/results/FZ/fill_pnp_u_{cam}_{s}.json"

json.dump(res, open(out, "w"), indent=1)
print("DONE", out, flush=True)
