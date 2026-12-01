"""FZ X34 (2026-11-08): SSR-L + PnP from x0 with early stopping and tuned
denoiser strength / camera weight.  Same implementation as fz_x11_pnp ('sched': k = 83..121, TV 130/255 or the CNN at
the official iterations, gamma 0.01, no acceleration, clip) and the same 20 dB noise as fz_noise_unify (seed
base + 1000 s + j).  Every iteration is recorded (data-step output and denoised output); step 0 = x0 itself.
Modes (LRDUN root on 66):
  dev  <sigma> <mu>   : 37 Harvard dev crops, all five configurations (20 dB: seed 0, base 7700)
                        -> results/FZ/x34/dev_s<sigma>_m<mu>.json
  test <cfg>          : choose (sigma, mu, step, output) on the dev files for <cfg>, then KAIST (20 dB: 3 seeds, base
                        9900) with the chosen sigma, mu; all steps recorded -> results/FZ/x34/test_<cfg>.json
cfg in pan, in2set, rgbN (noiseless), pan20, in2set20."""
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "../experiments")
import ao_pnp as AO  # noqa: E402

AO.ROOT = Path("..").resolve()
AO.WEIGHT = Path("../external/pnp_cassi/deep_denoiser.pth").resolve()
AO.OPTS.update(accel=False, cnn_sigma=10.0, clip=True, tv_weight=130.0)
RGBN = torch.from_numpy(np.load("../experiments/probeMM/rgb_ntire_28.npy")).float()
_sw = AO.side_weights
dev = AO.dev
OUT = Path("../results/FZ/x34")
OUT.mkdir(parents=True, exist_ok=True)
CFGS = {"pan": ("pan", None), "in2set": ("in2set", None), "rgbN": ("rgbN", None), "pan20": ("pan", 20),
        "in2set20": ("in2set", 20)}
KS = list(range(83, 122))


def resp(kind):
    return (RGBN.clone() if kind == "rgbN" else _sw(kind)).double().to(dev)


def side(kind, xs, j, snr, seed, base):
    G = resp(kind)
    g = torch.einsum("kc,chw->khw", G, xs)
    if snr is not None:
        gen = torch.Generator(device=dev).manual_seed(base + 1000 * seed + j)
        gf = g.float()[None]
        sig = float(gf.pow(2).mean().sqrt()) * 10 ** (-snr / 20)
        g = (gf + sig * torch.randn(gf.shape, device=dev, generator=gen))[0].double()
    return G, g


m = AO.load_mask()
net = AO.load_denoiser()
win = AO.band_windows()
CNN = AO.gap_cnn_iters()


@torch.no_grad()
def trajectory(x0, xs, y, G, g, mu_f):
    """PSNR of step 0 (x0) and, after each of the 39 iterations, of the data step and the denoised iterate."""
    ds = AO.DataStep(m, G, mu_f * AO.mu_rownorm(m, G), gamma=0.01)
    p0 = AO.psnr_paper(x0.float(), xs.float())
    data, den = [p0], [p0]
    x = x0.clone()
    for k in KS:
        xd = ds(x, y, g)
        x = AO.cnn_denoise(net, xd, win) if k in CNN else AO.tv_denoise(xd, AO.OPTS["tv_weight"] / 255., 5)
        x = x.clamp(0, 1)
        data.append(AO.psnr_paper(xd.float(), xs.float()))
        den.append(AO.psnr_paper(x.float(), xs.float()))
    return data, den


def run_set(gts, x0s, cfg, seeds, base, mu_f):
    kind, snr = CFGS[cfg]
    D, N = [], []
    for s in seeds:
        for j in range(len(gts)):
            xs = gts[j].double().to(dev).clamp(0, 1)
            y = AO.Phi(xs, m)
            G, g = side(kind, xs, j, snr, s, base)
            a, b = trajectory(x0s[j].double().to(dev), xs, y, G, g, mu_f)
            D.append(a)
            N.append(b)
    return np.mean(D, 0).tolist(), np.mean(N, 0).tolist()


mode = sys.argv[1]
t0 = time.time()
if mode == "check":   # reproduce X11 (pan, sigma 10, mu 1, last data step) on the first two KAIST scenes
    names, gts = AO.load_kaist()
    X0 = torch.load("../results/AL/dump_SSR.pt", weights_only=False)["kaist"]["x0"].float()
    old = json.load(open("../results/FZ/x11_SSR.json"))["pan/sched"]["data"][:2]
    for j in range(2):
        xs = gts[j].double().to(dev).clamp(0, 1)
        G, g = side("pan", xs, j, None, 0, 0)
        d, _ = trajectory(X0[j].double().to(dev), xs, AO.Phi(xs, m), G, g, 1.0)
        print("check scene", j, "new", round(d[-1], 4), "x11", round(old[j], 4), flush=True)
elif mode == "dev":
    sigma, mu_f = float(sys.argv[2]), float(sys.argv[3])
    AO.OPTS["cnn_sigma"] = sigma
    GT = torch.load("../results/AI/gt.pt", weights_only=False)["dev"].float()
    X0d = torch.load("../results/AL/dump_SSR.pt", weights_only=False)["dev"]["x0"].float()
    res = dict(sigma=sigma, mu=mu_f)
    for cfg in CFGS:
        d, n = run_set(GT, X0d, cfg, [0], 7700, mu_f)
        res[cfg] = dict(data=d, den=n)
        print(cfg, sigma, mu_f, "best data", round(max(d), 3), int(np.argmax(d)), "best den", round(max(n), 3),
              int(np.argmax(n)), f"{time.time() - t0:.0f}s", flush=True)
        json.dump(res, open(OUT / f"dev_s{sigma:g}_m{mu_f:g}.json", "w"), indent=1)
else:
    cfg = sys.argv[2]
    best = None
    for f in sorted(glob.glob(str(OUT / "dev_s*_m*.json"))):
        r = json.load(open(f))
        if cfg not in r:
            continue
        for out in ("data", "den"):
            for k, v in enumerate(r[cfg][out]):
                if best is None or v > best[0]:
                    best = (v, r["sigma"], r["mu"], k, out)
    dev_psnr, sigma, mu_f, k_star, out_star = best
    AO.OPTS["cnn_sigma"] = sigma
    names, gts = AO.load_kaist()
    X0 = torch.load("../results/AL/dump_SSR.pt", weights_only=False)["kaist"]["x0"].float()
    seeds = [0, 1, 2] if CFGS[cfg][1] is not None else [0]
    t1 = time.time()
    d, n = run_set(gts, X0, cfg, seeds, 9900, mu_f)
    sec = (time.time() - t1) / (len(seeds) * len(gts))
    chosen = (d if out_star == "data" else n)[k_star]
    res = dict(cfg=cfg, dev_choice=dict(dev_psnr=dev_psnr, sigma=sigma, mu=mu_f, step=k_star, output=out_star,
                                        n_dev_files=len(glob.glob(str(OUT / "dev_s*_m*.json")))),
               test_chosen=chosen, test_data=d, test_den=n, sec_per_image_all39=sec,
               original_setting_last_data_step=None)
    print(cfg, "choice", res["dev_choice"], "KAIST", round(chosen, 3), "x0", round(d[0], 3), flush=True)
    json.dump(res, open(OUT / f"test_{cfg}.json", "w"), indent=1)
print("DONE", f"{time.time() - t0:.0f}s", flush=True)
