"""AO: deep plug-and-play baseline (PnP-CASSI, Zheng et al., Photonics Research 9(2) B18, 2021), no training.

Official code: github.com/zsm1211/PnP-CASSI @ e547437f (2023-04-25).  The official file dvp_linear_inv_cassi.py
cannot be imported as is (skimage.measure.compare_psnr / bm3d / hard-coded cuda:1 and local paths), so the
ADMM path admm_denoise() (lines 307-416, the 28-band / step-2 path that matches the KAIST-10 TSA protocol) is
re-written here line by line, without changing the schedule.  HSI_SDeCNN is copied verbatim from the official hsi.py.
Official ADMM defaults (main.py ADMM branch + admm_denoise internals):
    _lambda = 1, gamma = 0.01, iter_max = 50 x len(sigma = [100,100,80,70,60,90]) = 300 iterations,
    theta0 = At(y), b = 0;  k < 89: theta = denoise_tv_chambolle(x - b, 0.1, n_iter_max=5, per band);
    k >= 89: theta = HSI-SDeCNN(x - b) band by band (7-band window, sigma map 10/255);  output = theta.
Data step (official, CASSI only):  x = v + Phi^T (y - Phi v) / (Phi_sum + gamma),  v = theta + b,  Phi_sum = sum_c Phi.
Generalisation with an auxiliary camera g = G x (G: k x 28 per pixel, rows sum to 1), stacked operator
    H = [Phi; sqrt(mu) G],  z = [y; sqrt(mu) g]:
    x = v + H^T (H H^T + gamma I)^-1 (z - H v)  =  argmin_x ||y - Phi x||^2 + mu ||g - G x||^2 + gamma ||x - v||^2,
solved matrix-free (fp64 PCG in measurement space, block-Jacobi preconditioner, rel. residual <= 1e-6).  With G
empty this is exactly the official step with Phi_sum replaced by the exact diagonal of Phi Phi^T (= sum_c m^2; the
LRDUN mask is not binary, so the literal official Sigma m step is run as a separate check row "cassi_off").
mu (row-energy normalisation, no tuning): mu = mean(diag Phi Phi^T) / mean_k ||G_k||^2, i.e. one CASSI row and one
aux row have the same average energy, so gamma acts on both alike.  40 dB: same mu, plus mu x f with f picked on
Harvard (mode harvard), never on KAIST.

Protocol: x* = clip(gt, 0, 1); y = Phi x* (LRDUN simulation mask, noise-free); g = G x* (+ 40 dB: sigma = rms(G x*)
1e-2, torch cuda Generator seed 5000 + 1000 s + 100 cam + scene, cam = 0 pan / 1 rgb / 2 in2set, as AJ / AL).
Metrics: psnr_paper (x256 round, per band, band mean), ssim / sam as kp_utils (MST definition), all on the
raw output (no clamp), against x*.
Algorithm actually used: the official DEFAULT of main.py, method='GAP' (accelerated GAP, denoiser 'hsicnn',
sigma=[130]*8, iter_max=20, break at k=123 -> 124 iterations, TV weight 130/255 x 5 iterations except HSI-SDeCNN at
k in 83-85, 87-89, ..., 119-121), written for 31 bands / step 1; here run with 28 bands / step 2 and the band-window
rule of the official code (first 3 / last 3 bands padded by repetition).  The ADMM path diverges on this protocol
(kept as --alg admm for the record).  Intensity: official hyper-parameters are absolute intensities; input scale s
(y, g multiplied by s, output divided by s) is chosen on Harvard dev crops, never on KAIST (mode harvard).
Usage (the GPU machine, from /path/to/kp_root/probeAO):
  python ao_pnp.py repro --out repro.json          # official crop + mask256 + official GAP (sanity)
  python ao_pnp.py harvard --configs cassi_off,pan --scales 1,0.5,0.25 --factors 1,0.01 --out h.json
  python ao_pnp.py kaist --configs pan --scale S --mu_factor F --out k_pan.json
"""
import argparse
import hashlib
import json
import math
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from skimage.restoration import denoise_tv_chambolle

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda"
NC, H, W, STEP = 28, 256, 256, 2
WD = W + STEP * (NC - 1)
ROOT = Path("/path/to/kp_root")
WEIGHT = ROOT / "probeAO/ext/deep_denoiser.pth"
WEIGHT_SHA = "9ef47704923f6de481057e1a4740c7286d660465c01aece38c5c19e916af9fc8"
OPTS = dict(accel=True, cnn_sigma=10.0, clip=False, scale=1.0, tv_weight=130.0)   # official defaults; set from the command line


def LOG(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ HSI-SDeCNN, copied verbatim from official hsi.py
def pixel_unshuffle(input, upscale_factor):
    batch_size, channels, in_height, in_width = input.size()
    out_height = in_height // upscale_factor
    out_width = in_width // upscale_factor
    input_view = input.contiguous().view(batch_size, channels, out_height, upscale_factor, out_width, upscale_factor)
    channels *= upscale_factor ** 2
    unshuffle_out = input_view.permute(0, 1, 3, 5, 2, 4).contiguous()
    return unshuffle_out.view(batch_size, channels, out_height, out_width)


class PixelUnShuffle(nn.Module):
    def __init__(self, upscale_factor):
        super(PixelUnShuffle, self).__init__()
        self.upscale_factor = upscale_factor

    def forward(self, input):
        return pixel_unshuffle(input, self.upscale_factor)


def sequential(*args):
    if len(args) == 1:
        if isinstance(args[0], OrderedDict):
            raise NotImplementedError('sequential does not support OrderedDict input.')
        return args[0]
    modules = []
    for module in args:
        if isinstance(module, nn.Sequential):
            for submodule in module.children():
                modules.append(submodule)
        elif isinstance(module, nn.Module):
            modules.append(module)
    return nn.Sequential(*modules)


def conv_rule(in_channels=128, out_channels=128, kernel_size=3, stride=1, padding=1, bias=True, if_relu=True):
    L = []
    L.append(nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride,
                       padding=padding, bias=bias))
    if if_relu:
        L.append(nn.ReLU(inplace=True))
    return sequential(*L)


class HSI_SDeCNN(nn.Module):
    def __init__(self, in_nc=7, out_nc=1, nc=128, nb=15):
        super(HSI_SDeCNN, self).__init__()
        sf = 2
        self.m_down = PixelUnShuffle(upscale_factor=sf)
        m_head = conv_rule(in_nc * sf * sf + 1, nc)
        m_body = [conv_rule(nc, nc) for _ in range(nb - 2)]
        m_tail = conv_rule(nc, out_nc * sf * sf, if_relu=False)
        self.model = sequential(m_head, *m_body, m_tail)
        self.m_up = nn.PixelShuffle(upscale_factor=sf)

    def forward(self, x, sigma):
        h, w = x.size()[-2:]
        paddingBottom = int(np.ceil(h / 2) * 2 - h)
        paddingRight = int(np.ceil(w / 2) * 2 - w)
        x = torch.nn.ReplicationPad2d((0, paddingRight, 0, paddingBottom))(x)
        x = self.m_down(x)
        m = sigma.repeat(1, 1, x.size()[-2], x.size()[-1])
        x = torch.cat((x, m), 1)
        x = self.model(x)
        x = self.m_up(x)
        x = x[..., :h, :w]
        return x


def load_denoiser():
    sha = hashlib.sha256(WEIGHT.read_bytes()).hexdigest()
    assert sha == WEIGHT_SHA, sha
    sd = torch.load(str(WEIGHT), map_location="cpu", weights_only=True)
    net = HSI_SDeCNN()
    net.load_state_dict(sd, strict=True)
    net.eval()
    for p in net.parameters():
        p.requires_grad = False
    return net.to(dev)


# official band windows (admm_denoise lines 345-383): index lists of the 7 input bands for band i (28 bands)
def band_windows():
    idx = []
    for i in range(NC):
        if i == 0:
            w = [0, 0, 0, 0, 1, 2, 3]
        elif i == 1:
            w = [0, 0, 0, 1, 2, 3, 4]
        elif i == 2:
            w = [0, 0, 1, 2, 3, 4, 5]
        elif i == NC - 3:
            w = [NC - 6, NC - 5, NC - 4, NC - 3, NC - 2, NC - 1, NC - 1]
        elif i == NC - 2:
            w = [NC - 5, NC - 4, NC - 3, NC - 2, NC - 1, NC - 1, NC - 1]
        elif i == NC - 1:
            w = [NC - 4, NC - 3, NC - 2, NC - 1, NC - 1, NC - 1, NC - 1]
        else:
            w = list(range(i - 3, i + 4))
        idx.append(w)
    return torch.tensor(idx, device=dev)


@torch.no_grad()
def cnn_denoise(net, x1, win):
    """x1: (28, H, W) float64 -> (28, H, W) float64; one batch of 28 = the official per-band loop."""
    inp = x1.float()[win]                                       # 28, 7, H, W
    sig = torch.full((NC, 1, 1, 1), OPTS["cnn_sigma"] / 255., device=dev)     # official: 10/255, (1,1,1,1) per band
    out = net(inp, sig)
    return out[:, 0].double()


def tv_denoise(x1, weight=0.1, n_iter=5):
    a = x1.permute(1, 2, 0).cpu().numpy()
    o = denoise_tv_chambolle(a, weight=weight, max_num_iter=n_iter, channel_axis=-1)
    return torch.from_numpy(np.ascontiguousarray(o)).permute(2, 0, 1).to(dev)


# ------------------------------------------------------------------ operators (scene coordinates, float64)
def Phi(x, m):                       # x: (28, H, W) -> (H, WD)
    y = torch.zeros(x.shape[1], WD, dtype=x.dtype, device=x.device)
    for c in range(NC):
        y[:, STEP * c:STEP * c + W] += m * x[c]
    return y


def PhiT(y, m):
    return torch.stack([m * y[:, STEP * c:STEP * c + W] for c in range(NC)])


def side_weights(kind):
    """identical to kp_utils.side_weights (k x 28, rows sum to 1)."""
    if kind == "pan":
        return torch.full((1, NC), 1.0 / NC)
    if kind == "in2set":
        r = torch.from_numpy(np.load(str(ROOT / "experiments/in2set_resp.npy"))).float()[None]
        return r / r.sum()
    b = torch.arange(NC, dtype=torch.float32)
    wm = torch.stack([torch.exp(-0.5 * ((b - c) / 4.0) ** 2) for c in (22, 13, 4)])
    return wm / wm.sum(1, keepdim=True)


class DataStep:
    """x = v + H^T (H H^T + gamma I)^-1 (z - H v), H = [Phi; sqrt(mu) G]."""

    def __init__(self, m, G, mu, gamma=0.01, official_sum=False, tol=1e-6, maxit=1000):
        self.m, self.G, self.mu, self.gamma, self.tol, self.maxit = m, G, mu, gamma, tol, maxit
        ones = torch.ones(NC, H, W, dtype=torch.float64, device=dev)
        self.d = Phi(ones * m ** 2, torch.ones_like(m)) if not official_sum else Phi(ones * m, torch.ones_like(m))
        self.official_sum = official_sum
        if official_sum:
            self.d[self.d == 0] = 1           # official: Phi_sum[Phi_sum == 0] = 1
        if G is not None:
            k = G.shape[0]
            self.sm = math.sqrt(mu)
            self.Pg = torch.linalg.inv(mu * G @ G.T + gamma * torch.eye(k, dtype=torch.float64, device=dev))
        self.cg_its = []
        self.u_prev = None              # warm start (previous outer iteration's dual solution)

    def Hf(self, x):
        yy = Phi(x, self.m)
        if self.G is None:
            return yy, None
        return yy, self.sm * torch.einsum("kc,chw->khw", self.G, x)

    def Ht(self, uy, ug):
        x = PhiT(uy, self.m)
        if ug is not None:
            x = x + self.sm * torch.einsum("kc,khw->chw", self.G, ug)
        return x

    def __call__(self, v, y, g):
        if self.G is None:      # diagonal, exact (official form when official_sum)
            return v + PhiT((y - Phi(v, self.m)) / (self.d + self.gamma), self.m)
        hy, hg = self.Hf(v)
        ry, rg = y - hy, self.sm * g - hg
        u = self.pcg(ry, rg)
        return v + self.Ht(*u)

    def A(self, uy, ug):
        hy, hg = self.Hf(self.Ht(uy, ug))
        return hy + self.gamma * uy, hg + self.gamma * ug

    def P(self, ry, rg):
        return ry / (self.d + self.gamma), torch.einsum("kj,jhw->khw", self.Pg, rg)

    def pcg(self, by, bg):
        def dot(a, b):
            return (a[0] * b[0]).sum() + (a[1] * b[1]).sum()
        bn = math.sqrt(float(dot((by, bg), (by, bg))))
        if bn == 0:
            self.cg_its.append(0)
            return (torch.zeros_like(by), torch.zeros_like(bg))
        if self.u_prev is None:
            x = (torch.zeros_like(by), torch.zeros_like(bg))
            r = (by, bg)
        else:
            x = self.u_prev
            Ax = self.A(*x)
            r = (by - Ax[0], bg - Ax[1])
            if math.sqrt(float(dot(r, r))) <= self.tol * bn:
                self.cg_its.append(0)
                return x
        z = self.P(*r)
        p = z
        rz = dot(r, z)
        it = 0
        for it in range(1, self.maxit + 1):
            Ap = self.A(*p)
            al = rz / dot(p, Ap)
            x = (x[0] + al * p[0], x[1] + al * p[1])
            r = (r[0] - al * Ap[0], r[1] - al * Ap[1])
            if it % 10 == 0 or it == self.maxit:
                if math.sqrt(float(dot(r, r))) <= self.tol * bn:
                    break
            z = self.P(*r)
            rz2 = dot(r, z)
            p = (z[0] + (rz2 / rz) * p[0], z[1] + (rz2 / rz) * p[1])
            rz = rz2
        self.cg_its.append(it)
        self.u_prev = x
        return x


def gap_cnn_iters():
    """official gap_denoise (line 133): HSI-SDeCNN at these k, TV otherwise; loop breaks after k == 123."""
    s = set()
    for lo in (83, 87, 91, 95, 99, 103, 107, 111, 115, 119):
        s.update(range(lo, lo + 3))
    return s


def pnp_gap(y, ds, g, net, win, xs=None, iters=124, tv_weight=130 / 255., tv_iter=5, trace_every=10, scale=1.0):
    """official gap_denoise with accelerate=True, sigma=[130]*8, iter_max=20 (break at k == 123 -> 124 iterations).
    Stacked case: y1 += y - Phi x, g1 += g - G x, x <- x + H^T (H H^T + gamma)^-1 ([y1; sqrt(mu) g1] - H x).
    y, g are already multiplied by `scale`; the trace is scored after dividing by it (xs is unscaled)."""
    x = PhiT(y, ds.m)                         # official x0 = At(y, Phi)
    y1 = torch.zeros_like(y)
    g1 = torch.zeros_like(g) if g is not None else None
    cnn = gap_cnn_iters()
    trace = []
    xd = x
    for k in range(iters):
        y1 = y1 + (y - Phi(x, ds.m)) if OPTS["accel"] else y      # official accelerate=True
        if g is not None:
            g1 = g1 + (g - torch.einsum("kc,chw->khw", ds.G, x)) if OPTS["accel"] else g
        xd = ds(x, y1, g1)
        x = cnn_denoise(net, xd, win) if k in cnn else tv_denoise(xd, OPTS["tv_weight"] / 255., tv_iter)
        if OPTS["clip"]:                       # official line 187, commented out there: x = np.clip(tem, 0, 1)
            x = x.clamp(0, scale)
        if xs is not None and trace_every and ((k + 1) % trace_every == 0 or k in cnn or k + 1 == iters):
            trace.append((k + 1, psnr_paper(x.float() / scale, xs)))
    return x, xd, trace


def pnp_admm(y, ds, g, net, win, xs=None, iters=300, k_cnn=89, tv_weight=0.1, tv_iter=5, trace_every=50):
    """official admm_denoise schedule; returns theta (official output), x (last data step), trace."""
    theta = PhiT(y, ds.m)                     # official x0 = At(y, Phi)
    b = torch.zeros_like(theta)
    trace = []
    x = theta
    for k in range(iters):
        x = ds(theta + b, y, g)
        x1 = x - b
        theta = tv_denoise(x1, tv_weight, tv_iter) if k < k_cnn else cnn_denoise(net, x1, win)
        b = b - (x - theta)
        if xs is not None and trace_every and ((k + 1) % trace_every == 0 or k + 1 == k_cnn):
            trace.append((k + 1, psnr_paper(theta.float(), xs)))
    return theta, x, trace


# ------------------------------------------------------------------ metrics (kp_utils / kp_utils)
def psnr_paper(img, ref):
    img = (img * 256).round()
    ref = (ref * 256).round()
    mse = ((img - ref) ** 2).mean(dim=(-1, -2))
    return (10 * torch.log10(255 * 255 / mse)).mean().item()


def _gauss_win(ch, ws=11, sigma=1.5):
    g = torch.tensor([math.exp(-(x - ws // 2) ** 2 / (2 * sigma ** 2)) for x in range(ws)])
    g = (g / g.sum())[:, None]
    return (g @ g.t()).float()[None, None].expand(ch, 1, ws, ws).contiguous().to(dev)


def ssim(a, b):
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


# ------------------------------------------------------------------ data
def load_mask():
    return torch.from_numpy(sio.loadmat(str(ROOT / "LRDUN/data/mask/simu/mask.mat"))["mask"]).double().to(dev)


def load_kaist():
    ps = sorted((ROOT / "LRDUN/data/simu").glob("scene*.mat"))
    return [p.stem for p in ps], [torch.from_numpy(sio.loadmat(str(p))["img"]).double().permute(2, 0, 1).to(dev)
                                  for p in ps]


def load_harvard_dev(per_image=1):
    meta = json.load(open(ROOT / "probeAI/harvard_dev5.json"))
    a = np.load(str(ROOT / "probeAI/harvard_dev5.npy"), mmap_mode="r")
    seen, out, names = {}, [], []
    for c in meta["eval_crops"]:
        j = meta["names"].index(c["name"])
        if seen.get(j, 0) >= per_image:
            continue
        seen[j] = seen.get(j, 0) + 1
        crop = np.asarray(a[j, c["y0"]:c["y0"] + H, c["x0"]:c["x0"] + W, :]).astype(np.float64) / 65535.0
        out.append(torch.from_numpy(crop).permute(2, 0, 1).to(dev))
        names.append(f"{c['name']}_{c['y0']}_{c['x0']}")
    return names, out


CAMID = {"pan": 0, "rgb": 1, "in2set": 2}


def side_obs(cam, xs, j, noise_seed=None, base=5000):
    G = side_weights(cam).double().to(dev)
    g = torch.einsum("kc,chw->khw", G, xs)
    if noise_seed is not None:
        gen = torch.Generator(device=dev).manual_seed(base + 1000 * noise_seed + 100 * CAMID[cam] + j)
        gf = g.float()[None]
        sig = float(gf.pow(2).mean().sqrt()) * 1e-2
        g = (gf + sig * torch.randn(gf.shape, device=dev, generator=gen))[0].double()
    return G, g


def mu_rownorm(m, G):
    d = Phi(torch.ones(NC, H, W, dtype=torch.float64, device=dev) * m ** 2, torch.ones_like(m))
    return float(d.mean() / (G ** 2).sum(1).mean())


def run_one(cfg, xs, j, m, net, win, mu_factor=1.0, seed=None, base=5000, iters=None, alg="gap", gamma=0.01,
            scale=1.0):
    """scale: the measurements are multiplied by `scale` before PnP and the output divided by it (the official TV
    weight 130/255 and CNN sigma 10/255 are absolute intensities; official KAIST crop spans 0.02-0.51)."""
    y = Phi(xs, m)
    if cfg in ("cassi", "cassi_off"):
        off = cfg == "cassi_off"
        # literal official: GAP uses Phi_sum (no damping), ADMM uses Phi_sum + gamma
        ds, g, mu = DataStep(m, None, 0.0, gamma=(0.0 if (off and alg == "gap") else gamma), official_sum=off), None, 0.0
    else:
        cam = cfg.replace("40", "")
        G, g = side_obs(cam, xs, j, seed if cfg.endswith("40") else None, base)
        mu = mu_rownorm(m, G) * mu_factor
        ds = DataStep(m, G, mu, gamma=gamma)
    torch.cuda.synchronize()
    t0 = time.time()
    gs = g * scale if g is not None else None
    if alg == "gap":
        theta, x, trace = pnp_gap(y * scale, ds, gs, net, win, xs=xs.float(), iters=iters or 124, scale=scale)
    else:
        theta, x, trace = pnp_admm(y * scale, ds, gs, net, win, xs=None, iters=iters or 300)
    theta, x = theta / scale, x / scale
    torch.cuda.synchronize()
    dt = time.time() - t0
    tf, xf, xsf = theta.float()[None], x.float()[None], xs.float()[None]
    r = dict(psnr=psnr_paper(tf[0], xsf[0]), ssim=ssim(tf, xsf), sam=sam(tf, xsf),
             psnr_clip=psnr_paper(tf[0].clamp(0, 1), xsf[0]), psnr_xdata=psnr_paper(xf[0], xsf[0]),
             ssim_xdata=ssim(xf, xsf), sam_xdata=sam(xf, xsf),
             res_cassi_xdata=float((Phi(x, m) - y).norm() / y.norm()),
             time_s=dt, mu=mu, scale=scale, cg_mean=float(np.mean(ds.cg_its)) if ds.cg_its else 0.0,
             cg_max=int(max(ds.cg_its)) if ds.cg_its else 0, trace=trace,
             res_cassi=float((Phi(theta, m) - y).norm() / y.norm()))
    if g is not None:
        gx = torch.einsum("kc,chw->khw", ds.G, theta)
        gc = torch.einsum("kc,chw->khw", ds.G, xs)
        r["res_side_vs_g"] = float((gx - g).norm() / g.norm())
        r["res_side_vs_clean"] = float((gx - gc).norm() / gc.norm())
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["kaist", "harvard", "check", "repro"])
    ap.add_argument("--configs", default="cassi_off,cassi,pan,rgb,in2set,pan40")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--mu_factor", type=float, default=1.0)
    ap.add_argument("--factors", default="1,0.1,0.01,0.001")
    ap.add_argument("--iters", type=int, default=0)
    ap.add_argument("--alg", choices=["gap", "admm"], default="gap")
    ap.add_argument("--gamma", type=float, default=0.01)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--scales", default="1,0.5,0.25")
    ap.add_argument("--no_accel", action="store_true")
    ap.add_argument("--clip", action="store_true")
    ap.add_argument("--tv_weight", type=float, default=130.0)   # official nsig 130 (/255)
    ap.add_argument("--cnn_sigma", type=float, default=10.0)
    ap.add_argument("--scenes", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    OPTS["accel"], OPTS["cnn_sigma"], OPTS["clip"] = not a.no_accel, a.cnn_sigma, a.clip
    OPTS["tv_weight"] = a.tv_weight
    if a.mode == "repro":     # official setting: their KAIST crop (31 bands, step 1), their mask256, official GAP
        global NC, STEP, WD
        NC, STEP = 31, 1
        WD = W + STEP * (NC - 1)
        net = load_denoiser()
        win = band_windows()
        m = torch.from_numpy(sio.loadmat(str(ROOT / "probeAO/ext/mask256.mat"))["mask"]).double().to(dev)
        X = torch.from_numpy(sio.loadmat(str(ROOT / "probeAO/ext/kaist_crop256_01.mat"))["img"]).double().permute(2, 0, 1).to(dev)
        y = Phi(X, m)
        res = dict(mask_binary=bool(((m == 0) | (m == 1)).all()), x_range=[float(X.min()), float(X.max())])
        ds = DataStep(m, None, 0.0, gamma=0.0, official_sum=True)
        torch.cuda.synchronize()
        t0 = time.time()
        x, xd, trace = pnp_gap(y, ds, None, net, win, xs=X.float(), iters=124)
        torch.cuda.synchronize()
        res["time_s"] = time.time() - t0
        res["psnr_official"] = float(20 * math.log10(1.0 / float(((X - x) ** 2).mean().sqrt())))   # official utils.psnr
        res["psnr_paper"] = psnr_paper(x.float(), X.float())
        res["trace_psnr_paper"] = trace
        LOG(json.dumps(res))
        json.dump(res, open(a.out, "w"), indent=1)
        return
    m = load_mask()
    net = load_denoiser()
    win = band_windows()
    res = dict(args=vars(a), torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
    if a.mode == "check":
        names, gts = load_kaist()
        xs = gts[0].clamp(0, 1)
        sys.path.insert(0, str(ROOT / "LRDUN"))
        from model.simu.physical_op import Phi as PhiL  # noqa: E402
        yl = PhiL(xs[None].float(), m.float()[None, None])[0]
        res["phi_vs_lrdun_maxabs"] = float((Phi(xs, m).float() - yl).abs().max())
        u = torch.randn(NC, H, W, dtype=torch.float64, device=dev)
        v = torch.randn(H, WD, dtype=torch.float64, device=dev)
        res["adjoint_rel"] = float(((Phi(u, m) * v).sum() - (u * PhiT(v, m)).sum()) / (Phi(u, m) * v).sum())
        # CNN batch-28 vs official per-band loop
        x1 = xs
        outb = cnn_denoise(net, x1, win)
        outs = []
        for i in range(NC):
            inp = x1.float()[win[i]][None]
            outs.append(net(inp, torch.full((1, 1, 1, 1), 10 / 255., device=dev))[0, 0].double())
        res["cnn_batch_vs_loop_maxabs"] = float((outb - torch.stack(outs)).abs().max())
        res["cnn_on_clean_psnr"] = psnr_paper(outb.float(), xs.float())
        # data step: exact solution check for pan (stacked normal equations residual)
        G, g = side_obs("pan", xs, 0)
        mu = mu_rownorm(m, G)
        ds = DataStep(m, G, mu)
        vv = torch.rand(NC, H, W, dtype=torch.float64, device=dev)
        y = Phi(xs, m)
        xx = ds(vv, y, g)
        grad = (PhiT(Phi(xx, m) - y, m) + mu * torch.einsum("kc,khw->chw", G, torch.einsum("kc,chw->khw", G, xx) - g)
                + ds.gamma * (xx - vv))
        res["datastep_grad_rel"] = float(grad.norm() / (ds.gamma * vv.norm()))
        res["datastep_cg_its"] = ds.cg_its
        res["mu_pan_rgb_in2set"] = [mu_rownorm(m, side_weights(c).double().to(dev)) for c in ("pan", "rgb", "in2set")]
        ds0 = DataStep(m, None, 0.0)
        res["mask_binary"] = bool(((m == 0) | (m == 1)).all())
        res["mask_range"] = [float(m.min()), float(m.max()), float(m.mean())]
        LOG(json.dumps({k: v for k, v in res.items() if k != "args"}))
        json.dump(res, open(a.out, "w"), indent=1)
        return
    if a.mode == "harvard":
        names, gts = load_harvard_dev()
        res["names"] = names
        out, best = {}, {}
        for cfg in a.configs.split(","):
            facs = [1.0] if cfg.startswith("cassi") else [float(s) for s in a.factors.split(",")]
            for sc in [float(s) for s in a.scales.split(",")]:
                for f in facs:
                    key = f"{cfg}/scale{sc}/f{f}"
                    rows = []
                    for j, gt in enumerate(gts):
                        xs = gt.clamp(0, 1)
                        r = run_one(cfg, xs, j, m, net, win, mu_factor=f, seed=0, base=9000, iters=a.iters or None,
                                    alg=a.alg, gamma=a.gamma, scale=sc)
                        rows.append(r)
                    out[key] = dict(cfg=cfg, scale=sc, factor=f, psnr=float(np.mean([r["psnr"] for r in rows])),
                                    psnr_finite=bool(np.all(np.isfinite([r["psnr"] for r in rows]))), rows=rows)
                    LOG("harvard", key, f"mean {out[key]['psnr']:.3f}", [round(r["psnr"], 2) for r in rows],
                        f"t {np.mean([r['time_s'] for r in rows]):.1f}s")
                    json.dump(dict(res, results=out), open(a.out, "w"), indent=1)
            cand = [(v["psnr"] if np.isfinite(v["psnr"]) else -1e9, k) for k, v in out.items() if v["cfg"] == cfg]
            bk = max(cand)[1]
            best[cfg] = dict(key=bk, scale=out[bk]["scale"], factor=out[bk]["factor"], psnr=out[bk]["psnr"])
            LOG("BEST", cfg, best[cfg])
        res["best"] = best
        json.dump(dict(res, results=out), open(a.out, "w"), indent=1)
        return
    names, gts = load_kaist()
    sel = [int(s) for s in a.scenes.split(",")] if a.scenes else list(range(len(gts)))
    seeds = [int(s) for s in a.seeds.split(",")]
    res["names"] = [names[j] for j in sel]
    out = {}
    for cfg in a.configs.split(","):
        runs = [(f"{cfg}/s{s}", s) for s in seeds] if cfg.endswith("40") else [(cfg, None)]
        for key, s in runs:
            rows = []
            for j in sel:
                xs = gts[j].clamp(0, 1)
                r = run_one(cfg, xs, j, m, net, win, mu_factor=a.mu_factor, seed=s,
                            iters=a.iters or None, alg=a.alg, gamma=a.gamma, scale=a.scale)
                rows.append(r)
                LOG(key, names[j], f"psnr {r['psnr']:.3f} ssim {r['ssim']:.4f} sam {r['sam']:.2f} xdata {r['psnr_xdata']:.3f}"
                    f" t {r['time_s']:.1f}s cg {r['cg_mean']:.0f}/{r['cg_max']}")
            out[key] = dict(psnr=float(np.mean([r["psnr"] for r in rows])), ssim=float(np.mean([r["ssim"] for r in rows])),
                            sam=float(np.mean([r["sam"] for r in rows])), time_s=float(np.mean([r["time_s"] for r in rows])),
                            rows=rows)
            LOG(key, "MEAN", f"{out[key]['psnr']:.3f} / {out[key]['ssim']:.4f} / {out[key]['sam']:.2f}",
                f"t {out[key]['time_s']:.1f}s")
            json.dump(dict(res, results=out), open(a.out, "w"), indent=1)
    json.dump(dict(res, results=out), open(a.out, "w"), indent=1)
    LOG("done")


if __name__ == "__main__":
    main()
