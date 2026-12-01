"""FZ X36 (2026-11-09): plug-and-play from the SSR-L output with OUR data step.
The data step of SSR-L + PnP from x0 (X11/X34: x = v + H^T (H H^T + gamma I)^-1 (z - H v), H = [Phi; sqrt(mu) G]) is
replaced by our update with the calibrated structured error model and the known camera noise:
    x = v + M H0^T (H0 M H0^T + blkdiag(r_y I, R))^-1 (z - H0 v),  H0 = [Phi; G],
M = D^1/2 K_C D^1/2 from the structured model evaluated at x0 (fixed over the iterations), R = camera noise variance
(noiseless: the 60 dB floor of Z.cameras), r_y = (1e-3 rms y)^2.  Iterations, denoisers and clipping as X34
(PnP-CASSI schedule k = 83..121, TV 130/255 x5 or HSI-SDeCNN at the official iterations, clamp to [0,1]).
Step 1 data output = X35 jointC (check).  Every step records data-step and denoised PSNR; step 0 = x0.
Selection (dev only): sigma in {5,10,20}/255, stopping step 0..39, output data/denoised, per configuration, on the
37 Harvard calibration crops (20 dB: seed 0, seed base 7700); then KAIST (20 dB: 3 seeds, base 9900 as Table 1).
PCG on the dual variable, Jacobi preconditioner, float64, tol 1e-6 relative, maxit 3000 for the first data step and
200 for later steps (inexact, warm-started from the previous dual solution).
TV step: tv_torch.py, a torch port of skimage 0.24 denoise_tv_chambolle (checked by tv_torch_check.py), because the
environment with the reconstructor code has no scikit-image; ao_pnp is imported with a stub for its unused skimage import.
Run (LRDUN root on 66, sar_detect env):
  python ../experiments/probeFZ/fz_x36_pnp_ours.py dev <sigma>   -> results/FZ/x36/dev_s<sigma>.json
  python ../experiments/probeFZ/fz_x36_pnp_ours.py test <cfg>    -> results/FZ/x36/test_<cfg>.json
cfg in pan, in2set, rgbN, pan20, in2set20."""
import glob
import json
import os
import sys
import time
from pathlib import Path

import types  # noqa: E402
_sk = types.ModuleType("skimage")
_skr = types.ModuleType("skimage.restoration")
_skr.denoise_tv_chambolle = None          # ao_pnp imports it; the TV step below uses tv_torch instead
_sk.restoration = _skr
sys.modules.setdefault("skimage", _sk)
sys.modules.setdefault("skimage.restoration", _skr)
sys.path.insert(0, "../experiments")
sys.path.insert(0, "../experiments/probeFZ")
import numpy as np  # noqa: E402
import torch  # noqa: E402

import fz_common as Z  # noqa: E402
from fz_common import Phi, PhiT, dev, NC  # noqa: E402
import ao_pnp as AO  # noqa: E402
import tv_torch as TVT  # noqa: E402

AO.ROOT = Path("..").resolve()
AO.WEIGHT = Path("../external/pnp_cassi/deep_denoiser.pth").resolve()
AO.OPTS.update(accel=False, cnn_sigma=10.0, clip=True, tv_weight=130.0)
BASE = "SSR"
TOL, MAXIT, MAXIT_LATER = 1e-6, 3000, 200   # 11-09 amendment: later steps inexact (warm start, <=200 its)
KS = list(range(83, 122))
OUTD = Path(Z.OUT) / "x36"
OUTD.mkdir(parents=True, exist_ok=True)
CFGS = {"pan": ("pan", "clean"), "in2set": ("in2set", "clean"), "rgbN": ("rgbN", "clean"),
        "pan20": ("pan", "20dB"), "in2set20": ("in2set", "20dB")}

M4d = Z.M4.double()
net = AO.load_denoiser()
win = AO.band_windows()
CNN = AO.gap_cnn_iters()
cal = Z.calibrate(BASE, log=lambda *a: None)
KC = cal["KC"].double().to(dev)


def load(name):
    if name == "kaist":
        X, X0, XP, _ = Z.load_set(BASE, "kaist")
    else:
        GT = torch.load("../results/AI/gt.pt", weights_only=False)
        D = torch.load(f"../results/AL/dump_{BASE}.pt", weights_only=False)["dev"]
        X, X0, XP = GT["dev"].float().clamp(0, 1), D["x0"].float(), D["xp"].float()
    _, vB = Z.variances(cal, X, X0, XP)
    return X, X0, vB


class Step:
    """Our data step with fixed M (sd, K), warm-started PCG on the dual variable."""

    def __init__(self, sd, K, G, g, Rg, y, ry):
        self.sd, self.K, self.G, self.g, self.y, self.ry = sd.double(), K, G.double(), g.double(), y.double(), ry
        self.Rg = torch.as_tensor(Rg, device=dev, dtype=torch.float64).reshape(1, -1, 1, 1)
        dm = self.sd ** 2 * K.diagonal()[None, :, None, None]
        Mfull = self.sd[:, None] * K[None, :, :, None, None] * self.sd[:, :, None]
        dcam = torch.einsum("kc,ncdhw,kd->nkhw", self.G, Mfull, self.G)
        del Mfull
        self.pd = [Phi(dm, M4d ** 2) + ry, dcam + self.Rg]
        self.z = None
        self.its, self.rel, self.sec = [], [], []

    def Mm(self, u):
        return self.sd * torch.einsum("cd,ndhw->nchw", self.K, self.sd * u)

    def A(self, x):
        return [Phi(x, M4d), torch.einsum("kc,nchw->nkhw", self.G, x)]

    def AT(self, z):
        return PhiT(z[0], M4d) + torch.einsum("kc,nkhw->nchw", self.G, z[1])

    def S(self, z):
        a = self.A(self.Mm(self.AT(z)))
        return [a[0] + self.ry * z[0], a[1] + self.Rg * z[1]]

    @staticmethod
    def dot(u, v):
        return float(sum((a * c).sum() for a, c in zip(u, v)))

    @torch.no_grad()
    def __call__(self, v):
        torch.cuda.synchronize()
        t0 = time.time()
        v = v.double()
        a0 = self.A(v)
        b = [self.y - a0[0], self.g - a0[1]]
        nb = self.dot(b, b) ** 0.5
        if self.z is None:
            z = [torch.zeros_like(c) for c in b]
            r = [c.clone() for c in b]
        else:
            z = self.z
            Sz = self.S(z)
            r = [bi - si for bi, si in zip(b, Sz)]
        it = 0
        if self.dot(r, r) ** 0.5 / nb > TOL:
            s = [ri / di for ri, di in zip(r, self.pd)]
            p = [c.clone() for c in s]
            rs = self.dot(r, s)
            cap = MAXIT if self.z is None else MAXIT_LATER
            while it < cap:
                Ap = self.S(p)
                al = rs / self.dot(p, Ap)
                z = [zi + al * pi for zi, pi in zip(z, p)]
                r = [ri - al * ai for ri, ai in zip(r, Ap)]
                it += 1
                if self.dot(r, r) ** 0.5 / nb <= TOL:
                    break
                s = [ri / di for ri, di in zip(r, self.pd)]
                rn = self.dot(r, s)
                p = [si + (rn / rs) * pi for si, pi in zip(s, p)]
                rs = rn
        self.z = z
        tr = [bi - si for bi, si in zip(b, self.S(z))]
        x = v + self.Mm(self.AT(z))
        torch.cuda.synchronize()
        self.its.append(it)
        self.rel.append(self.dot(tr, tr) ** 0.5 / nb)
        self.sec.append(time.time() - t0)
        return x


@torch.no_grad()
def trajectory(x0, sd, xs, cam, noise, seed_base, j):
    y = Phi(xs, Z.M4)
    G, g, R = Z.cameras([cam], xs, noise, seed_base, j)
    ry = (1e-3 * float(y.double().pow(2).mean().sqrt())) ** 2
    st = Step(sd, KC, G, g, R, y, ry)
    p0 = Z.met(x0, xs)
    data, den = [p0], [p0]
    x = x0.double()
    st.tot = []
    for k in KS:
        t1 = time.time()
        xd = st(x)
        xi = xd[0]
        xi = AO.cnn_denoise(net, xi, win) if k in CNN else TVT.denoise_tv_chambolle(xi, AO.OPTS["tv_weight"] / 255., 5)
        x = xi.clamp(0, 1)[None]
        torch.cuda.synchronize()
        st.tot.append(time.time() - t1)
        data.append(Z.met(xd.float(), xs))
        den.append(Z.met(x.float(), xs))
    return data, den, st


def run_set(X, X0, vB, cfg, seeds, seed_base, rec=None):
    cam, noise = CFGS[cfg]
    D, N, its, rel, sec = [], [], [], [], []
    for s in seeds:
        for j in range(len(X)):
            xs, x0 = X[j:j + 1].to(dev), X0[j:j + 1].to(dev)
            nz = "clean" if noise == "clean" else f"{noise}/s{s}"
            a, b, st = trajectory(x0, vB[j:j + 1].to(dev).sqrt(), xs, cam, nz, seed_base, j)
            D.append(a)
            N.append(b)
            its.append(st.its)
            rel.append(max(st.rel))
            sec.append([st.sec, st.tot])
            if (j + 1) % 10 == 0:
                Z.LOG("progress", cfg, "seed", s, "crop", j + 1, f"step1 its {st.its[0]}", f"later max {max(st.its[1:])}",
                      f"traj {sum(st.tot):.1f}s")
    return D, N, its, rel, sec


mode = sys.argv[1]
t0 = time.time()
if mode == "time":   # single-process timing of the data steps on KAIST (11-09; the test runs shared the GPU)
    X, X0, vB = load("kaist")
    out = {}
    for cfg in ("pan", "rgbN", "pan20"):
        cam, noise = CFGS[cfg]
        nz = "clean" if noise == "clean" else f"{noise}/s0"
        s1, s2, dn = [], [], []
        for rep in range(2):            # rep 0 = warm-up
            for j in range(len(X)):
                xs, x0 = X[j:j + 1].to(dev), X0[j:j + 1].to(dev)
                y = Phi(xs, Z.M4)
                G, g, R = Z.cameras([cam], xs, nz, 9900, j)
                ry = (1e-3 * float(y.double().pow(2).mean().sqrt())) ** 2
                st = Step(vB[j:j + 1].to(dev).sqrt(), KC, G, g, R, y, ry)
                xd = st(x0.double())
                torch.cuda.synchronize()
                t1 = time.time()
                xi = AO.cnn_denoise(net, xd[0], win) if KS[0] in CNN else TVT.denoise_tv_chambolle(xd[0], AO.OPTS["tv_weight"] / 255., 5)
                torch.cuda.synchronize()
                d = time.time() - t1
                st(xi.clamp(0, 1)[None])
                if rep:
                    s1.append(st.sec[0]); s2.append(st.sec[1]); dn.append(d)
        out[cfg] = dict(step1=[float(np.mean(s1)), float(min(s1)), float(max(s1))],
                        denoise=float(np.mean(dn)), step2=float(np.mean(s2)), its_step1=None)
        Z.LOG("time", cfg, out[cfg])
    json.dump(out, open(OUTD / "time.json", "w"), indent=1)
elif mode == "dev":
    sigma = float(sys.argv[2])
    AO.OPTS["cnn_sigma"] = sigma
    X, X0, vB = load("dev")
    res = dict(sigma=sigma)
    for cfg in CFGS:
        D, N, its, rel, sec = run_set(X, X0, vB, cfg, [0], 7700)
        d, n = np.mean(D, 0).tolist(), np.mean(N, 0).tolist()
        res[cfg] = dict(data=d, den=n, max_rel=float(max(rel)), its_step1=[int(min(i[0] for i in its)), int(max(i[0] for i in its))])
        Z.LOG("dev", sigma, cfg, "best data", round(max(d), 3), int(np.argmax(d)), "best den", round(max(n), 3),
              int(np.argmax(n)), "step1", round(d[1], 3), f"{time.time() - t0:.0f}s")
        json.dump(res, open(OUTD / f"dev_s{sigma:g}.json", "w"), indent=1)
else:
    cfg = sys.argv[2]
    best = None
    files = sorted(glob.glob(str(OUTD / "dev_s*.json")))
    for f in files:
        r = json.load(open(f))
        if cfg not in r:
            continue
        for out in ("data", "den"):
            for k, v in enumerate(r[cfg][out]):
                if best is None or v > best[0]:
                    best = (v, r["sigma"], k, out)
    dev_psnr, sigma, k_star, out_star = best
    AO.OPTS["cnn_sigma"] = sigma
    X, X0, vB = load("kaist")
    seeds = [0] if CFGS[cfg][1] == "clean" else [0, 1, 2]
    D, N, its, rel, sec = run_set(X, X0, vB, cfg, seeds, 9900)
    d, n = np.mean(D, 0).tolist(), np.mean(N, 0).tolist()
    chosen = (d if out_star == "data" else n)[k_star]
    sec_a = np.array([s[0] for s in sec])                   # [runs, 39] seconds per data step
    tot_a = np.array([s[1] for s in sec])                   # [runs, 39] seconds per iteration (data step + denoiser)
    res = dict(cfg=cfg, dev_choice=dict(dev_psnr=dev_psnr, sigma=sigma, step=k_star, output=out_star,
                                        n_dev_files=len(files)),
               test_chosen=chosen, test_data=d, test_den=n,
               per_scene_s0_data_step1=[D[j][1] for j in range(len(X))],
               per_scene_s0_chosen=[(D[j] if out_star == "data" else N[j])[k_star] for j in range(len(X))],
               sec_step1_mean=float(sec_a[:, 0].mean()), sec_step1_range=[float(sec_a[:, 0].min()), float(sec_a[:, 0].max())],
               sec_to_chosen_mean=float(tot_a[:, :k_star].sum(1).mean()) if k_star > 0 else 0.0,
               sec_all39_mean=float(tot_a.sum(1).mean()),
               its_step1=[int(min(i[0] for i in its)), int(max(i[0] for i in its))],
               its_later_max=int(max(max(i[1:]) for i in its)), max_rel=float(max(rel)))
    Z.LOG("test", cfg, "choice", res["dev_choice"], "KAIST", round(chosen, 3), "step1", round(d[1], 3),
          "x0", round(d[0], 3), "sec_step1", round(res["sec_step1_mean"], 3))
    json.dump(res, open(OUTD / f"test_{cfg}.json", "w"), indent=1)
Z.LOG("DONE", f"{time.time() - t0:.0f}s")
