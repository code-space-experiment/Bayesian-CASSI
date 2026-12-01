"""FZ X8-B (2026-10-28): real dual-camera scenes with a reference cube (indoor 1-3 of the
ADRNN-XST data), training-free GAP-TV as the frozen reconstructor.
Simulation on this system (tuning + template; no real reference used):
  37 Harvard dev crops (results/AI/gt.pt 'dev', 28 KAIST bands) interpolated to the 40 wavelengths (nearest beyond
  648 nm), 256 x 256 crops of the real 3-D mask (seed 0), CASSI noise at the SNR estimated from the real measurement,
  every scene normalised as the real data (see norm()).  The TV weight is chosen on this simulation from a grid; the
  spectral template K is the band correlation of the GAP-TV errors there, shrunk with alpha = 0.5.
Real scenes: x0 = GAP-TV; PAN update A_beta (isotropic) / AT_beta (template), beta by the PAN innovation likelihood, PAN
noise by MAD; component substitution (Brovey) as a training-free rival; each update with and without the projection.
Evaluation (one transform per scene, shared by all rows): the reference is shifted by the integer offset maximising
its correlation with the PAN image (w^T ref vs PAN), and outputs are mapped to the reference scale with the PAN gains
(x_eval = x a / k, where PAN ~ a w^T x0 and PAN ~ k w^T ref).  Metrics: clip [0,1], 8-bit band-averaged PSNR, SSIM, SAM,
on the image without a 16-pixel border.
Run (LRDUN root on 66): python ../experiments/probeFZ/fz_x8b_gaptv.py <real_dir> <scenes, e.g. 1,2,3>"""
import json
import math
import sys

import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as Fn

D, SCENES = sys.argv[1], sys.argv[2].split(",")   # "1" = indoor 1, "i5" = indoor 5, "o2" = outdoor 2
import os  # noqa: E402


def names(tok):
    kind, n = ("outdoor", int(tok[1:])) if tok[0] == "o" else ("indoor", int(tok.lstrip("i")))
    return f"{D}/meas_{kind}{n:02d}.mat", f"{D}/ref_{kind}{n:02d}.mat"
dev = "cuda"
NC = 40
LAM40 = np.array([463, 466, 470, 473, 477, 479, 481, 485, 490, 493, 495, 501, 505, 509, 513, 517, 522, 526, 530, 535,
                  541, 546, 550, 553, 559, 563, 570, 575, 582, 589, 596, 607, 613, 618, 627, 637, 648, 659, 671, 684.])
LAM28 = np.array([453.5, 457.5, 462, 466, 471.5, 476.5, 481.5, 487, 492.5, 498, 504, 510, 516, 522.5, 529.5, 536.5, 544,
                  551.5, 558.5, 567.5, 575.5, 584.5, 594.5, 604, 614.5, 625, 636.5, 648])
TVW = [0.005, 0.01, 0.02, 0.04, 0.08]
ITERS, TV_IN = 80, 5
B = 16


def t(a):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)


class Sys:
    def __init__(self, Mk):           # Mk [40, H, W+39]
        self.Mk = Mk
        self.H, self.W = Mk.shape[1], Mk.shape[2] - (NC - 1)
        self.DD = (Mk ** 2).sum(0).clamp_min(1e-8)

    def A(self, x):
        out = torch.zeros(self.H, self.W + NC - 1, device=dev)
        for c in range(NC):
            out[:, c:c + self.W] += self.Mk[c, :, c:c + self.W] * x[c]
        return out

    def At(self, r):
        return torch.stack([self.Mk[c, :, c:c + self.W] * r[:, c:c + self.W] for c in range(NC)])


def tv_denoise(x, lam, n_iter):
    """Chambolle projection, isotropic TV, per band."""
    px, py = torch.zeros_like(x), torch.zeros_like(x)
    tau = 0.248
    for _ in range(n_iter):
        div = (px - Fn.pad(px, (1, 0))[..., :-1]) + (py - Fn.pad(py, (0, 0, 1, 0))[..., :-1, :])
        u = div - x / lam
        gx = Fn.pad(u[..., 1:] - u[..., :-1], (0, 1))
        gy = Fn.pad(u[..., 1:, :] - u[..., :-1, :], (0, 0, 0, 1))
        nrm = 1 + tau * torch.sqrt(gx ** 2 + gy ** 2)
        px, py = (px + tau * gx) / nrm, (py + tau * gy) / nrm
    div = (px - Fn.pad(px, (1, 0))[..., :-1]) + (py - Fn.pad(py, (0, 0, 1, 0))[..., :-1, :])
    return x - lam * div


def gaptv(S, y, lam):
    x = S.At(y / S.DD)
    y1 = y.clone()
    for _ in range(ITERS):
        yb = S.A(x)
        y1 = y1 + (y - yb)
        x = x + S.At((y1 - yb) / S.DD)
        x = tv_denoise(x, lam, TV_IN)
    return x


def norm(S, y):
    """scale so that the back-projected cube has mean 0.15 (same rule in simulation and on real data)."""
    return 0.15 / float(S.At(y / S.DD).mean())


def mad_sigma(z):
    z = z[:z.shape[0] // 2 * 2, :z.shape[1] // 2 * 2]
    hh = (z[0::2, 0::2] - z[0::2, 1::2] - z[1::2, 0::2] + z[1::2, 1::2]) / 2
    return float(hh.abs().median() / 0.6745)


def to40(x28):                        # [n, 28, h, w] -> [n, 40, h, w], linear in wavelength, nearest outside
    i = np.interp(np.clip(LAM40, LAM28[0], LAM28[-1]), LAM28, np.arange(28))
    lo = np.floor(i).astype(int).clip(0, 26)
    f = torch.as_tensor(i - lo, dtype=torch.float32)[None, :, None, None]
    return (1 - f) * x28[:, lo] + f * x28[:, lo + 1]


def psnr8(x, r):
    xq, rq = (x.clamp(0, 1) * 255).round(), (r.clamp(0, 1) * 255).round()
    return float((10 * torch.log10(255 ** 2 / ((xq - rq) ** 2).mean(dim=(1, 2)).clamp_min(1e-10))).mean())


def sam(x, r):
    num, den = (x * r).sum(0), x.norm(dim=0) * r.norm(dim=0)
    ok = den > 0
    return float(torch.rad2deg(torch.arccos((num[ok] / den[ok]).clamp(-1, 1))).mean())


def ssim(x, r):
    gk = torch.tensor([math.exp(-(i - 5) ** 2 / 4.5) for i in range(11)], device=dev)
    gk = (gk / gk.sum())[:, None] @ (gk / gk.sum())[None]
    wk = gk[None, None].expand(NC, 1, 11, 11).contiguous()
    xa, ra = x.clamp(0, 1)[None], r.clamp(0, 1)[None]
    cv = lambda z: Fn.conv2d(z, wk, padding=5, groups=NC)  # noqa: E731
    m1, m2 = cv(xa), cv(ra)
    s1, s2, s12 = cv(xa * xa) - m1 ** 2, cv(ra * ra) - m2 ** 2, cv(xa * ra) - m1 * m2
    return float((((2 * m1 * m2 + 1e-4) * (2 * s12 + 9e-4)) / ((m1 ** 2 + m2 ** 2 + 1e-4) * (s1 + s2 + 9e-4))).mean())


def fuse(x0, w, g, R, K):
    Kw = (K @ w.double()).float() if K is not None else w
    s0 = float(w @ Kw)
    r = g - torch.einsum("c,chw->hw", w, x0)
    n, rr = r.numel(), float((r.double() ** 2).sum())
    betas = np.logspace(-8, 1, 181)
    nll = [rr / (b * s0 + R) + n * np.log(b * s0 + R) for b in betas]
    b = float(betas[int(np.argmin(nll))])
    return x0 + b * Kw[:, None, None] * r[None] / (b * s0 + R), b


# ---------------- simulation on this system: TV weight and template ----------------
m3 = sio.loadmat(names(SCENES[0])[0], variable_names=["Mask", "cassiInput", "cameraSpectralResponse"])
Mfull = t(m3["Mask"]).permute(2, 0, 1)
w = t(m3["cameraSpectralResponse"].ravel())
Sfull = Sys(Mfull)
yr0 = t(m3["cassiInput"])
snr_real = 20 * math.log10(float(yr0.pow(2).mean().sqrt()) / mad_sigma(yr0))
GT = to40(torch.load("../results/AI/gt.pt", weights_only=False)["dev"].float().clamp(0, 1))
gen = torch.Generator().manual_seed(0)
sims = []
for j in range(len(GT)):
    i0 = int(torch.randint(0, Sfull.H - 256 + 1, (1,), generator=gen))
    j0 = int(torch.randint(0, Sfull.W - 256 + 1, (1,), generator=gen))
    S = Sys(Mfull[:, i0:i0 + 256, j0:j0 + 256 + NC - 1].contiguous())
    xs = GT[j].to(dev)
    y = S.A(xs)
    gnz = torch.Generator(device=dev).manual_seed(500 + j)
    y = y + float(y.pow(2).mean().sqrt()) * 10 ** (-snr_real / 20) * torch.randn(y.shape, device=dev, generator=gnz)
    sims.append((S, y, xs))
res = dict(snr_real_est=snr_real, sim={})
best = None
for lam in TVW:
    ps, errs = [], []
    for S, y, xs in sims:
        c = norm(S, y)
        x0 = gaptv(S, y * c, lam) / c
        ps.append(psnr8(x0, xs))
        errs.append((x0 - xs).reshape(NC, -1))
    res["sim"][str(lam)] = float(np.mean(ps))
    print("sim tv", lam, round(float(np.mean(ps)), 3), flush=True)
    if best is None or np.mean(ps) > best[0]:
        best = (float(np.mean(ps)), lam, torch.cat(errs, 1))
LAMBDA = best[1]
E = best[2].double()
E = E - E.mean(1, keepdim=True)
C = E @ E.T
d = C.diagonal().sqrt()
Gam = C / d[:, None] / d[None, :]
K = (0.5 * Gam + 0.5 * torch.eye(NC, device=dev, dtype=torch.float64))
res.update(tv_weight=LAMBDA, template_offdiag_mean=float((Gam.sum() - NC) / (NC * NC - NC)))
print("chosen tv", LAMBDA, "template offdiag", res["template_offdiag_mean"], flush=True)

# ---------------- real scenes ----------------
for sc in SCENES:
    mf, rf = names(sc)
    m = sio.loadmat(mf, variable_names=["Mask", "cassiInput", "panInput"])
    S = Sys(t(m["Mask"]).permute(2, 0, 1))
    y, p = t(m["cassiInput"]), t(m["panInput"])
    c = norm(S, y)
    x0 = gaptv(S, y * c, LAMBDA) / c
    pp = torch.einsum("c,chw->hw", w, x0)
    a = float((pp * p).sum() / (pp * pp).sum())
    g, R = p / a, (mad_sigma(p) / a) ** 2
    rows = {"GAP-TV": x0, "GAP-TV + projection": x0 + S.At((y - S.A(x0)) / S.DD)}
    rows["GAP-TV + component substitution"] = x0 * (g / pp.clamp_min(1e-6))[None]
    info = dict(gain_pan=a, R=R)
    for name, Km in (("isotropic", None), ("isotropic + template", K)):
        x1, b = fuse(x0, w, g, R, Km)
        info[f"beta/{name}"] = b
        rows[f"GAP-TV + {name}"] = x1
        rows[f"GAP-TV + {name} + projection"] = x1 + S.At((y - S.A(x1)) / S.DD)
    if not os.path.exists(rf):   # no reference cube: outputs only (supplement figure)
        torch.save({kk: v.half().cpu() for kk, v in rows.items()}, f"{D}/x8b_outputs_scene{sc}.pt")
        print(sc, "no reference", info, flush=True)
        continue
    ref = t(sio.loadmat(rf)["img"]).permute(2, 0, 1)
    # evaluation transform: integer shift of the reference to the PAN frame, then PAN-gain scale
    q = torch.einsum("c,chw->hw", w, ref)
    nz = lambda z: (z - z.mean()) / z.std()  # noqa: E731
    Cc = torch.fft.ifft2(torch.fft.fft2(nz(p)) * torch.conj(torch.fft.fft2(nz(q)))).real
    i, j = divmod(int(Cc.argmax()), Cc.shape[1])
    dy = i if i < Cc.shape[0] / 2 else i - Cc.shape[0]
    dx = j if j < Cc.shape[1] / 2 else j - Cc.shape[1]
    refs = torch.roll(ref, (dy, dx), (1, 2))
    qs = torch.einsum("c,chw->hw", w, refs)
    k = float((qs * p).sum() / (qs * qs).sum())
    info.update(ref_shift=[dy, dx], ref_pan_corr=float(np.corrcoef(qs.cpu().numpy().ravel(), p.cpu().numpy().ravel())[0, 1]),
                gain_ref=k)
    crop = (slice(None), slice(B, -B), slice(B, -B))
    met = {}
    for kname, x in rows.items():
        xe = (x * a / k)[crop]
        met[kname] = dict(psnr=psnr8(xe, refs[crop]), ssim=ssim(xe, refs[crop]), sam=sam(xe, refs[crop]))
        print(sc, f"{kname:42s}", {u: round(v, 3) for u, v in met[kname].items()}, flush=True)
    print(sc, info, flush=True)
    res[f"scene{sc}"] = dict(info=info, rows=met)
    torch.save(dict({kk: v.half().cpu() for kk, v in rows.items()}, ref_shifted=refs.half().cpu()),
               f"{D}/x8b_outputs_scene{sc}.pt")
    json.dump(res, open(f"../results/FZ/x8b_{'_'.join(SCENES)}.json", "w"), indent=1)
print("DONE")
