"""FZ X8 (2026-10-28): real dual-camera data (ADRNN-XST indoor scene 4, 40 bands,
1024 x 1536).  The frozen reconstructor is DAUHST as released by the ADRNN-XST authors for their system (its output
file, not its weights); the rival is ADRNN-XST's released output for the same scene.  Nothing is trained or fitted on
the reference cube.
Measurement models (from the data file, shift step 1 as in their gen_meas_torch_batch):
  CASSI y = b Phi x,  Phi x = sum_c Mask_c * shift_c(x_c);   PAN p = a w^T x  (w: measured response).
  a, b: least-squares gains of the measurements against the DAUHST output (puts the measurements in its scale).
  PAN noise sigma: Donoho MAD of the finest diagonal Haar band of p.
Error models (no calibration on this system is possible without the network):
  A_beta : isotropic, scale beta by the PAN innovation likelihood (as X13), grid logspace(-8, 1, 181)
  AT_beta: isotropic variance with the spectral template KA of DAUHST calibrated on our simulation (fz_common.calibrate,
           28 KAIST wavelengths), interpolated to the 40 wavelengths of this system; beta as above
Each with and without the projection onto the CASSI measurement (b Phi x = y).
No reference cube exists for this scene (the six released references show other objects, 
metrics are relative residuals against the CASSI measurement (not used by the PAN update) and the PAN image.
Run (LRDUN root on 66): python ../experiments/probeFZ/fz_x8_real.py <real_dir> -> results/FZ/x8_real.json
Other scenes / backbones (defaults reproduce the DAUHST run): env X8_MEAS (meas_indoor04), X8_BB (DAUHST, file
released/<BB>.mat), X8_KA (DAUHST, template KA_<KA>.pt), X8_RIVAL (ADRNN_a_1028 or none), X8_TAG (output suffix)."""
import json
import os
import sys

import numpy as np
import scipy.io as sio
import torch

D = sys.argv[1]
MEAS, BB = os.environ.get("X8_MEAS", "meas_indoor04"), os.environ.get("X8_BB", "DAUHST")
KAN, RIV = os.environ.get("X8_KA", "DAUHST"), os.environ.get("X8_RIVAL", "ADRNN_a_1028")
TAG = os.environ.get("X8_TAG", "")
dev = "cuda" if torch.cuda.is_available() else "cpu"
NC, STEP = 40, 1
LAM40 = [463, 466, 470, 473, 477, 479, 481, 485, 490, 493, 495, 501, 505, 509, 513, 517, 522, 526, 530, 535, 541, 546,
         550, 553, 559, 563, 570, 575, 582, 589, 596, 607, 613, 618, 627, 637, 648, 659, 671, 684]
LAM28 = [453.5, 457.5, 462, 466, 471.5, 476.5, 481.5, 487, 492.5, 498, 504, 510, 516, 522.5, 529.5, 536.5, 544, 551.5,
         558.5, 567.5, 575.5, 584.5, 594.5, 604, 614.5, 625, 636.5, 648]
assert len(LAM40) == NC and len(LAM28) == 28


def loadmat(f):
    try:
        d = sio.loadmat(f)
        return {k: v for k, v in d.items() if not k.startswith("__")}
    except NotImplementedError:
        import h5py
        h = h5py.File(f, "r")
        return {k: np.array(h[k]) for k in h.keys()}


def t(a):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)


m = loadmat(f"{D}/{MEAS}.mat")
y, p, Mk = t(m["cassiInput"]), t(m["panInput"]), t(m["Mask"]).permute(2, 0, 1)        # Mk [40, H, W+39]
w = t(m["cameraSpectralResponse"].ravel())
x0 = t(loadmat(f"{D}/released/{BB}.mat")["pred"]).permute(2, 0, 1)                          # [40, H, W]
xr = None if RIV == "none" else t(loadmat(f"{D}/released/{RIV}.mat")["pred"]).permute(2, 0, 1)
H, W = x0.shape[1:]
KA = torch.load(f"{D}/KA_{KAN}.pt").double()


def Phi(x):
    out = torch.zeros(H, W + (NC - 1) * STEP, device=dev)
    for c in range(NC):
        out[:, STEP * c:STEP * c + W] += Mk[c, :, STEP * c:STEP * c + W] * x[c]
    return out


def PhiT(r):
    return torch.stack([Mk[c, :, STEP * c:STEP * c + W] * r[:, STEP * c:STEP * c + W] for c in range(NC)])


DD = sum(Mk[c] ** 2 for c in range(NC))
yy, pp = Phi(x0), torch.einsum("c,chw->hw", w, x0)
b = float((yy * y).sum() / (yy * yy).sum())
a = float((pp * p).sum() / (pp * pp).sum())
hh = (p[0::2, 0::2] - p[0::2, 1::2] - p[1::2, 0::2] + p[1::2, 1::2]) / 2
sig = float(hh.abs().median() / 0.6745)
R = (sig / a) ** 2                     # PAN noise variance in the x0 scale (g = p / a)
g = p / a


def global_shift(u, v):
    """subpixel (dy, dx) such that rolling v by it best matches u (phase correlation + parabola)."""
    nz = lambda z: (z - z.mean()) / z.std()  # noqa: E731
    C = torch.fft.ifft2(torch.fft.fft2(nz(u)) * torch.conj(torch.fft.fft2(nz(v)))).real
    i, j = divmod(int(C.argmax()), C.shape[1])
    par = lambda a_, b_, c_: 0.5 * float(a_ - c_) / float(a_ - 2 * b_ + c_)  # noqa: E731
    sy = par(C[i - 1, j], C[i, j], C[(i + 1) % C.shape[0], j])
    sx = par(C[i, j - 1], C[i, j], C[i, (j + 1) % C.shape[1]])
    dy = i if i < C.shape[0] / 2 else i - C.shape[0]
    dx = j if j < C.shape[1] / 2 else j - C.shape[1]
    return dy + sy, dx + sx


def fourier_shift(z, dy, dx):
    ky = torch.fft.fftfreq(z.shape[0], device=dev)[:, None]
    kx = torch.fft.fftfreq(z.shape[1], device=dev)[None, :]
    return torch.fft.ifft2(torch.fft.fft2(z) * torch.exp(-2j * torch.pi * (ky * dy + kx * dx))).real


REG = len(sys.argv) > 2 and sys.argv[2] == "reg"
if REG:   # X8-A2: register the PAN image to the reconstructor frame (measurement + backbone output only)
    sh = global_shift(p, pp)                 # p ~ roll(w^T x0, sh)
    p = fourier_shift(p, -sh[0], -sh[1])
    a = float((pp * p).sum() / (pp * pp).sum())
    g = p / a


def interp_template(K28):
    l28, l40 = np.array(LAM28), np.clip(np.array(LAM40, float), LAM28[0], LAM28[-1])
    i = np.interp(l40, l28, np.arange(28))
    lo = np.floor(i).astype(int).clip(0, 26)
    f = i - lo
    K = K28.cpu().numpy()
    Kr = (1 - f)[:, None] * K[lo] + f[:, None] * K[lo + 1]
    K40 = (1 - f)[None, :] * Kr[:, lo] + f[None, :] * Kr[:, lo + 1]
    K40 = 0.5 * (K40 + K40.T)
    ev, V = np.linalg.eigh(K40)
    K40 = (V * ev.clip(1e-6)) @ V.T
    d = np.sqrt(np.diag(K40))
    return torch.as_tensor(K40 / d[:, None] / d[None, :], device=dev)


K40 = interp_template(KA)
BETAS = torch.logspace(-8, 1, 181, dtype=torch.float64)


def fuse(K):
    """single PAN channel: x1 = x0 + beta K w (beta w^T K w + R)^-1 (g - w^T x0), beta by innovation NLL."""
    Kw = (K @ w.double()) if K is not None else w.double()
    s0 = float(w.double() @ Kw)
    r = (g - torch.einsum("c,chw->hw", w, x0)).double()
    n, rr = r.numel(), float((r * r).sum())
    nll = [rr / (bt * s0 + R) + n * np.log(bt * s0 + R) for bt in BETAS.tolist()]
    bt = float(BETAS[int(np.argmin(nll))])
    x1 = x0 + (bt * Kw[:, None, None] * r[None] / (bt * s0 + R)).float()
    return x1, bt


def proj(x):
    return x + PhiT((y / b - Phi(x)) / DD.clamp_min(1e-8))


def psnr8(x, r):
    xq, rq = (x.clamp(0, 1) * 255).round(), (r.clamp(0, 1) * 255).round()
    mse = ((xq - rq) ** 2).mean(dim=(1, 2))
    return float((10 * torch.log10(255 ** 2 / mse)).mean())


def sam(x, r):
    num, den = (x * r).sum(0), x.norm(dim=0) * r.norm(dim=0)
    ok = den > 0
    return float(torch.rad2deg(torch.arccos((num[ok] / den[ok]).clamp(-1, 1))).mean())


def ssim(x, r):
    import torch.nn.functional as Fn
    import math
    gk = torch.tensor([math.exp(-(i - 5) ** 2 / 4.5) for i in range(11)], device=dev)
    gk = (gk / gk.sum())[:, None] @ (gk / gk.sum())[None]
    wk = gk[None, None].expand(NC, 1, 11, 11).contiguous()
    xa, ra = x.clamp(0, 1)[None], r.clamp(0, 1)[None]
    cv = lambda z: Fn.conv2d(z, wk, padding=5, groups=NC)  # noqa: E731
    m1, m2 = cv(xa), cv(ra)
    s1, s2, s12 = cv(xa * xa) - m1 ** 2, cv(ra * ra) - m2 ** 2, cv(xa * ra) - m1 * m2
    return float((((2 * m1 * m2 + 1e-4) * (2 * s12 + 9e-4)) / ((m1 ** 2 + m2 ** 2 + 1e-4) * (s1 + s2 + 9e-4))).mean())


def met(x):
    """no reference exists for this scene: consistency with the CASSI measurement, which the PAN update
    does not use, and with the PAN image (fitted in its own scale for each row)."""
    yx = Phi(x)
    bx = float((yx * y).sum() / (yx * yx).sum())
    px = torch.einsum("c,chw->hw", w, x)
    ax = float((px * p).sum() / (px * px).sum())
    return dict(cassi_rel_resid=float((y - bx * yx).norm() / y.norm()), pan_rel_resid=float((p - ax * px).norm() / p.norm()))


res = dict(registered=REG, shift=(list(sh) if REG else None), gain_pan=a, gain_cassi=b, pan_sigma=sig, R=R,
           cassi_rel_resid_x0=float((y / b - Phi(x0)).norm() / (y / b).norm()),
           pan_rel_resid_x0=float((g - torch.einsum("c,chw->hw", w, x0)).norm() / g.norm()))
rows = {BB: x0, f"{BB} + projection": proj(x0)}
if xr is not None:
    rows["ADRNN-XST"] = xr
for name, K in (("isotropic", None), ("isotropic + template", K40)):
    x1, bt = fuse(K)
    res[f"beta/{name}"] = bt
    rows[f"{BB} + {name}"] = x1
    rows[f"{BB} + {name} + projection"] = proj(x1)
res["rows"] = {k: met(v) for k, v in rows.items()}
for k, v in res["rows"].items():
    print(f"{k:40s} CASSI {v['cassi_rel_resid']:.4f}  PAN {v['pan_rel_resid']:.4f}", flush=True)
print({k: v for k, v in res.items() if k != "rows"})
torch.save({k: v.half().cpu() for k, v in rows.items()}, f"{D}/x8_outputs{TAG}{'_reg' if REG else ''}.pt")
json.dump(res, open(f"../results/FZ/x8_real{TAG}{'_reg' if REG else ''}.json", "w"), indent=1)
