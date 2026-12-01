"""Spatially mixing camera operators, calibrated covariance operators, and PCG.

Pure PyTorch. Zero padding changes boundary variances in the default spatial
model; norm=True normalizes those variances. Check the returned true residual
before using a result.
"""
import math

import torch
import torch.nn.functional as Fn


def gauss1d(sig, rad):
    t = torch.arange(-rad, rad + 1, dtype=torch.float64)
    return torch.exp(-0.5 * (t / sig) ** 2)


def psf_kernels(C, smin=0.5, smax=2.0):
    """[C,1,K,K] separable Gaussians, sigma linear in band index, each summing to one."""
    sig = torch.linspace(smin, smax, C, dtype=torch.float64)
    rad = int(math.ceil(3 * smax))
    ks = []
    for s in sig:
        g = gauss1d(float(s), rad)
        k2 = torch.outer(g, g)
        ks.append(k2 / k2.sum())
    return torch.stack(ks)[:, None], rad


def corr_kernel(sig_h, rad=6):
    """2-D Gaussian h with ||h||_2 = 1, so that (h * h)(0) = 1."""
    g = gauss1d(sig_h, rad)
    h = torch.outer(g, g)
    return (h / h.pow(2).sum().sqrt())[None, None], rad


def conv_same(x, k, rad):
    """grouped 'same' convolution with zero padding; symmetric kernels -> self-adjoint."""
    C = x.shape[1]
    kk = k.to(x) if k.shape[0] == C else k.to(x).expand(C, 1, -1, -1)
    return Fn.conv2d(x, kk, padding=rad, groups=C)


class Camera:
    def __init__(self, resp, spatial, C):
        self.R = resp.double()
        self.sp = spatial
        self.s = {"avg2": 2, "avg4": 4}.get(spatial, 1)
        if spatial == "psf":
            self.kpsf, self.rpsf = psf_kernels(C)

    def G(self, x):
        x = x.double()
        if self.sp == "psf":
            x = conv_same(x, self.kpsf, self.rpsf)
        c = torch.einsum("kc,nchw->nkhw", self.R.to(x.device), x)
        if self.s > 1:
            c = Fn.avg_pool2d(c, self.s)
        return c

    def GT(self, z):
        z = z.double()
        if self.s > 1:
            z = z.repeat_interleave(self.s, -2).repeat_interleave(self.s, -1) / self.s ** 2
        c = torch.einsum("kc,nkhw->nchw", self.R.to(z.device), z)
        if self.sp == "psf":
            c = conv_same(c, self.kpsf, self.rpsf)
        return c

    def fft_pre(self, sd, Kb, Rv, H, W, scale=1.0, beta=0.0, sig_h=None):
        """circulant preconditioner for the psf camera: G M G^T + R with M replaced by its spatial average
        (band covariance mean_p sd_b sd_c Kb_bc, times the spectrum of Cs).  Returns r -> P^-1 r on [1,k,H,W]."""
        C = self.R.shape[1]
        dvc = sd.device
        sdf = sd[0].reshape(C, -1).double()
        Sb = scale * (sdf @ sdf.T) / sdf.shape[1] * Kb.double().to(dvc)

        def spec(k2, rad):
            pad = torch.zeros(H, W, dtype=torch.float64, device=dvc)
            pad[:2 * rad + 1, :2 * rad + 1] = k2.to(dvc)
            return torch.fft.fft2(torch.roll(pad, (-rad, -rad), (0, 1))).real
        kh = torch.stack([spec(self.kpsf[b, 0], self.rpsf) for b in range(C)])          # [C,H,W]
        cs = torch.ones(H, W, dtype=torch.float64, device=dvc)
        if beta > 0:
            h, rh = corr_kernel(sig_h)
            cs = (1 - beta) + beta * spec(h[0, 0], rh) ** 2
        R = self.R.to(dvc)
        A = torch.einsum("kb,bc,lc,bhw,chw->hwkl", R, Sb, R, kh, kh) * cs[..., None, None]
        A = A + Rv * torch.eye(R.shape[0], dtype=torch.float64, device=dvc)
        Ainv = torch.linalg.inv(A)

        def apply(r):
            rf = torch.fft.fft2(r[0].to(torch.complex128))
            return torch.fft.ifft2(torch.einsum("hwkl,lhw->khw", Ainv.to(torch.complex128), rf)).real[None]
        return apply

    def diag_pre(self, sd, Kb, scale=1.0):
        """Jacobi preconditioner diag(G M G^T) for the pixel-block model (spatial part of M and the blur ignored)."""
        R = self.R.to(sd.device)
        Mfull = sd[:, None] * Kb[None, :, :, None, None] * sd[:, :, None]
        d = scale * torch.einsum("kc,ncdhw,kd->nkhw", R, Mfull, R)
        if self.s > 1:
            d = Fn.avg_pool2d(d, self.s) / self.s ** 2
        return d


class Model:
    """norm=True (X38b): spatial part T^{-1/2} H H T^{-1/2}, T = diag(H H), so every pixel keeps unit diagonal
    under zero padding (the original Csp lowers the boundary variance)."""

    def __init__(self, sd, Kb, scale=1.0, beta=0.0, sig_h=None, norm=False):
        self.sd, self.Kb, self.scale, self.beta = sd.double(), Kb.double(), float(scale), float(beta)
        self.sig_h, self.norm = sig_h, bool(norm)
        if beta > 0:
            self.h, self.rh = corr_kernel(sig_h)
            if self.norm:
                ones = torch.ones(1, 1, *sd.shape[-2:], dtype=torch.float64, device=sd.device)
                self.tis = conv_same(ones, self.h.pow(2), self.rh).rsqrt()     # T^{-1/2}, [1,1,H,W]

    def Cs(self, v):
        if self.beta <= 0:
            return v
        u = v * self.tis if self.norm else v
        w = conv_same(conv_same(u, self.h, self.rh), self.h, self.rh)
        if self.norm:
            w = w * self.tis
        return (1 - self.beta) * v + self.beta * w

    def __call__(self, u):
        v = self.sd * u.double()
        v = torch.einsum("cd,ndhw->nchw", self.Kb.to(v.device), v)
        return self.scale * self.sd * self.Cs(v)

    def lam_max_bound(self):
        """upper bound on lambda_max(M): scale * max(var) * lambda_max(Kb) * lambda_max(Cs)."""
        lk = float(torch.linalg.eigvalsh(self.Kb).max())
        ls = 1.0
        if self.beta > 0:
            hh = float(self.h.abs().sum()) ** 2
            if self.norm:
                hh = hh * float(self.tis.max()) ** 2          # lambda_max(T^-1/2 H H T^-1/2) <= lambda_max(HH) / min T
            ls = (1 - self.beta) + self.beta * hh
        return self.scale * float(self.sd.max()) ** 2 * lk * ls


def dot(a, b):
    return float((a * b).sum())


@torch.no_grad()
def solve(cam, M, r, Rg, pd, tol=1e-12, maxit=30000):
    """PCG for (G M G^T + R) z = r on the camera grid.  Returns z, iterations, true relative residual,
    and the T3 bound sqrt(lambda_max(M) s^T M s) on ||delta - delta_*|| with s = G^T R^-1 (dual residual)."""
    r = r.double()
    Rg = Rg.double()

    def A(z):
        return cam.G(M(cam.GT(z))) + Rg * z
    z = torch.zeros_like(r)
    res = r.clone()
    nb = dot(r, r) ** 0.5
    if nb == 0:
        return z, 0, 0.0, 0.0
    pre = pd if callable(pd) else (lambda v: v / pd)
    s = pre(res)
    p = s.clone()
    rs = dot(res, s)
    it = 0
    while it < maxit:
        Ap = A(p)
        al = rs / dot(p, Ap)
        z = z + al * p
        res = res - al * Ap
        it += 1
        if dot(res, res) ** 0.5 / nb <= tol:
            break
        s = pre(res)
        rn = dot(res, s)
        p = s + (rn / rs) * p
        rs = rn
    tr = r - A(z)
    sprim = cam.GT(tr / Rg)
    t3 = (M.lam_max_bound() * max(dot(sprim, M(sprim)), 0.0)) ** 0.5
    return z, it, dot(tr, tr) ** 0.5 / nb, t3


def delta(cam, M, r, Rg, pd, **kw):
    """correction M G^T z;  returns delta and solver stats."""
    z, it, rel, t3 = solve(cam, M, r, Rg, pd, **kw)
    return M(cam.GT(z)), it, rel, t3


def sign_field(shape, seed, device):
    """per-pixel +-1, identical over bands: [N,1,H,W]."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    s = torch.randint(0, 2, (shape[0], 1, shape[2], shape[3]), generator=g).double() * 2 - 1
    return s.to(device)


def autocorr(u, rad=3):
    """same-band spatial autocorrelation of standardized errors u [N,C,H,W], offsets |d|_inf <= rad.
    Returns dict (dy,dx) -> correlation (mean of u(p) u(p+d) / mean u^2, averaged over bands and images)."""
    u = u.double()
    H, W = u.shape[-2:]
    den = u.pow(2).mean()
    out = {}
    for dy in range(-rad, rad + 1):
        for dx in range(-rad, rad + 1):
            a = u[..., max(0, -dy):H - max(0, dy), max(0, -dx):W - max(0, dx)]
            b = u[..., max(0, dy):H + min(0, dy), max(0, dx):W + min(0, dx)]
            out[(dy, dx)] = float((a * b).mean() / den)
    return out


def fit_spatial(ac, sig_grid=(0.5, 0.75, 1.0, 1.5, 2.0), rad=3):
    """least squares beta * (h*h)(d) ~ ac(d) over 0 < |d|_inf <= rad, beta clipped to [0,1]; best sigma."""
    best = None
    for sh in sig_grid:
        h, rh = corr_kernel(sh)
        hh = Fn.conv2d(h, h, padding=rh)[0, 0]          # (h*h) on offsets -rh..rh, centre value sum h^2 = 1
        c0 = hh.shape[-1] // 2
        xs, ys = [], []
        for (dy, dx), v in ac.items():
            if (dy, dx) == (0, 0):
                continue
            xs.append(float(hh[c0 + dy, c0 + dx]))
            ys.append(v)
        xs, ys = torch.tensor(xs, dtype=torch.float64), torch.tensor(ys, dtype=torch.float64)
        beta = float((xs * ys).sum() / (xs * xs).sum().clamp_min(1e-30))
        beta = min(max(beta, 0.0), 1.0)
        rss = float((ys - beta * xs).pow(2).sum())
        if best is None or rss < best[2]:
            best = (sh, beta, rss, float(ys.pow(2).sum()))
    return dict(sig_h=best[0], beta=best[1], rss=best[2], tss=best[3])
