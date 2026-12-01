"""Quantized and saturated camera readouts as interval constraints.

Pure PyTorch. Scalar truncated moments are exact for the Gaussian working
model; multichannel moments use expectation propagation.
"""
import math

import torch

SQ2 = math.sqrt(2.0)
SQ2PI = math.sqrt(2.0 / math.pi)


def _phi(t):
    return torch.where(torch.isfinite(t), torch.exp(-0.5 * t * t) / math.sqrt(2 * math.pi), torch.zeros_like(t))


def trunc_moments(m, v, lo, hi):
    """mean, variance of N(m, v) truncated to [lo, hi] (lo may be -inf, hi may be +inf); float64, stable in tails."""
    s = v.sqrt()
    a, b = (lo - m) / s, (hi - m) / s
    flip = (a + b) < 0                     # mirror so that the interval is not entirely in the left tail
    a, b = torch.where(flip, -b, a), torch.where(flip, -a, b)
    tail = a > 0
    # right-tail branch (0 < a < b <= inf)
    at = torch.where(tail, a, torch.ones_like(a))
    bt = torch.where(tail, b, 2 * torch.ones_like(b))
    binf = torch.isinf(bt)
    bfin = torch.where(binf, at + 1, bt)
    la = SQ2PI / torch.special.erfcx(at / SQ2)                      # phi(a) / Phibar(a)
    d = -0.5 * (bfin * bfin - at * at)                                # log(phi(b)/phi(a)) <= 0
    one_m_e = torch.where(binf, torch.ones_like(d), -torch.expm1(d))
    logq = torch.log(torch.special.erfcx(bfin / SQ2)) - torch.log(torch.special.erfcx(at / SQ2))
    one_m_r = torch.where(binf, torch.ones_like(d), -torch.expm1(d + logq))
    be = torch.where(binf, torch.zeros_like(d), bfin * torch.exp(d))
    lam_t = la * one_m_e / one_m_r
    t2_t = la * (at - be) / one_m_r
    # straddling branch (a <= 0 <= b, either may be infinite)
    Z = torch.special.ndtr(b) - torch.special.ndtr(a)
    Z = Z.clamp_min(1e-300)
    pa, pb = _phi(a), _phi(b)
    apa = torch.where(torch.isfinite(a), a * pa, torch.zeros_like(a))
    bpb = torch.where(torch.isfinite(b), b * pb, torch.zeros_like(b))
    lam_s = (pa - pb) / Z
    t2_s = (apa - bpb) / Z
    lam = torch.where(tail, lam_t, lam_s)
    t2 = torch.where(tail, t2_t, t2_s)
    mean = m + s * torch.where(flip, -lam, lam)
    var = v * (1 + t2 - lam * lam)
    return mean, var.clamp(min=1e-14 * v, max=v)


def ep_box(mu0, S0, lo, hi, sweeps=12):
    """EP for N(mu0, S0) [P,k],[P,k,k] times prod_i 1{lo_i <= w_i <= hi_i}.  Returns (mean [P,k], cov [P,k,k]).
    k = 1 is exact after one sweep."""
    P, k = mu0.shape
    Li = torch.linalg.inv(S0)
    h0 = (Li @ mu0[..., None])[..., 0]
    tau = torch.zeros_like(mu0)
    nu = torch.zeros_like(mu0)
    mu, S = mu0.clone(), S0.clone()
    for _ in range(1 if k == 1 else sweeps):
        for i in range(k):
            s2, mi = S[:, i, i], mu[:, i]
            tc = (1 / s2 - tau[:, i]).clamp_min(1e-300)
            nc = mi / s2 - nu[:, i]
            vc, mc = 1 / tc, nc / tc
            mh, vh = trunc_moments(mc, vc, lo[:, i], hi[:, i])
            tau[:, i] = (1 / vh - tc).clamp_min(0)
            nu[:, i] = mh / vh - nc
            S = torch.linalg.inv(Li + torch.diag_embed(tau))
            mu = (S @ (h0 + nu)[..., None])[..., 0]
    return mu, S


def srgb(t):
    return torch.where(t <= 0.0031308, 12.92 * t, 1.055 * t.clamp_min(0.0031308) ** (1 / 2.4) - 0.055)


def srgb_inv(c):
    return torch.where(c <= 0.04045, c / 12.92, ((c.clamp_min(0.04045) + 0.055) / 1.055) ** 2.4)


def readout(w, W, bits, tone):
    """codes and the w-intervals they imply.  w [..], W scalar white level.  -> code, lo, hi, w_hat (code centre)."""
    L = 2 ** bits - 1
    f, fi = (srgb, srgb_inv) if tone == "srgb" else ((lambda t: t), (lambda t: t))
    c = torch.round(L * f((w / W).clamp(0, 1)))
    lo = W * fi(((c - 0.5) / L).clamp(0, 1))
    hi = W * fi(((c + 0.5) / L).clamp(0, 1))
    lo = torch.where(c <= 0, torch.full_like(lo, -math.inf), lo)
    hi = torch.where(c >= L, torch.full_like(hi, math.inf), hi)
    w_hat = W * fi(c / L)
    return c, lo, hi, w_hat, L


def shift_resp(R, delta):
    """rows of R [k,C] shifted by delta bands (linear interpolation, zero outside), renormalised to unit sum."""
    C = R.shape[1]
    t = torch.arange(C, dtype=R.dtype, device=R.device) - delta
    i0 = torch.floor(t).long()
    fr = t - i0
    out = torch.zeros_like(R)
    for i, wgt in ((i0, 1 - fr), (i0 + 1, fr)):
        ok = (i >= 0) & (i < C)
        out[:, ok] += wgt[ok] * R[:, i[ok]]
    return out / out.sum(1, keepdim=True)
