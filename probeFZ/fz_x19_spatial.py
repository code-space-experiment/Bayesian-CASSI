"""FZ X19 (2026-11-01): spatial correlation of the reconstruction error (diagnostic).
x_p = CASSI projection of the backbone output, e = x* - x_p, u = e / sqrt(v_B) (whitened by the calibrated variances).
(a) spatial autocorrelation of u within a band at offsets 1, 2, 4, 8, 16 pixels (horizontal and vertical, averaged
    over bands and directions), and of the error along the PAN response, w^T e.
(b) oracle bound for a spatial extension: PAN at 40 dB (seed base 9500, s0), residual r = g - w^T x_p.  Linear
    regressions of e_b (every band) on (i) sqrt(v_b) r at the pixel, (ii) sqrt(v_b) r at the pixel and its 8
    neighbours, fitted on the ten KAIST scenes with ground truth (oracle for both); PSNR of x_p + e_hat after the
    CASSI projection.  The difference bounds what a linear spatial term could add.
Run (LRDUN root on 66): python ../experiments/probeFZ/fz_x19_spatial.py <B> -> results/FZ/x19_<B>.json"""
import json
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
from fz_common import dev, LOG, NC  # noqa: E402

base = sys.argv[1]
OFFS = [1, 2, 4, 8, 16]
t0 = time.time()
cal = Z.calibrate(base, log=lambda *a: None)
X, X0, XP, _ = Z.load_set(base, "kaist")
_, vB = Z.variances(cal, X, X0, XP)
w = Z.RESP["pan"][0]
res = dict(base=base)


def acorr(z, o):
    """mean correlation of z [..., H, W] with its shift by o pixels (horizontal and vertical)."""
    out = []
    for a, b in ((z[..., :, o:], z[..., :, :-o]), (z[..., o:, :], z[..., :-o, :])):
        a, b = a - a.mean((-2, -1), keepdim=True), b - b.mean((-2, -1), keepdim=True)
        out.append(float(((a * b).sum((-2, -1)) / (a.norm(dim=(-2, -1)) * b.norm(dim=(-2, -1)))).mean()))
    return float(np.mean(out))


with torch.no_grad():
    E, U, Rr, V, XPs, Ys = [], [], [], [], [], []
    for j in range(len(X)):
        xs, x0 = X[j:j + 1].to(dev), X0[j:j + 1].to(dev)
        y = Z.Phi(xs, Z.M4)
        xp = Z.reproj(x0, y)
        e = xs - xp
        v = vB[j:j + 1].to(dev)
        G, g, R = Z.cameras(["pan"], xs, "40dB/s0", 9500, j)
        r = g - torch.einsum("kc,nchw->nkhw", G, xp)
        E.append(e); U.append(e / v.sqrt()); Rr.append(r); V.append(v); XPs.append(xp); Ys.append(y)
    U = torch.cat(U)
    pe = torch.einsum("c,nchw->nhw", w, torch.cat(E))
    res["band_acorr"] = {o: acorr(U, o) for o in OFFS}
    res["pan_dir_acorr"] = {o: acorr(pe, o) for o in OFFS}
    LOG(base, "acorr", res["band_acorr"], "pan", res["pan_dir_acorr"])

    def feats(j, nb):
        r, v = Rr[j][0, 0], V[j][0]
        sv = v.sqrt()
        shifts = [(0, 0)] + ([(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy, dx) != (0, 0)] if nb else [])
        cols = []
        for dy, dx in shifts:
            rs = torch.roll(r, (dy, dx), (0, 1))
            cols.append(sv * rs[None])                      # [28,H,W]
        return torch.stack(cols, 1)                         # [28, S, H, W]

    out = {}
    for nb in (False, True):
        # per band b: e_b ~ sum_s beta_{b,s} * sqrt(v_b) r_s  (S coefficients per band, pooled over scenes)
        A_, B_ = None, None
        for j in range(len(X)):
            F = feats(j, nb)
            S = F.shape[1]
            Fm = F.reshape(NC, S, -1).double()
            em = E[j][0].reshape(NC, -1).double()
            a = torch.einsum("bsp,btp->bst", Fm, Fm)
            bb = torch.einsum("bsp,bp->bs", Fm, em)
            A_ = a if A_ is None else A_ + a
            B_ = bb if B_ is None else B_ + bb
        beta = torch.linalg.solve(A_ + 1e-9 * torch.eye(A_.shape[-1], device=dev, dtype=torch.float64), B_[..., None])[..., 0]
        ps = []
        for j in range(len(X)):
            F = feats(j, nb).double()
            eh = torch.einsum("bshw,bs->bhw", F, beta).float()[None]
            ps.append(Z.met(Z.reproj(XPs[j] + eh, Ys[j]), X[j:j + 1].to(dev)))
        out["neighbours" if nb else "pixel"] = float(np.mean(ps))
    out["projected_x0"] = float(np.mean([Z.met(XPs[j], X[j:j + 1].to(dev)) for j in range(len(X))]))
    res["oracle_pan40"] = out
    LOG(base, "oracle", out)
json.dump(res, open(f"{Z.OUT}/x19_{base}.json", "w"), indent=1)
LOG("DONE", f"{time.time() - t0:.0f}s")
