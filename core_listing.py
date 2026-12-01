import torch
import torch.nn.functional as F

# Tensors are [N, B, H, W] (scenes, bands, rows, columns). Phi / PhiT apply the CASSI operator and its adjoint.


def features(x0, xp, y, m, Phi, PhiT):
    """Five per-voxel features of the frozen reconstruction x0 (xp: output of its previous stage)."""
    box5 = lambda t: F.avg_pool2d(F.pad(t, (2, 2, 2, 2), mode="reflect"), 5, 1)
    gh = F.pad(x0[..., 1:, :] - x0[..., :-1, :], (0, 0, 0, 1))
    gw = F.pad(x0[..., :, 1:] - x0[..., :, :-1], (0, 1, 0, 0))
    return torch.stack([torch.log(x0.clamp(min=0) + 1e-3),          # brightness
                        torch.log(box5(gh ** 2 + gw ** 2) + 1e-7),  # local gradient energy
                        m.expand_as(x0),                            # aperture value
                        torch.log(PhiT(y - Phi(x0)).abs() + 1e-6),  # back-projected CASSI residual
                        torch.log((x0 - xp).abs() + 1e-6)], -1)     # change from the previous stage


def fit_log_variance(Z, band, e2, nb, iters=40):
    """log d = theta^T [standardized features, one-hot band], fitted to squared errors e2 by the
    Gaussian likelihood with Newton steps (line search and the isotonic recalibration omitted)."""
    X = torch.cat([(Z - Z.mean(0)) / Z.std(0), F.one_hot(band, nb)], 1).double()
    th = torch.zeros(X.shape[1], dtype=torch.float64)
    th[-nb:] = e2.mean().log()
    for _ in range(iters):
        r = e2 * torch.exp(-(X @ th))
        g = X.T @ (0.5 * (1 - r)) / len(r)
        H = (X * (0.5 * r)[:, None]).T @ X / len(r)
        th = th - torch.linalg.solve(H, g)
    return th


def template(e, d):
    """Unit-diagonal band template Gamma_0 from variance-normalized calibration errors."""
    z = (e / d.sqrt()).permute(0, 2, 3, 1).reshape(-1, e.shape[1]).double()
    S = z.T @ z / len(z)
    s = S.diagonal().sqrt()
    return S / s[:, None] / s[None, :]


def nll(e, d, Gam):
    """Mean Gaussian NLL per voxel with M_p = D_p^{1/2} Gam D_p^{1/2} (Eq. nll, constants dropped)."""
    L = torch.linalg.cholesky(Gam)
    z = (e / d.sqrt()).permute(0, 2, 3, 1).reshape(-1, e.shape[1]).double()
    quad = (z.T * torch.cholesky_solve(z.T, L)).sum(0)
    logdet = 2 * torch.log(L.diagonal()).sum() + d.log().permute(0, 2, 3, 1).reshape(-1, e.shape[1]).sum(1)
    return float((0.5 * (quad + logdet)).mean()) / e.shape[1]


def choose_shrinkage(e, d, folds, alphas=(0, .02, .05, .1, .2, .3, .5, 1)):
    """Leave-one-image-out choice of alpha in Gamma_alpha = (1 - alpha) Gamma_0 + alpha I."""
    eye = torch.eye(e.shape[1], dtype=torch.float64)
    score = {a: 0.0 for a in alphas}
    for tr, te in folds:
        G0 = template(e[tr], d[tr])
        for a in alphas:
            score[a] += nll(e[te], d[te], (1 - a) * G0 + a * eye)
    return min(alphas, key=score.get)


def fuse(x0, d, Gam, G, g, R):
    """Per-pixel update x1 = x0 + M G^T (G M G^T + R)^{-1} (g - G x0).
    G: [k, B] responses of k aligned camera channels, g: [N, k, H, W] images, R: [k] noise variances."""
    sd = d.sqrt()
    U = sd[:, None] * G[None, :, :, None, None]                     # D^{1/2} G^T
    GU = torch.einsum("bc,nkchw->nkbhw", Gam.float(), U)            # Gam D^{1/2} G^T
    V = torch.einsum("nkbhw,njbhw->nhwkj", U, GU).double() + torch.diag(R.double())
    r = (g - torch.einsum("kb,nbhw->nkhw", G, x0)).permute(0, 2, 3, 1)[..., None].double()
    u = torch.linalg.solve(V, r)[..., 0].float()
    return x0 + torch.einsum("nkbhw,nhwk->nbhw", sd[:, None] * GU, u)


def project(x, y, Phi, PhiT, PhiPhiT):
    """Euclidean projection onto {z : Phi z = y}; PhiPhiT is the diagonal of Phi Phi^T."""
    return x + PhiT((y - Phi(x)) / PhiPhiT.clamp_min(1e-8))
