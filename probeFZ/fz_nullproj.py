"""Direct projector onto ker(Phi) cap ker(G) for CASSI ( amendment).
Phi only mixes voxels of the same image row and G acts per pixel.  With Pi = I - Gh^T Gh the per-pixel projector onto
ker G (Gh = orthonormal row basis of G), the null-space projector is
    N w = q - Pi Phi^T K^+ Phi q,   q = Pi w,   K = Phi Pi Phi^T  (block diagonal over image rows, WD x WD per row),
with K^+ from a batched eigendecomposition (relative threshold tau).  Applied twice (one refinement step)."""
import torch


class NullProj:
    def __init__(self, phi, phit, G, H, WD, C, dev, taus=(1e-12,), chunk=32):
        G = G.double().to(dev)
        _, s, vt = torch.linalg.svd(G, full_matrices=True)
        kg = int((s > 1e-10 * s[0]).sum())
        self.Pi = torch.eye(C, device=dev, dtype=torch.float64) - vt[:kg].T @ vt[:kg]
        self.phi, self.phit, self.kg = phi, phit, kg
        cols = []
        for a0 in range(0, WD, chunk):
            a = torch.arange(a0, min(a0 + chunk, WD), device=dev)
            Y = torch.zeros(len(a), H, WD, device=dev, dtype=torch.float64)
            Y[torch.arange(len(a), device=dev), :, a] = 1.0
            cols.append(phi(self.pi(phit(Y))))                     # [m, H, WD]: column a of K_i for every row i
        K = torch.cat(cols, 0).permute(1, 2, 0).contiguous()        # [H, WD(b), WD(a)]
        K = 0.5 * (K + K.transpose(1, 2))
        lam, V = torch.linalg.eigh(K)
        lmax = lam.max(-1, keepdim=True).values.clamp_min(1e-300)
        self.Kp, self.gap = {}, {}
        for t in taus:
            keep = lam > t * lmax
            inv = torch.where(keep, 1.0 / lam.clamp_min(1e-300), torch.zeros_like(lam))
            self.Kp[t] = (V * inv[:, None, :]) @ V.transpose(1, 2)
            r = lam / lmax
            self.gap[t] = dict(min_kept=float(r[keep].min()), max_dropped=float(r[~keep].abs().max()) if (~keep).any() else 0.0,
                               n_dropped=int((~keep).sum()))
        self.taus = list(taus)

    def pi(self, x):
        return torch.einsum("cd,nd...->nc...", self.Pi, x)

    def once(self, w, t):
        q = self.pi(w)
        y = self.phi(q)
        s = torch.einsum("iba,nia->nib", self.Kp[t], y)
        return q - self.pi(self.phit(s))

    def __call__(self, w, t=None):
        t = self.taus[0] if t is None else t
        return self.once(self.once(w.double(), t), t)
