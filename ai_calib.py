"""AI: independent error model M for a frozen CASSI-only base + one-shot fusion of a NEW real measurement.  Inference only.

    x1 = x0 + M G^T (G M G^T + R_g)^-1 (g - G x0)      (per pixel: 1x1 for pan / in2set, 3x3 for rgb)
    no new measurement -> x0 returned unchanged (checked with torch.equal).

Error models (all fitted on the Harvard dev crops only; choices by leave-one-image-out over the 5 dev images):
    A   v = sigma^2 (one scalar per base = dev mean e^2)
    B1  isotonic regression of e^2 on one feature (best dev-LOIO NLL among the features)
    B2  log v = theta . [standardised log-features, band one-hot]  (Gaussian NLL, convex, Newton) + isotonic recalibration
    B   = B1 or B2, whichever has the lower dev-LOIO NLL
    C   M = D^1/2 K D^1/2, D = B, K = (1 - a) K0 + a I, K0 = unit-diagonal uncentred 2nd moment of e / sqrt(v_B)
    A+K (exploratory): D = sigma^2, K from e / sigma
    refs (use KAIST truth, reference only): C-oracleK (K0 from KAIST, a = 0)
Features: brightness x0, local gradient energy (5x5 box of |grad x0|^2), mask m(h,w), |Phi^T(y - Phi x0)|, |x0 - x_prev|;
v2 also 1/w9 and |x0 - mu9|.
Run (LRDUN root on 66):  python ../experiments/ai_calib.py   ->  ../results/AI/calib.json
"""
import json
import math
import os
import sys
import time

import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as Fn

sys.path.insert(0, ".")
sys.path.insert(0, "../experiments")
from model.simu.physical_op import Phi, PhiT  # noqa: E402
from kp_utils import NC, psnr_paper, side_weights  # noqa: E402
from kp_utils import sam, ssim  # noqa: E402

dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
R = "../results/AI"
ALPHAS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
CAMS = ["pan", "rgb", "in2set"]
VFLOOR = 1e-10
LOG2PI = math.log(2 * math.pi)
NSUB = 2_000_000


# ------------------------------------------------------------------ features
def box5(t):
    return Fn.avg_pool2d(Fn.pad(t, (2, 2, 2, 2), mode="reflect"), 5, 1)


@torch.no_grad()
def features(x0, xp, gt, mask, extra):
    """x0, xp, gt: [N,28,H,W] (cpu) -> dict of [N,28,H,W] gpu float32 feature maps + e."""
    m4 = mask.unsqueeze(1)
    out = {}
    for j in range(len(x0)):
        x = x0[j:j + 1].to(dev)
        t = gt[j:j + 1].to(dev)
        y = Phi(t, m4)
        gh = Fn.pad(x[..., 1:, :] - x[..., :-1, :], (0, 0, 0, 1))
        gw = Fn.pad(x[..., :, 1:] - x[..., :, :-1], (0, 1, 0, 0))
        f = dict(e=x - t,
                 bright=torch.log(x.clamp(min=0) + 1e-3),
                 grad=torch.log(box5(gh ** 2 + gw ** 2) + 1e-7),
                 mask=m4.expand_as(x).clone(),
                 resid=torch.log(PhiT(y - Phi(x, m4), m4).abs() + 1e-6),
                 stage=torch.log((x - xp[j:j + 1].to(dev)).abs() + 1e-6))
        if extra is not None:
            f["invw"] = torch.log(1.0 / (extra["w"][j:j + 1].to(dev) + 1e-6))
            f["dmu"] = torch.log((x - extra["mu"][j:j + 1].to(dev)).abs() + 1e-6)
        for k, v in f.items():
            out.setdefault(k, []).append(v if k == "e" else v.half())
    return {k: torch.cat(v) for k, v in out.items()}


# ------------------------------------------------------------------ isotonic (binned PAVA) and log-linear fit
def pava(y, w):
    y, w = list(map(float, y)), list(map(float, w))
    blocks = []  # [value, weight, count]
    for yi, wi in zip(y, w):
        blocks.append([yi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, c2 = blocks.pop()
            v1, w1, c1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    out = []
    for v, _, c in blocks:
        out += [v] * c
    return np.array(out)


def iso_fit(s, e2, nb=256, increasing=None):
    s, e2 = s.double(), e2.double()
    edges = torch.quantile(s[:min(len(s), 2_000_000)].float(), torch.linspace(0, 1, nb + 1, device=s.device)).double()
    inner = torch.unique(edges[1:-1])
    idx = torch.bucketize(s, inner)
    nbin = len(inner) + 1
    cnt = torch.bincount(idx, minlength=nbin).double()
    sm = torch.bincount(idx, weights=e2, minlength=nbin)
    keep = cnt > 0
    mean = torch.where(keep, sm / cnt.clamp(min=1), torch.zeros_like(sm)).cpu().numpy()
    c = cnt.cpu().numpy()
    if increasing is None:
        a = s[:1_000_000].cpu().numpy()
        b = e2[:1_000_000].cpu().numpy()
        increasing = np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1] >= 0
    k = c > 0
    vals = np.zeros(nbin)
    seq_y, seq_w = mean[k], c[k]
    if increasing:
        fit = pava(seq_y, seq_w)
    else:
        fit = pava(seq_y[::-1], seq_w[::-1])[::-1]
    vals[k] = fit
    # empty bins: copy nearest non-empty
    last = None
    for i in range(nbin):
        if k[i]:
            last = vals[i]
        elif last is not None:
            vals[i] = last
    if not k[0]:
        vals[:np.argmax(k)] = vals[np.argmax(k)]
    return dict(inner=inner, vals=torch.tensor(np.maximum(vals, VFLOOR), device=s.device), increasing=bool(increasing))


def iso_pred(model, s):
    return model["vals"][torch.bucketize(s.double(), model["inner"])].float()


def design(F, names, sel=None):
    """Design matrix columns (standardisation applied later) for voxels sel (flat index) or all."""
    cols = []
    for n in names:
        v = F[n].reshape(-1)
        cols.append(v[sel] if sel is not None else v)
    return torch.stack(cols, 1).float()


def band_index(shape, sel=None):
    N, C, H, W = shape
    b = torch.arange(C, device=dev).view(1, C, 1, 1).expand(N, C, H, W).reshape(-1)
    return b[sel] if sel is not None else b


def loglin_fit(X, b, e2, iters=40):
    mu, sd = X.mean(0), X.std(0).clamp(min=1e-8)
    Z = torch.cat([((X - mu) / sd).double(), Fn.one_hot(b, NC).double()], 1)
    th = torch.zeros(Z.shape[1], dtype=torch.float64, device=dev)
    th[X.shape[1]:] = math.log(float(e2.mean()))
    e2 = e2.double()

    def loss(t):
        s = Z @ t
        return 0.5 * (s + e2 * torch.exp(-s)).mean()

    L = loss(th)
    for _ in range(iters):
        s = Z @ th
        r = e2 * torch.exp(-s)
        g = Z.t() @ (0.5 * (1 - r)) / len(r)
        Hm = (Z * (0.5 * r)[:, None]).t() @ Z / len(r) + 1e-9 * torch.eye(Z.shape[1], dtype=torch.float64, device=dev)
        step = torch.linalg.solve(Hm, g)
        t = 1.0
        while t > 1e-4:
            cand = th - t * step
            Lc = loss(cand)
            if Lc <= L:
                break
            t /= 2
        if Lc > L:
            break
        done = L - Lc < 1e-10
        th, L = cand, Lc
        if done:
            break
    return dict(mu=mu, sd=sd, th=th, nf=X.shape[1])


def loglin_score(model, X, b):
    Z = torch.cat([((X - model["mu"]) / model["sd"]).double(), Fn.one_hot(b, NC).double()], 1)
    return (Z @ model["th"]).float()


# ------------------------------------------------------------------ error models
class ErrModel:
    """Fitted on a subset of crops (fit_idx); predicts v for any feature dict."""

    def __init__(self, kind, F, fit_idx, names, feat=None, K=None, sigma2=None):
        self.kind, self.names, self.feat, self.K = kind, names, feat, K
        e = F["e"][fit_idx]
        e2 = (e ** 2).reshape(-1)
        n = e2.numel()
        g = torch.Generator(device=dev).manual_seed(0)
        sel = torch.randint(0, n, (min(n, NSUB),), device=dev, generator=g)
        self.sigma2 = float(e2.mean()) if sigma2 is None else sigma2
        if kind == "B1":
            s = F[feat][fit_idx].reshape(-1)[sel]
            self.iso = iso_fit(s, e2[sel])
        elif kind == "B2":
            sub = {k: F[k][fit_idx] for k in names}
            X = design(sub, names, sel)
            b = band_index(e.shape, sel)
            self.ll = loglin_fit(X, b, e2[sel])
            s = loglin_score(self.ll, X, b)
            self.iso = iso_fit(s, e2[sel], increasing=True)

    def v(self, F, idx=None):
        e = F["e"] if idx is None else F["e"][idx]
        if self.kind == "A":
            return torch.full_like(e, self.sigma2)
        out = []
        rows = list(range(e.shape[0])) if idx is None else [int(i) for i in idx]
        if self.kind == "B1":
            return torch.cat([iso_pred(self.iso, F[self.feat][j:j + 1].reshape(-1)).view(1, *e.shape[1:]) for j in rows])
        for j in rows:
            sub = {k: F[k][j:j + 1] for k in self.names}
            X = design(sub, self.names)
            b = band_index(sub[self.names[0]].shape)
            out.append(iso_pred(self.iso, loglin_score(self.ll, X, b)).view(1, *e.shape[1:]))
        return torch.cat(out)


def nll_diag(e, v):
    return 0.5 * (LOG2PI + torch.log(v) + e ** 2 / v)


def estimate_K0(e, v):
    z = (e / v.sqrt()).permute(0, 2, 3, 1).reshape(-1, NC).double()
    S = z.t() @ z / len(z)
    d = S.diagonal().sqrt()
    return (S / d[:, None] / d[None, :]).float()


def shrink(K0, a):
    return (1 - a) * K0 + a * torch.eye(NC, device=dev)


def nll_joint(e, v, K):
    """per-pixel 28-d Gaussian NLL with M = D^1/2 K D^1/2; returns per-crop mean per voxel."""
    Kd = K.double()
    L = torch.linalg.cholesky(Kd)
    ld = 2 * torch.log(L.diagonal()).sum()
    out = []
    for j in range(e.shape[0]):
        z = (e[j] / v[j].sqrt()).reshape(NC, -1).double()
        q = torch.cholesky_solve(z, L)
        quad = (z * q).sum(0)
        tot = 0.5 * (NC * LOG2PI + torch.log(v[j].double()).reshape(NC, -1).sum(0) + ld + quad)
        out.append(float(tot.mean()) / NC)
    return np.array(out)


# ------------------------------------------------------------------ fusion
@torch.no_grad()
def fuse(x0, d, K, G, g, Rg):
    """x0, d: [1,28,H,W]; K: [28,28] or None (= I); G: [k,28]; g: [1,k,H,W] or None; Rg: scalar noise variance."""
    if g is None:
        return x0
    sd = d.sqrt()
    U = sd[:, None] * G[None, :, :, None, None]                      # [1,k,28,H,W]
    KU = torch.einsum("cd,nkdhw->nkchw", K, U) if K is not None else U
    S = torch.einsum("nkchw,njchw->nhwkj", U, KU).double()          # G M G^T
    k = G.shape[0]
    jit = 1e-9 * S.diagonal(dim1=-2, dim2=-1).mean(-1)
    S = S + (Rg + jit)[..., None, None] * torch.eye(k, device=dev, dtype=torch.float64)
    r = (g - torch.einsum("kc,nchw->nkhw", G, x0)).permute(0, 2, 3, 1)[..., None].double()
    z = torch.linalg.solve(S, r)[..., 0].float()                     # [1,H,W,k]
    return x0 + torch.einsum("nkchw,nhwk->nchw", sd[:, None] * KU, z)


def metrics(x, gt):
    return dict(psnr=psnr_paper(x[0], gt[0]), ssim=ssim(x, gt), sam=sam(x, gt))


def boot_ci(diff, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    diff = np.asarray(diff)
    bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    torch.cuda.set_per_process_memory_fraction(6.0 / 24.0)
    mask = torch.from_numpy(sio.loadmat("data/mask/simu/mask.mat")["mask"]).float().to(dev)[None]
    GT = torch.load(f"{R}/gt.pt")
    img = np.array([c["img"] for c in GT["meta"]])
    # post-hoc option (default off): drop dev images, e.g. AI_EXCL=4; AI_BASES=L9; AI_OUT=calib_excl4.json
    excl = [int(v) for v in os.environ.get("AI_EXCL", "").split(",") if v]
    keep = np.array([i not in excl for i in img])
    GT["dev"] = GT["dev"][torch.from_numpy(keep)]
    img = img[keep]
    imgs = sorted(set(img.tolist()))
    OUT = {}
    for base in os.environ.get("AI_BASES", "L9,C4k,v2").split(","):
        Dm = torch.load(f"{R}/dump_{base}.pt")
        for k in Dm["dev"]:
            Dm["dev"][k] = Dm["dev"][k][torch.from_numpy(keep)]
        ex_d = dict(w=Dm["dev"]["w"], mu=Dm["dev"]["mu"]) if base == "v2" else None
        ex_k = dict(w=Dm["kaist"]["w"], mu=Dm["kaist"]["mu"]) if base == "v2" else None
        Fd = features(Dm["dev"]["x0"], Dm["dev"]["xp"], GT["dev"], mask, ex_d)
        Fk = features(Dm["kaist"]["x0"], Dm["kaist"]["xp"], GT["kaist"], mask, ex_k)
        del Dm
        names = [k for k in Fd if k != "e"]
        res = dict(features=names)
        # ---------- dev leave-one-image-out
        folds = [(np.where(img != i)[0], np.where(img == i)[0]) for i in imgs]
        loio = {}

        def cv(make):
            tot, cnt = 0.0, 0
            for tr, te in folds:
                mdl = make(tr)
                v = mdl.v(Fd, te)
                nl = nll_diag(Fd["e"][te], v)
                tot += float(nl.sum())
                cnt += nl.numel()
            return tot / cnt

        loio["A"] = cv(lambda tr: ErrModel("A", Fd, tr, names))
        for f in names:
            loio[f"B1:{f}"] = cv(lambda tr, f=f: ErrModel("B1", Fd, tr, names, feat=f))
        loio["B2"] = cv(lambda tr: ErrModel("B2", Fd, tr, names))
        b1best = min(names, key=lambda f: loio[f"B1:{f}"])
        Bkind = "B2" if loio["B2"] < loio[f"B1:{b1best}"] else "B1"
        res["dev_loio_nll"] = loio
        res["B_choice"] = dict(kind=Bkind, b1_feature=b1best)
        print(base, "dev LOIO NLL", json.dumps({k: round(v, 4) for k, v in loio.items()}), "->", Bkind, b1best, flush=True)

        def makeB(tr):
            return ErrModel(Bkind, Fd, tr, names, feat=b1best)

        # alpha for C and A+K (LOIO joint NLL)
        jn = {"C": {a: [] for a in ALPHAS}, "AK": {a: [] for a in ALPHAS}}
        for tr, te in folds:
            for tag, mk in (("C", makeB), ("AK", lambda tr: ErrModel("A", Fd, tr, names))):
                mdl = mk(tr)
                K0 = estimate_K0(Fd["e"][tr], mdl.v(Fd, tr))
                vte = mdl.v(Fd, te)
                for a in ALPHAS:
                    jn[tag][a].append(nll_joint(Fd["e"][te], vte, shrink(K0, a)))
        jsum = {tag: {a: float(np.mean(np.concatenate(v))) for a, v in d.items()} for tag, d in jn.items()}
        # (crops have equal voxel counts, so the crop mean equals the voxel mean)
        aC = min(ALPHAS, key=lambda a: jsum["C"][a])
        aAK = min(ALPHAS, key=lambda a: jsum["AK"][a])
        res["dev_loio_joint_nll"] = {tag: {str(a): v for a, v in d.items()} for tag, d in jsum.items()}
        res["alpha"] = dict(C=aC, AK=aAK)
        print(base, "alpha C", aC, "AK", aAK, json.dumps(res["dev_loio_joint_nll"]), flush=True)

        # ---------- final fit on all dev crops
        allidx = np.arange(len(img))
        mA = ErrModel("A", Fd, allidx, names)
        mB = makeB(allidx)
        K0C = estimate_K0(Fd["e"], mB.v(Fd))
        K0A = estimate_K0(Fd["e"], mA.v(Fd))
        KC, KA = shrink(K0C, aC), shrink(K0A, aAK)
        res["sigma2"] = mA.sigma2
        res["K_C"] = KC.cpu().tolist()
        if Bkind == "B2":
            res["B2_theta"] = mB.ll["th"][:mB.ll["nf"]].cpu().tolist()
        extra_models = {}
        if base == "v2":  # scalar * (1/w) and isotonic(1/w)
            c = float(((Fd["e"] ** 2) * torch.exp(-Fd["invw"].float())).mean())
            extra_models["v2_c_over_w"] = c
        # ---------- step 1 on KAIST
        e = Fk["e"]
        vA, vB = mA.v(Fk), mB.v(Fk)
        V = {"A": vA, "B": vB}
        if base == "v2":
            V["c/w"] = extra_models["v2_c_over_w"] * torch.exp(Fk["invw"].float())
        s1 = {}
        per_scene = {}
        for k, v in V.items():
            nl = nll_diag(e, v).mean(dim=(1, 2, 3)).cpu().numpy()
            per_scene[k] = nl
            s1[k] = dict(nll_diag=float(nl.mean()), ratio_e2_over_v=float((e ** 2).mean() / v.mean()))
        for k in V:
            if k != "A":
                s1[k]["nll_minus_A_ci"] = boot_ci(per_scene[k] - per_scene["A"])
        # joint
        I = torch.eye(NC, device=dev)
        Kor = estimate_K0(e, vB)
        J = {"A": nll_joint(e, vA, I), "B": nll_joint(e, vB, I), "C": nll_joint(e, vB, KC),
             "A+K": nll_joint(e, vA, KA), "C-oracleK": nll_joint(e, vB, Kor)}
        for k, v in J.items():
            s1.setdefault(k, {})["nll_joint_per_voxel"] = float(v.mean())
            if k != "A":
                s1[k]["joint_minus_A_ci"] = boot_ci(v - J["A"])
        # reliability bins (B, and c/w for v2): 15 quantile bins of predicted v
        e2f = (e ** 2).reshape(-1)
        g = torch.Generator(device=dev).manual_seed(1)
        sub = torch.randperm(e2f.numel(), device=dev, generator=g)[:4_000_000]
        rel = {}
        for k, v in V.items():
            if k == "A":
                continue
            vf = v.reshape(-1)[sub]
            ef = e2f[sub]
            q = torch.quantile(vf.float()[:2_000_000], torch.linspace(0, 1, 16, device=dev))
            idx = torch.bucketize(vf, q[1:-1])
            rows = []
            for bi in range(15):
                m = idx == bi
                if m.sum() == 0:
                    continue
                rows.append(dict(v=float(vf[m].mean()), e2=float(ef[m].mean()), n=int(m.sum())))
            rel[k] = rows
            # Spearman and retention
            a = vf[:1_000_000].cpu().numpy()
            b = ef[:1_000_000].cpu().numpy()
            s1[k]["spearman"] = float(np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1])
            order = torch.argsort(vf)
            cs = torch.cumsum(ef[order].double(), 0)
            fr = [0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
            s1[k]["retention_rmse"] = {str(f): float(torch.sqrt(cs[int(f * len(cs)) - 1] / int(f * len(cs)))) for f in fr}
        # dev-LOIO reliability for B (the honest in-domain view)
        rows_dev = []
        vv, ee = [], []
        for tr, te in folds:
            vv.append(makeB(tr).v(Fd, te).reshape(-1))
            ee.append((Fd["e"][te] ** 2).reshape(-1))
        vv, ee = torch.cat(vv), torch.cat(ee)
        sd_ = torch.randint(0, vv.numel(), (4_000_000,), device=dev, generator=g)
        vv, ee = vv[sd_], ee[sd_]
        q = torch.quantile(vv[:2_000_000], torch.linspace(0, 1, 16, device=dev))
        idx = torch.bucketize(vv, q[1:-1])
        for bi in range(15):
            m = idx == bi
            if m.sum():
                rows_dev.append(dict(v=float(vv[m].mean()), e2=float(ee[m].mean()), n=int(m.sum())))
        rel["B_devLOIO"] = rows_dev
        s1["kaist_mean_e2"] = float(e2f.mean())
        res["step1"] = s1
        res["reliability"] = rel
        # projected-error calibration per camera: (G e) vs G M G^T
        proj = {}
        for cam in CAMS:
            Gm = side_weights(cam).to(dev)
            row = {}
            for tag, (v, K) in {"A": (vA, None), "B": (vB, None), "C": (vB, KC), "A+K": (vA, KA)}.items():
                num, den, nl = 0.0, 0.0, []
                for j in range(e.shape[0]):
                    sd = v[j:j + 1].sqrt()
                    U = sd[:, None] * Gm[None, :, :, None, None]
                    KU = torch.einsum("cd,nkdhw->nkchw", K, U) if K is not None else U
                    S = torch.einsum("nkchw,njchw->nhwkj", U, KU).double()
                    ge = torch.einsum("kc,nchw->nhwk", Gm, e[j:j + 1]).double()
                    num += float((ge ** 2).sum())
                    den += float(S.diagonal(dim1=-2, dim2=-1).sum())
                    Lc = torch.linalg.cholesky(S)
                    zz = torch.cholesky_solve(ge[..., None], Lc)[..., 0]
                    kk = Gm.shape[0]
                    nl.append(float((0.5 * (kk * LOG2PI + 2 * torch.log(Lc.diagonal(dim1=-2, dim2=-1)).sum(-1)
                                             + (ge * zz).sum(-1))).mean()) / kk)
                row[tag] = dict(ratio=num / den, nll=float(np.mean(nl)), nll_per_scene=nl)
            proj[cam] = row
        res["proj_calib"] = proj
        print(base, "step1", json.dumps({k: v for k, v in s1.items() if isinstance(v, dict)}, default=float)[:1500],
              flush=True)
        print(base, "proj", json.dumps({c: {t: round(r["ratio"], 3) for t, r in d.items()} for c, d in proj.items()}),
              flush=True)

        # ---------- step 2: fusion on KAIST
        Dm = torch.load(f"{R}/dump_{base}.pt")
        X0 = Dm["kaist"]["x0"].to(dev)
        del Dm
        GTk = GT["kaist"].to(dev)
        variants = {"A": (vA, None), "B": (vB, None), "C": (vB, KC), "A+K": (vA, KA), "C-oracleK": (vB, Kor)}
        if base == "v2":
            variants["c/w"] = (V["c/w"], None)
        fus = {}
        # no-measurement bypass check
        same = all(torch.equal(fuse(X0[j:j + 1], vB[j:j + 1], KC, side_weights("pan").to(dev), None, 0.0), X0[j:j + 1])
                   for j in range(len(X0)))
        res["bypass_bitwise_equal"] = bool(same)
        fus["x0"] = {"-": [metrics(X0[j:j + 1], GTk[j:j + 1]) for j in range(len(X0))]}
        for ci, cam in enumerate(CAMS):
            Gm = side_weights(cam).to(dev)
            for noise in ("clean", "40dB"):
                key = f"{cam}/{noise}"
                fus[key] = {}
                gs, Rs = [], []
                for j in range(len(X0)):
                    gc = torch.einsum("kc,nchw->nkhw", Gm, GTk[j:j + 1])
                    if noise == "40dB":
                        gen = torch.Generator(device=dev).manual_seed(5000 + 100 * ci + j)
                        sig = float(gc.pow(2).mean().sqrt()) * 1e-2
                        gc = gc + sig * torch.randn(gc.shape, device=dev, generator=gen)
                        Rs.append(sig ** 2)
                    else:
                        Rs.append(0.0)
                    gs.append(gc)
                for tag, (v, K) in variants.items():
                    fus[key][tag] = [metrics(fuse(X0[j:j + 1], v[j:j + 1], K, Gm, gs[j], Rs[j]), GTk[j:j + 1])
                                     for j in range(len(X0))]
                print(base, key, " ".join(f"{t}={np.mean([r['psnr'] for r in rs]):.3f}" for t, rs in fus[key].items()),
                      flush=True)
        res["fusion"] = fus
        if os.environ.get("AI_SWEEP"):  # reference only (picked with KAIST truth): scale c on M for A and C, 40 dB
            sw = {}
            cs = [2.0 ** k for k in range(-6, 9)]
            for ci, cam in enumerate(CAMS):
                Gm = side_weights(cam).to(dev)
                gs, Rs = [], []
                for j in range(len(X0)):
                    gc = torch.einsum("kc,nchw->nkhw", Gm, GTk[j:j + 1])
                    gen = torch.Generator(device=dev).manual_seed(5000 + 100 * ci + j)
                    sig = float(gc.pow(2).mean().sqrt()) * 1e-2
                    gs.append(gc + sig * torch.randn(gc.shape, device=dev, generator=gen))
                    Rs.append(sig ** 2)
                for tag, (v, K) in (("A", (vA, None)), ("C", (vB, KC))):
                    sw[f"{cam}/{tag}"] = {str(c): float(np.mean([psnr_paper(fuse(X0[j:j + 1], c * v[j:j + 1], K, Gm, gs[j], Rs[j])[0],
                                                                             GTk[j]) for j in range(len(X0))])) for c in cs}
                    best = max(sw[f"{cam}/{tag}"].items(), key=lambda kv: kv[1])
                    print(base, "sweep", cam, tag, "c*=", best[0], f"{best[1]:.3f}", flush=True)
            res["scale_sweep_40dB_ref"] = sw
        summ = {}
        for key, d in fus.items():
            summ[key] = {}
            for tag, rs in d.items():
                ps = np.array([r["psnr"] for r in rs])
                summ[key][tag] = dict(psnr=float(ps.mean()), ssim=float(np.mean([r["ssim"] for r in rs])),
                                      sam=float(np.mean([r["sam"] for r in rs])))
                if key != "x0" and tag != "A":
                    pa = np.array([r["psnr"] for r in d["A"]])
                    summ[key][tag]["minus_A"] = float((ps - pa).mean())
                    summ[key][tag]["minus_A_ci"] = boot_ci(ps - pa)
        res["fusion_summary"] = summ
        OUT[base] = res
        json.dump(OUT, open(f"{R}/" + os.environ.get("AI_OUT", "calib.json"), "w"), indent=1, default=float)
        del Fd, Fk
        torch.cuda.empty_cache()
        print(base, "done", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
