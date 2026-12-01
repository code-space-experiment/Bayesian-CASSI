"""MF3g (2026-10-28): joint update of frames / shots (+ camera) for a
frozen backbone, with full convergence records.  Supersedes mf3_fuse.py (same solver, floor and covariance families).
Changes: every solve reports iterations, the true recomputed relative residual and a converged flag (rel <= 1e-6);
final budget 4000 iterations with a snapshot of the iterate at 1500 (PSNR stability); leave-one-frame-out folds solved
with 1500 iterations (rho also re-chosen with 300 for K <= 8 to test whether truncation decides it); two
selection-free variants: tmpl (D^1/2 K_C D^1/2, the offline calibrated template) and fixrho (D^1/2 Gamma(rho*) D^1/2,
rho* = least-squares AR(1) fit to the offline template K0_C); timing of selection and of each final solve.
Modes
  trans32            translated frames (circular), K = 1, 4, 8, 16, 32
  rand8 / rand8v2 / rand8q1 / rand8q2   static scene, independent binary masks, K = 1, 2, 4, 8
  cam                translated frames K = 1, 8 + RGB (rgbG) on frame 0: noiseless (60 dB floor) and 40 dB x 3 seeds;
                     also the single-frame camera fusion of the paper (calibrated template + CASSI projection)
  shift8nc           NON-circular translation (zeros enter), K = 1, 4, 8; PSNR on the full frame and on the columns
                     seen by all K frames
  trans8n40          translated frames with CASSI noise 40 dB (r_k = known noise variance instead of the 1% floor);
                     variances from features of the noisy frame-0 measurement
-> results/FZ/mf3g_<mode>_<B>.json
Run (LRDUN root): python ../experiments/probeFZ/mf3g_fuse.py <mode> <B>"""
import json
import os
import sys
import time

import numpy as np
import torch

mode, base = sys.argv[1], sys.argv[2]
sys.path.insert(0, ".")
sys.path.insert(0, "../experiments")
sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
from fz_common import Phi, PhiT, psnr_paper, dev  # noqa: E402
import aj_calib as AJ  # noqa: E402

NC = 28
RHOS = [0.7, 0.9, 0.95]
TOL = 1e-6
MAXIT, SNAP, LMAXIT = int(os.environ.get("MF3_MAXIT", "4000")), 1500, int(os.environ.get("MF3_LMAXIT", "1500"))
RREL = 1e-2
idx = torch.arange(NC, dtype=torch.float64, device=dev)
LAG = (idx[:, None] - idx[None, :]).abs()
X = torch.load("../results/AI/gt.pt", weights_only=False)["kaist"].float().clamp(0, 1)
SIM = Z.MASK.double()[None]
cal = Z.calibrate(base, log=lambda *a: None)
K0 = torch.tensor(cal["info"]["K0_C"], dtype=torch.float64, device=dev)
grid = np.linspace(0.5, 0.995, 100)
off = ~torch.eye(NC, dtype=torch.bool, device=dev)
RHOFIX = float(grid[int(np.argmin([float(((K0 - q ** LAG)[off] ** 2).sum()) for q in grid]))])
COV = {("rho", r): r ** LAG for r in [0.0] + RHOS + [RHOFIX]}
COV[("tmpl", 0)] = cal["KC"].double().to(dev)
NOISY = mode == "trans8n40"
ZERO = mode == "shift8nc"
if mode.startswith("rand8"):
    DD = torch.load(f"../results/FZ/mf3_{mode}_{base}.pt", weights_only=False)
    X0, XP = DD["x0"], DD["xp"]
    MASKS = [m.double().to(dev)[None, None] for m in DD["masks"]]
    m0 = DD["masks"][0][None].to(dev)
    y0 = Z.Phi(X.to(dev), m0.unsqueeze(1)).cpu()
    _, VB = Z.variances_y(cal, X, X0[0].float(), XP[0].float(), y0, mask=m0)
    KS, SHIFT = [1, 2, 4, 8], [0] * 8
else:
    if mode == "trans32":
        DD = torch.load(f"../results/FZ/mf3_trans32_{base}.pt", weights_only=False)
        KS = [1, 4, 8, 16, 32]
    elif mode == "cam":
        DD = torch.load(f"../results/MF2/dump_{base}.pt", weights_only=False)
        KS = [1, 8]
    else:
        DD = torch.load(f"../results/FZ/mf3_{mode}_{base}.pt", weights_only=False)
        KS = [1, 4, 8]
    X0 = DD["x0"]
    MASKS = [SIM] * X0.shape[0]
    SHIFT = list(range(X0.shape[0]))
    if NOISY:
        _, VB = Z.variances_y(cal, X, X0[0].float(), DD["xp"][0].float(), DD["ys"][0])
    elif ZERO:
        _, VB = Z.variances_y(cal, X, X0[0].float(), DD["xp"][0].float(), Z.Phi(X.to(dev), Z.M4).cpu())
    else:
        Xk, X0k, XPk, _ = Z.load_set(base, "kaist")
        _, VB = Z.variances(cal, Xk, X0k, XPk)
CAMS = ["none"] if mode != "cam" else ["none", "clean", "40dB/s0", "40dB/s1", "40dB/s2"]


def shift(x, t):
    if ZERO:
        out = torch.zeros_like(x)
        if t == 0:
            return x.clone()
        out[..., t:] = x[..., :-t]
        return out
    return torch.roll(x, t, -1)


def unshift(x, t):
    if ZERO:
        out = torch.zeros_like(x)
        if t == 0:
            return x.clone()
        out[..., :-t] = x[..., t:]
        return out
    return torch.roll(x, -t, -1)


def fwd(x, k):
    return Phi(shift(x, SHIFT[k]), MASKS[k])


def adj(z, k):
    return unshift(PhiT(z, MASKS[k]), SHIFT[k])


def solve(mu, ys, ks, sd, cov, rs, cam=None, maxit=None, snap=None):
    """returns x, iterations, true relative residual, x at iteration `snap` (or None)."""
    maxit = MAXIT if maxit is None else maxit
    Gm = COV[cov]

    def M(u):
        return sd * torch.einsum("cd,ndhw->nchw", Gm, sd * u)
    dg = [Phi(shift(sd ** 2, SHIFT[k]), MASKS[k] ** 2) for k in ks]
    rk = [RREL * float(torch.stack([d.mean() for d in dg]).mean())] * len(ks) if rs is None else [rs[k] for k in ks]
    if cam is not None:
        Gc, gc, Rc = cam
        Mfull = sd[:, None] * Gm[None, :, :, None, None] * sd[:, :, None]
        dcam = torch.einsum("kc,ncdhw,kd->nkhw", Gc, Mfull, Gc)
        del Mfull

    def A(x):
        out = [fwd(x, k) for k in ks]
        if cam is not None:
            out.append(torch.einsum("kc,nchw->nkhw", Gc, x))
        return out

    def AT(zs):
        s = sum(adj(z, k) for z, k in zip(zs[:len(ks)], ks))
        if cam is not None:
            s = s + torch.einsum("kc,nkhw->nchw", Gc, zs[-1])
        return s

    def Rmul(zs):
        out = [r * z for r, z in zip(rk, zs[:len(ks)])]
        if cam is not None:
            out.append(Rc * zs[-1])
        return out

    def S(zs):
        return [a + b for a, b in zip(A(M(AT(zs))), Rmul(zs))]
    pdiag = [d + r for d, r in zip(dg, rk)] + ([dcam + Rc] if cam is not None else [])

    def dot(u, v):
        return float(sum((a * c).sum() for a, c in zip(u, v)))
    b = [y - a for y, a in zip(ys + ([cam[1]] if cam is not None else []), A(mu))]
    nb = dot(b, b) ** 0.5
    z = [torch.zeros_like(v) for v in b]
    res = [v.clone() for v in b]
    s = [r_ / d for r_, d in zip(res, pdiag)]
    p = [v.clone() for v in s]
    rs_ = dot(res, s)
    it, xsnap = 0, None
    while it < maxit:
        Ap = S(p)
        al = rs_ / dot(p, Ap)
        z = [zi + al * pi for zi, pi in zip(z, p)]
        res = [ri - al * ai for ri, ai in zip(res, Ap)]
        it += 1
        if snap is not None and it == snap:
            xsnap = mu + M(AT(z))
        if dot(res, res) ** 0.5 / nb <= TOL:
            break
        s = [r_ / d for r_, d in zip(res, pdiag)]
        rn = dot(res, s)
        p = [si + (rn / rs_) * pi for si, pi in zip(s, p)]
        rs_ = rn
    tr = [a - c for a, c in zip(b, S(z))]
    rel = dot(tr, tr) ** 0.5 / nb
    return mu + M(AT(z)), it, rel, xsnap


def held_out(K):
    return list(range(1, K)) if K <= 8 else sorted(set(round(K * i / 8) for i in range(1, 8)))


def prior_mean(frames, keep):
    if not ZERO:
        return torch.stack([frames[i] for i in keep]).mean(0)
    num = sum(frames[i] for i in keep)
    cnt = sum(unshift(torch.ones_like(frames[0]), SHIFT[i]) for i in keep)
    return num / cnt.clamp_min(1)


def loso(frames, ys, ks, sd, rs, cam, lmaxit):
    errs, info = {}, {}
    for rho in RHOS:
        err, mrel, nbad = 0.0, 0.0, 0
        for k in held_out(len(ks)):
            keep = [i for i in range(len(ks)) if i != k]
            x, _, rel, _ = solve(prior_mean(frames, keep), [ys[i] for i in keep], [ks[i] for i in keep], sd,
                                 ("rho", rho), rs, cam, lmaxit)
            err += float(((ys[k] - fwd(x, ks[k])) ** 2).sum())
            mrel, nbad = max(mrel, rel), nbad + (rel > TOL)
        errs[rho], info[rho] = err, dict(err=err, max_rel=mrel, n_nonconv=nbad)
    return min(errs, key=errs.get), info


def score(x, xs, K):
    p = psnr_paper(x[0].float(), xs[0].float())
    if not ZERO:
        return p, None
    W = 256 - (K - 1)
    return p, psnr_paper(x[0, ..., :W].float(), xs[0, ..., :W].float())


t0 = time.time()
res = dict(base=base, mode=mode, rho_fixed=RHOFIX, maxit=MAXIT, lmaxit=LMAXIT, snap=SNAP, tol=TOL, rows={})
with torch.no_grad():
    for j in range(int(os.environ.get("MF3_NSC", "10"))):
        xs = X[j:j + 1].double().to(dev)
        nmax = max(KS)
        frames = [unshift(X0[k, j:j + 1].double().to(dev), SHIFT[k]) for k in range(nmax)]
        if NOISY:
            ys_all = [DD["ys"][k, j:j + 1].double().to(dev) for k in range(nmax)]
            rs_all = [float((DD["ys"][k, j].double().pow(2).mean().sqrt() * 1e-2) ** 2) for k in range(nmax)]
        else:
            ys_all = [fwd(xs, k) for k in range(nmax)]
            rs_all = None
        sdD = VB[j:j + 1].double().to(dev).clamp_min(1e-12).sqrt()
        sdC = torch.full_like(sdD, float(sdD.pow(2).mean().sqrt()))
        for cn in CAMS:
            cam = None
            if cn != "none":
                Gc, gc, R = Z.cameras(["rgbG"], xs.float(), cn, 9500, j)
                cam = (Gc.double(), gc.double(), float(R[0]))
            for K in KS:
                key = f"{cn}/K{K}"
                Rw = res["rows"].setdefault(key, {})

                def put(name, **kv):
                    for a, v in kv.items():
                        Rw.setdefault(f"{name}.{a}", []).append(v)
                ks = list(range(K))
                mu = prior_mean(frames, ks)
                ys = ys_all[:K]
                rs = rs_all[:K] if rs_all is not None else None
                put("single", psnr=score(frames[0], xs, K)[0])
                p, pc = score(mu, xs, K)
                put("avg", psnr=p, psnr_common=pc)
                if cam is not None and K == 1:          # the paper's single-frame camera fusion
                    xf = Z.reproj(Z.fuse(X0[0, j:j + 1].float().to(dev), VB[j:j + 1].to(dev), cal["KC"],
                                         Gc, gc, [float(R[0])] * Gc.shape[0]), ys_all[0].float())
                    put("fz_single_cam", psnr=psnr_paper(xf[0], xs[0].float()))
                variants = [("const", sdC, ("rho", 0.0)), ("diag", sdD, ("rho", 0.0)),
                            ("tmpl", sdD, ("tmpl", 0)), ("fixrho", sdD, ("rho", RHOFIX))]
                if K >= 2:
                    ts = time.time()
                    rho, linfo = loso(frames[:K], ys, ks, sdD, rs, cam, LMAXIT)
                    t_sel = time.time() - ts
                    put("struct", rho=rho, t_select=t_sel, loo=json.dumps({str(a): b for a, b in linfo.items()}))
                    if K <= 8:
                        rho300, _ = loso(frames[:K], ys, ks, sdD, rs, cam, 300)
                        put("struct", rho_300=rho300)
                    variants.append(("struct", sdD, ("rho", rho)))
                for name, sd, cov in variants:
                    ts = time.time()
                    x, it, rel, xsnap = solve(mu, ys, ks, sd, cov, rs, cam, snap=SNAP)
                    p, pc = score(x, xs, K)
                    put(name, psnr=p, psnr_common=pc, iters=it, relres=rel, converged=bool(rel <= TOL),
                        psnr_at_snap=(psnr_paper(xsnap[0].float(), xs[0].float()) if xsnap is not None else p),
                        t_solve=time.time() - ts)
                if K <= 8 and K >= 2:
                    put("oracle", psnr=max(score(solve(mu, ys, ks, sdD, ("rho", q), rs, cam)[0], xs, K)[0]
                                           for q in RHOS))
        Z.LOG(base, mode, f"scene {j + 1}", f"{time.time() - t0:.0f}s")
        res["scenes_done"] = j + 1
        json.dump(res, open(f"../results/FZ/mf3g_{mode}_{base}.json", "w"), indent=1)
for key, r in res["rows"].items():
    Z.LOG(base, mode, key, " ".join(f"{a} {np.mean(v):.3f}" for a, v in r.items()
                                     if isinstance(v[0], (int, float)) and not a.endswith("loo")))
Z.LOG("DONE")
