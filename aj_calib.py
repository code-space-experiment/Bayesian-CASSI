"""AJ: confirmation of the independent error model (AI) on new frozen bases + robust-calibration repair + CASSI
consistency report.  Inference only; the error-model method is AI's (ai_calib.py 115a2120) unchanged.

    x1 = x0 + M G^T (G M G^T + R_g)^-1 (g - G x0)      M = D^1/2 K D^1/2  (A: D = sigma^2, K = I; B: D = v_B, K = I;
                                                                          A+K: D = sigma^2, K = K_A; C: D = v_B, K = K_C)
Modes (run from the LRDUN root on 66):
  p1 --base DPU|SSR|L9|C4k : AI calibration set (Harvard dev 5 images, 37 crops, leave-one-image-out), KAIST fusion with
                             PAN / RGB / In2SET, clean + 40 dB x 3 seeds (seed 5000 + 1000 s + 100 cam + scene; s = 0 is AI's),
                             CASSI consistency |Phi x0 - y|, |Phi x1 - y|, |Phi (x1 - x0)|.          -> results/AJ/p1_<base>.json
  p2 --base ...            : expanded calibration set (Harvard train 34 + dev 5 images, 3 crops each, leave-one-group-out),
                             rule "orig" (AI pooled) and rule "robust" (scene medians + equal-weight template). -> p2_<base>.json
  l9shape                  : L9 on the AI dev set with / without img1: templates, relative band variances, B choice,
                             D/K swaps and the scale-invariance check, all noise-free.                -> l9shape.json
Memory: the AI ErrModel copies whole feature subsets; here the same voxel subsample (same cuda randint stream) is gathered
directly, and K0 is accumulated crop by crop (identical maths), so 117 calibration crops fit in 6 GB.
"""
import argparse
import json
import sys
import time

import numpy as np
import scipy.io as sio
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "../experiments")
import ai_calib as AIc  # noqa: E402
from ai_calib import (NC, NSUB, ALPHAS, VFLOOR, LOG2PI, dev, features, pava, iso_pred, loglin_fit, loglin_score,  # noqa
                      nll_diag, shrink, nll_joint, fuse, metrics, boot_ci)
from model.simu.physical_op import Phi  # noqa: E402
from kp_utils import side_weights, psnr_paper  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
CAMS = ["pan", "rgb", "in2set"]
SEEDS = [0, 1, 2]
CLIPIN = {"DPU": True, "SSR": True, "L9": False, "C4k": False}   # official DPU/SSR protocol clips the input truth


# ------------------------------------------------------------------ robust isotonic (scene-median bins)
def iso_fit_any(s, e2, scn=None, nscene=None, nb=256, increasing=None, min_n=50, min_sc=3):
    """= ai_calib.iso_fit when scn is None; otherwise each bin value = median over scenes of the scene's bin-mean e^2
    (scenes with >= min_n samples in the bin; < min_sc such scenes -> pooled bin mean)."""
    s, e2 = s.double(), e2.double()
    edges = torch.quantile(s[:min(len(s), 2_000_000)].float(), torch.linspace(0, 1, nb + 1, device=s.device)).double()
    inner = torch.unique(edges[1:-1])
    idx = torch.bucketize(s, inner)
    nbin = len(inner) + 1
    cnt = torch.bincount(idx, minlength=nbin).double()
    sm = torch.bincount(idx, weights=e2, minlength=nbin)
    keep = cnt > 0
    mean = torch.where(keep, sm / cnt.clamp(min=1), torch.zeros_like(sm)).cpu().numpy()
    nrob = 0
    if scn is not None:
        key = idx * nscene + scn
        cs = torch.bincount(key, minlength=nbin * nscene).double().view(nbin, nscene).cpu().numpy()
        ss = torch.bincount(key, weights=e2, minlength=nbin * nscene).view(nbin, nscene).cpu().numpy()
        for b in range(nbin):
            ok = cs[b] >= min_n
            if ok.sum() >= min_sc:
                mean[b] = float(np.median(ss[b, ok] / cs[b, ok]))
                nrob += 1
    c = cnt.cpu().numpy()
    if increasing is None:
        a = s[:1_000_000].cpu().numpy()
        b = e2[:1_000_000].cpu().numpy()
        increasing = np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1] >= 0
    k = c > 0
    vals = np.zeros(nbin)
    seq_y, seq_w = mean[k], c[k]
    fit = pava(seq_y, seq_w) if increasing else pava(seq_y[::-1], seq_w[::-1])[::-1]
    vals[k] = fit
    last = None
    for i in range(nbin):
        if k[i]:
            last = vals[i]
        elif last is not None:
            vals[i] = last
    if not k[0]:
        vals[:np.argmax(k)] = vals[np.argmax(k)]
    return dict(inner=inner, vals=torch.tensor(np.maximum(vals, VFLOOR), device=s.device), increasing=bool(increasing),
                n_robust_bins=nrob)


# ------------------------------------------------------------------ lean error model (same fit as ai_calib.ErrModel)
class EM:
    v = AIc.ErrModel.v

    def __init__(self, kind, F, fit_idx, names, feat=None, scene=None, robust=False):
        """scene: np array (per crop) of scene ids; robust=True -> scene-median sigma^2 and scene-median isotonic bins."""
        self.kind, self.names, self.feat, self.K = kind, names, feat, None
        fit_idx = np.asarray(fit_idx)
        N, C, H, W = F["e"].shape
        V = C * H * W
        n = len(fit_idx) * V
        g = torch.Generator(device=dev).manual_seed(0)
        sel = torch.randint(0, n, (min(n, NSUB),), device=dev, generator=g)
        cm = np.array([float((F["e"][j].double() ** 2).mean()) for j in fit_idx])
        if robust:
            sc = scene[fit_idx]
            self.sigma2 = float(np.median([cm[sc == u].mean() for u in np.unique(sc)]))
        else:
            self.sigma2 = float(cm.mean())
        if kind == "A":
            return
        fi = torch.as_tensor(fit_idx, device=dev)
        crop, within = fi[sel // V], sel % V

        def gather(k):
            return F[k].view(N, V)[crop, within]
        e2 = gather("e") ** 2
        scn, ns = None, None
        if robust:
            st = torch.as_tensor(scene, device=dev)
            scn, ns = st[crop], int(scene.max()) + 1
        if kind == "B1":
            self.iso = iso_fit_any(gather(feat), e2, scn, ns)
        else:
            X = torch.stack([gather(k) for k in names], 1).float()
            b = within // (H * W)
            self.ll = loglin_fit(X, b, e2)
            s = loglin_score(self.ll, X, b)
            self.iso = iso_fit_any(s, e2, scn, ns, increasing=True)


def K0_acc(F, idx, mdl, scene=None):
    """unit-diagonal uncentred 2nd moment of e / sqrt(v); pooled (scene None) or equal-weight mean of per-scene ones."""
    acc = {}
    for j in idx:
        z = (F["e"][j:j + 1] / mdl.v(F, [j]).sqrt()).permute(0, 2, 3, 1).reshape(-1, NC).double()
        key = 0 if scene is None else int(scene[j])
        S, n = acc.get(key, (0.0, 0))
        acc[key] = (S + z.t() @ z, n + len(z))

    def norm(S, n):
        S = S / n
        d = S.diagonal().sqrt()
        return S / d[:, None] / d[None, :]
    Ks = [norm(S, n) for S, n in acc.values()]
    return (sum(Ks) / len(Ks)).float()


def agg(per_crop, scene_of, robust):
    """per_crop: dict crop -> mean NLL; original = mean over crops (= voxel mean); robust = median of scene means."""
    if not robust:
        return float(np.mean(list(per_crop.values())))
    sm = {}
    for j, v in per_crop.items():
        sm.setdefault(int(scene_of[j]), []).append(v)
    return float(np.median([np.mean(v) for v in sm.values()]))


# ------------------------------------------------------------------ calibration (AI flow, optional robust rule)
def calibrate(Fd, folds, scene, robust, log):
    names = [k for k in Fd if k != "e"]
    loio = {}

    def cv(make):
        pc = {}
        for tr, te in folds:
            mdl = make(tr)
            v = mdl.v(Fd, te)
            nl = nll_diag(Fd["e"][te], v).mean(dim=(1, 2, 3)).cpu().numpy()
            for j, x in zip(te, nl):
                pc[int(j)] = float(x)
        return agg(pc, scene, robust)

    mk = dict(scene=scene, robust=robust)
    loio["A"] = cv(lambda tr: EM("A", Fd, tr, names, **mk))
    for f in names:
        loio[f"B1:{f}"] = cv(lambda tr, f=f: EM("B1", Fd, tr, names, feat=f, **mk))
    loio["B2"] = cv(lambda tr: EM("B2", Fd, tr, names, **mk))
    b1best = min(names, key=lambda f: loio[f"B1:{f}"])
    Bkind = "B2" if loio["B2"] < loio[f"B1:{b1best}"] else "B1"
    log("CV NLL", json.dumps({k: round(v, 4) for k, v in loio.items()}), "->", Bkind, b1best)

    def makeB(tr):
        return EM(Bkind, Fd, tr, names, feat=b1best, **mk)

    def makeA(tr):
        return EM("A", Fd, tr, names, **mk)
    sc_arg = scene if robust else None
    jn = {"C": {a: {} for a in ALPHAS}, "AK": {a: {} for a in ALPHAS}}
    for tr, te in folds:
        for tag, make in (("C", makeB), ("AK", makeA)):
            mdl = make(tr)
            K0 = K0_acc(Fd, tr, mdl, sc_arg)
            vte = mdl.v(Fd, te)
            for a in ALPHAS:
                for j, x in zip(te, nll_joint(Fd["e"][te], vte, shrink(K0, a))):
                    jn[tag][a][int(j)] = float(x)
    jsum = {tag: {a: agg(d, scene, robust) for a, d in dd.items()} for tag, dd in jn.items()}
    aC = min(ALPHAS, key=lambda a: jsum["C"][a])
    aAK = min(ALPHAS, key=lambda a: jsum["AK"][a])
    log("alpha C", aC, "AK", aAK)
    allidx = np.arange(Fd["e"].shape[0])
    mA, mB = makeA(allidx), makeB(allidx)
    K0C, K0A = K0_acc(Fd, allidx, mB, sc_arg), K0_acc(Fd, allidx, mA, sc_arg)
    info = dict(cv_nll=loio, B_choice=dict(kind=Bkind, b1_feature=b1best),
                cv_joint_nll={t: {str(a): v for a, v in d.items()} for t, d in jsum.items()}, alpha=dict(C=aC, AK=aAK),
                sigma2=mA.sigma2, K0_C=K0C.cpu().tolist(), K0_A=K0A.cpu().tolist(), features=names)
    if Bkind == "B2":
        info["B2_theta"] = mB.ll["th"][:mB.ll["nf"]].cpu().tolist()
        info["B2_band_theta"] = mB.ll["th"][mB.ll["nf"]:].cpu().tolist()
    info["n_robust_bins"] = mB.iso.get("n_robust_bins") if Bkind != "A" else None
    return dict(A=mA, B=mB, KC=shrink(K0C, aC), KA=shrink(K0A, aAK), info=info)


# ------------------------------------------------------------------ KAIST evaluation
def step1(Fk, cal):
    e = Fk["e"]
    vA, vB = cal["A"].v(Fk), cal["B"].v(Fk)
    I = torch.eye(NC, device=dev)
    s1 = {}
    for k, v in (("A", vA), ("B", vB)):
        nl = nll_diag(e, v).mean(dim=(1, 2, 3)).cpu().numpy()
        s1[k] = dict(nll_diag=float(nl.mean()), ratio_e2_over_v=float((e ** 2).mean() / v.mean()), per=nl.tolist())
    for k, (v, K) in {"A": (vA, I), "B": (vB, I), "C": (vB, cal["KC"]), "A+K": (vA, cal["KA"])}.items():
        s1.setdefault(k, {})["nll_joint"] = float(nll_joint(e, v, K).mean())
    proj = {}
    for cam in CAMS:
        Gm = side_weights(cam).to(dev)
        row = {}
        for tag, (v, K) in {"A": (vA, None), "B": (vB, None), "C": (vB, cal["KC"]), "A+K": (vA, cal["KA"])}.items():
            num, den = 0.0, 0.0
            for j in range(e.shape[0]):
                sd = v[j:j + 1].sqrt()
                U = sd[:, None] * Gm[None, :, :, None, None]
                KU = torch.einsum("cd,nkdhw->nkchw", K, U) if K is not None else U
                S = torch.einsum("nkchw,njchw->nhwkj", U, KU).double()
                ge = torch.einsum("kc,nchw->nhwk", Gm, e[j:j + 1]).double()
                num += float((ge ** 2).sum())
                den += float(S.diagonal(dim1=-2, dim2=-1).sum())
            row[tag] = num / den
        proj[cam] = row
    s1["proj_ratio_true_over_pred"] = proj
    return s1, vA, vB


@torch.no_grad()
def fusion(X0, GTk, Yk, cal, vA, vB, phys):
    m4 = MASK.unsqueeze(1)
    var = {"A": (vA, None), "B": (vB, None), "A+K": (vA, cal["KA"]), "C": (vB, cal["KC"])}
    out = {"x0": [dict(psnr=psnr_paper(X0[j], GTk[j]),
                       **({} if not phys else phys_row(X0[j:j + 1], X0[j:j + 1], Yk[j:j + 1], m4))) for j in range(len(X0))]}
    out["bypass_bitwise_equal"] = all(torch.equal(fuse(X0[j:j + 1], vB[j:j + 1], cal["KC"], side_weights("pan").to(dev),
                                                       None, 0.0), X0[j:j + 1]) for j in range(len(X0)))
    for ci, cam in enumerate(CAMS):
        Gm = side_weights(cam).to(dev)
        for noise in ["clean"] + [f"40dB/s{s}" for s in SEEDS]:
            key = f"{cam}/{noise}"
            gs, Rs = [], []
            for j in range(len(X0)):
                gc = torch.einsum("kc,nchw->nkhw", Gm, GTk[j:j + 1])
                if noise != "clean":
                    s = int(noise.split("/s")[1])
                    gen = torch.Generator(device=dev).manual_seed(5000 + 1000 * s + 100 * ci + j)
                    sig = float(gc.pow(2).mean().sqrt()) * 1e-2
                    gc = gc + sig * torch.randn(gc.shape, device=dev, generator=gen)
                    Rs.append(sig ** 2)
                else:
                    Rs.append(0.0)
                gs.append(gc)
            out[key] = {}
            for tag, (v, K) in var.items():
                rows = []
                for j in range(len(X0)):
                    x1 = fuse(X0[j:j + 1], v[j:j + 1], K, Gm, gs[j], Rs[j])
                    r = metrics(x1, GTk[j:j + 1])
                    if phys:
                        r.update(phys_row(X0[j:j + 1], x1, Yk[j:j + 1], m4))
                    rows.append(r)
                out[key][tag] = rows
            LOG(key, " ".join(f"{t}={np.mean([r['psnr'] for r in rs]):.3f}" for t, rs in out[key].items()))
    return out


def phys_row(x0, x1, y, m4):
    ny = float(y.norm())
    r0 = float((Phi(x0, m4) - y).norm())
    r1 = float((Phi(x1, m4) - y).norm())
    d = float(Phi(x1 - x0, m4).norm())
    return dict(ny=ny, r0=r0, r1=r1, d=d, r0_rel=r0 / ny, r1_rel=r1 / ny, d_rel=d / ny, dx=float((x1 - x0).norm()))


def summarize(fus):
    S = {}
    for cam in CAMS:
        for cond, keys in (("clean", [f"{cam}/clean"]), ("40dB", [f"{cam}/40dB/s{s}" for s in SEEDS])):
            P = {t: np.mean([[r["psnr"] for r in fus[k][t]] for k in keys], 0) for t in fus[keys[0]]}   # per scene, seed-avg
            row = {t: dict(psnr=float(p.mean()),
                           ssim=float(np.mean([[r["ssim"] for r in fus[k][t]] for k in keys])),
                           sam=float(np.mean([[r["sam"] for r in fus[k][t]] for k in keys])),
                           per_scene=p.tolist()) for t, p in P.items()}
            for a, b in (("C", "A"), ("C", "B"), ("C", "A+K"), ("B", "A"), ("A+K", "A")):
                d = P[a] - P[b]
                row[f"{a}-{b}"] = dict(mean=float(d.mean()), ci=boot_ci(d), wins=int((d > 0).sum()), per_scene=d.tolist(),
                                       per_seed=[float(np.mean([r1["psnr"] - r2["psnr"] for r1, r2 in
                                                                zip(fus[k][a], fus[k][b])])) for k in keys])
            if "r1" in fus[keys[0]]["A"][0]:
                row["phys"] = {t: {q: float(np.mean([[r[q] for r in fus[k][t]] for k in keys]))
                                   for q in ("r0", "r1", "d", "r0_rel", "r1_rel", "d_rel", "dx")} for t in fus[keys[0]]}
            S[f"{cam}/{cond}"] = row
    return S


# ------------------------------------------------------------------ data
def load_base(base, part):
    GT = torch.load("../results/AI/gt.pt", weights_only=False)
    src = "../results/AI" if base in ("L9", "C4k") else "../results/AJ"
    D = torch.load(f"{src}/dump_{base}.pt", weights_only=False)
    d = dict(kaist=D["kaist"], gtk=GT["kaist"].float())
    if part == "p1":
        d["dev"], d["gtd"] = D["dev"], GT["dev"].float()
        img = np.array([c["img"] for c in GT["meta"]])
        d["scene"], d["folds"] = img, [(np.where(img != i)[0], np.where(img == i)[0]) for i in sorted(set(img))]
        d["names"] = ["imgf3", "imgf7", "imge1", "imge3", "img1"]
    else:
        X = torch.load("../datasets/harvard_cal39_AJ/gtX.pt", weights_only=False)
        DX = torch.load(f"../results/AJ/dumpX_{base}.pt", weights_only=False)
        d["dev"], d["gtd"] = DX["cal"], X["cal"].float()
        idx = np.array([m["idx"] for m in X["meta"]])
        grp = np.array([m["group"] for m in X["meta"]])
        u = sorted(set(idx.tolist()))
        d["scene"] = np.array([u.index(i) for i in idx])
        d["names"] = [next(m["name"] for m in X["meta"] if m["idx"] == i) for i in u]
        d["folds"] = [(np.where(grp != g)[0], np.where(grp == g)[0]) for g in sorted(set(grp.tolist()))]
    return d


def features_lean(x0, xp, gt, mask):
    """= ai_calib.features, filled crop by crop into preallocated tensors (no 2x peak from list + cat)."""
    out = None
    for j in range(len(x0)):
        f = features(x0[j:j + 1], xp[j:j + 1], gt[j:j + 1], mask, None)
        if out is None:
            out = {k: torch.empty((len(x0),) + tuple(v.shape[1:]), dtype=v.dtype, device=v.device) for k, v in f.items()}
        for k, v in f.items():
            out[k][j] = v[0]
    return out


def per_scene_psnr(x0, gt, scene, names):
    p = np.array([psnr_paper(x0[j].to(dev), gt[j].to(dev)) for j in range(len(x0))])
    return {names[s]: float(p[scene == s].mean()) for s in sorted(set(scene.tolist()))}, p.tolist()


def run_rule(d, Fd, Fk, X0, GTk, Yk, robust, phys):
    cal = calibrate(Fd, d["folds"], d["scene"], robust, LOG)
    s1, vA, vB = step1(Fk, cal)
    LOG("step1", json.dumps({k: (round(v["nll_joint"], 3)) for k, v in s1.items() if "nll_joint" in v}),
        json.dumps(s1["proj_ratio_true_over_pred"], default=lambda x: round(x, 3)))
    fus = fusion(X0, GTk, Yk, cal, vA, vB, phys)
    return dict(calib=cal["info"], step1=s1, bypass_bitwise_equal=fus.pop("bypass_bitwise_equal"),
                x0=fus.pop("x0"), summary=summarize(fus), fusion=fus)


def main():
    t0 = time.time()
    torch.cuda.set_per_process_memory_fraction(6.0 / 24.0)
    d = load_base(A.base, A.mode)
    Fd = features_lean(d["dev"]["x0"], d["dev"]["xp"], d["gtd"], MASK)
    Fk = features(d["kaist"]["x0"], d["kaist"]["xp"], d["gtk"], MASK, None)
    LOG("features", list(Fd), Fd["e"].shape, f"mem {torch.cuda.memory_allocated() / 2 ** 30:.2f} GB")
    X0, GTk = d["kaist"]["x0"].to(dev), d["gtk"].to(dev)
    Yk = Phi(GTk.clamp(0, 1) if CLIPIN[A.base] else GTk, MASK.unsqueeze(1))
    res = dict(base=A.base, mode=A.mode, n_cal_crops=int(Fd["e"].shape[0]), n_scenes=len(set(d["scene"].tolist())),
               n_folds=len(d["folds"]), y_input="Phi(clip(gt,0,1))" if CLIPIN[A.base] else "Phi(gt)")
    res["cal_scene_psnr"], res["cal_crop_psnr"] = per_scene_psnr(d["dev"]["x0"], d["gtd"], d["scene"], d["names"])
    out = f"../results/AJ/{A.mode}_{A.base}.json"
    rules = [("orig", False)] if A.mode == "p1" else [("orig", False), ("robust", True)]
    for rname, rob in rules:
        LOG("=== rule", rname)
        res[rname] = run_rule(d, Fd, Fk, X0, GTk, Yk, rob, A.mode == "p1")
        sm = res[rname]["summary"]
        LOG("SUMMARY", rname, json.dumps({k: {t: round(v[t]["mean"], 3) for t in ("C-A", "C-B", "C-A+K")}
                                          for k, v in sm.items()}))
        json.dump(res, open(out, "w"), indent=1, default=float)
    LOG("done", f"{time.time() - t0:.0f}s", f"peak {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GB")


# ------------------------------------------------------------------ L9 shape analysis
def l9shape():
    torch.cuda.set_per_process_memory_fraction(6.0 / 24.0)
    d = load_base("L9", "p1")
    Fd = features(d["dev"]["x0"], d["dev"]["xp"], d["gtd"], MASK, None)
    Fk = features(d["kaist"]["x0"], d["kaist"]["xp"], d["gtk"], MASK, None)
    X0, GTk = d["kaist"]["x0"].to(dev), d["gtk"].to(dev)
    img = d["scene"]
    res = {}
    cals = {}
    for tag, keep in (("full", np.ones(len(img), bool)), ("no_img1", img != 4)):
        sub = {k: v[torch.from_numpy(keep).to(v.device)] for k, v in Fd.items()}
        im = img[keep]
        folds = [(np.where(im != i)[0], np.where(im == i)[0]) for i in sorted(set(im.tolist()))]
        cal = calibrate(sub, folds, im, False, LOG)
        e2 = (sub["e"].double() ** 2).mean(dim=(0, 2, 3))
        vB = cal["B"].v(Fk)
        rel = (vB / vB.mean(1, keepdim=True)).mean(dim=(0, 2, 3))
        res[tag] = dict(info=cal["info"], dev_band_rms=e2.sqrt().cpu().tolist(),
                        dev_band_rel_e2=(e2 / e2.mean()).cpu().tolist(),
                        kaist_vB_band_rel=rel.cpu().tolist(), kaist_vB_mean=float(vB.mean()),
                        kaist_vA=cal["A"].sigma2)
        cals[tag] = (cal, cal["A"].v(Fk), vB)
        del sub
    # template / weight differences
    Kf, Kn = torch.tensor(res["full"]["info"]["K0_C"]), torch.tensor(res["no_img1"]["info"]["K0_C"])
    Af, An = torch.tensor(res["full"]["info"]["K0_A"]), torch.tensor(res["no_img1"]["info"]["K0_A"])
    off = ~torch.eye(NC, dtype=bool)
    res["diff"] = dict(K0C_offdiag_mean=[float(Kf[off].mean()), float(Kn[off].mean())],
                       K0C_offdiag_maxabsdiff=float((Kf - Kn)[off].abs().max()),
                       K0A_offdiag_mean=[float(Af[off].mean()), float(An[off].mean())],
                       K0A_offdiag_maxabsdiff=float((Af - An)[off].abs().max()),
                       K0A_fro_rel=float((Af - An).norm() / An.norm()), K0C_fro_rel=float((Kf - Kn).norm() / Kn.norm()),
                       sigma2=[cals["full"][0]["A"].sigma2, cals["no_img1"][0]["A"].sigma2])
    # noise-free swaps on KAIST: D in {full, no_img1, const} x K in {I, full, no_img1}
    sw = {}
    for cam in CAMS:
        Gm = side_weights(cam).to(dev)
        gs = [torch.einsum("kc,nchw->nkhw", Gm, GTk[j:j + 1]) for j in range(len(X0))]
        D = {"const": cals["full"][1], "D_full": cals["full"][2], "D_noimg1": cals["no_img1"][2]}
        K = {"I": None, "K_full": cals["full"][0]["KC"], "K_noimg1": cals["no_img1"][0]["KC"],
             "KA_full": cals["full"][0]["KA"], "KA_noimg1": cals["no_img1"][0]["KA"]}
        row = {}
        for dn, v in D.items():
            for kn, Km in K.items():
                if dn == "const" and kn in ("K_full", "K_noimg1"):
                    continue
                if dn != "const" and kn in ("KA_full", "KA_noimg1"):
                    continue
                row[f"{dn}|{kn}"] = float(np.mean([psnr_paper(fuse(X0[j:j + 1], v[j:j + 1], Km, Gm, gs[j], 0.0)[0], GTk[j])
                                                   for j in range(len(X0))]))
        # scale invariance: M -> c M (c = sigma2_noimg1 / sigma2_full and 1e3), noise-free
        c = res["diff"]["sigma2"][1] / res["diff"]["sigma2"][0]
        mx = 0.0
        for j in range(len(X0)):
            for cc in (c, 1e3):
                a1 = fuse(X0[j:j + 1], cals["full"][2][j:j + 1], cals["full"][0]["KC"], Gm, gs[j], 0.0)
                a2 = fuse(X0[j:j + 1], cc * cals["full"][2][j:j + 1], cals["full"][0]["KC"], Gm, gs[j], 0.0)
                mx = max(mx, float((a1 - a2).abs().max()))
        row["scale_invariance_maxabs"] = mx
        sw[cam] = row
        LOG(cam, json.dumps({k: round(v, 3) for k, v in row.items()}))
    res["swaps_clean"] = sw
    json.dump(res, open("../results/AJ/l9shape.json", "w"), indent=1, default=float)
    LOG("done")


def LOG(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["p1", "p2", "l9shape"])
    ap.add_argument("--base", default="L9")
    A = ap.parse_args()
    MASK = torch.from_numpy(sio.loadmat("data/mask/simu/mask.mat")["mask"]).float().to(dev)[None]
    if A.mode == "l9shape":
        l9shape()
    else:
        main()
