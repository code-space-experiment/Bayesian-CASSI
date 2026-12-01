"""Fig. 1 (2026-11-01): one network trained for the input (ADRNN-XST, trained for the flat PAN) and SSR-L with our
update, both with fixed weights, under three conditions on KAIST: the configuration ADRNN-XST was trained for (flat PAN,
noiseless), a response change (PAN', noiseless) and more camera noise (flat PAN at 20 dB, seed 0).
  part adrnn (cwd external/adrnn_xst): as fz_x7_rivals.py (responses; since 11-05 the response is also passed as PhiP) and fz_x12_noise_sweep.py (noise, run(..., seed=0))
  part ours  (cwd LRDUN root):         as fz_x7 / fz_x12 ours rows (model C + projection; noise seed 9900 + j, s0)
  part plot  (cwd LRDUN root):         per-scene PSNR of every cell, one scene, one crop chosen by GT texture only
-> results/FZ/fig1_<part>.pt, results/FZ/fig1_robust.{pdf,png}, results/FZ/fig1_robust.json"""
import glob
import json
import os
import sys

import numpy as np
import scipy.io as sio
import torch

part = sys.argv[1]
ROOT = os.path.expanduser("~/kp_root")
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
NC = 28
COND = ["orig", "resp", "noise"]


def psnr_paper(img, ref):
    img, ref = (img * 256).round(), (ref * 256).round()
    mse = ((img - ref) ** 2).mean(dim=(-1, -2))
    return (10 * torch.log10(255 * 255 / mse)).mean().item()


if part == "adrnn":
    K = torch.stack([torch.from_numpy(sio.loadmat(f)["img"]).float().permute(2, 0, 1).clamp(0, 1)
                     for f in sorted(glob.glob(f"{ROOT}/LRDUN/data/simu/*.mat"))])
    r_in = torch.from_numpy(np.load(f"{ROOT}/experiments/in2set_resp.npy")).float().flatten()
    W = {"pan": torch.ones(NC) / NC, "in2set": r_in / r_in.sum()}
    src = open(f"{ROOT}/experiments/eval_adrnn.py", encoding="utf-8").read()
    src = src[:src.index("mask = torch.from_numpy(sio.loadmat(mask_path)")]
    src = src.replace("meas_p = gt.sum(1)", "meas_p = (gt * WRESP[None, :, None, None]).sum(1)")
    src = src.replace("ps.append(float(torch_psnr(out[0], gt[0])))", "ps.append(float(torch_psnr(out[0], gt[0]))); OUTS.append(out.detach().float())")
    src = src.replace('"PhiP": torch.ones(1, nC, H, W, device=dev)}',
                      '"PhiP": WRESP[None, :, None, None].expand(1, nC, H, W).contiguous()}')   # 11-05: told the response
    assert "WRESP" in src and "OUTS" in src and "WRESP[None, :, None, None].expand" in src
    tmp = "/tmp/fz_truth_dummy"
    os.makedirs(tmp, exist_ok=True)
    sys.argv = ["eval_adrnn.py", tmp, f"{ROOT}/LRDUN/data/mask/simu/mask.mat"]
    ns = {"__name__": "eval_adrnn_partial"}
    exec(compile(src, "eval_adrnn.py", "exec"), ns)
    mask = torch.from_numpy(sio.loadmat(f"{ROOT}/LRDUN/data/mask/simu/mask.mat")["mask"]).float().to(dev)
    ns["truths"] = [x[None].to(dev) for x in K]
    out = {}
    for c, (w, snr) in zip(COND, [("pan", None), ("in2set", None), ("pan", 20)]):
        ns["WRESP"], ns["OUTS"] = (W[w] * 28.0).to(dev), []
        ns["run"](mask, pan_snr=snr, quiet=True, seed=0)
        out[c] = torch.cat(ns["OUTS"]).cpu().half()
        print("adrnn", c, np.mean([psnr_paper(out[c][j].float().to(dev), K[j].to(dev)) for j in range(len(K))]), flush=True)
    torch.save(out, f"{ROOT}/results/FZ/fig1_adrnn.pt")

elif part == "ours":
    sys.path.insert(0, "../experiments/probeFZ")
    import fz_common as Z  # noqa: E402
    cal = Z.calibrate("SSR", log=lambda *a: None)
    X, X0, XP, _ = Z.load_set("SSR", "kaist")
    vA, vB = Z.variances(cal, X, X0, XP)
    out = {c: [] for c in COND + ["x0"]}
    with torch.no_grad():
        for j in range(len(X)):
            xs, x0, v = X[j:j + 1].to(dev), X0[j:j + 1].to(dev), vB[j:j + 1].to(dev)
            y = Z.Phi(xs, Z.M4)
            for c, (cam, noise, sb) in zip(COND, [("pan", "clean", 9500), ("in2set", "clean", 9500), ("pan", "20dB/s0", 9900)]):
                G, g, R = Z.cameras([cam], xs, noise, sb, j)
                out[c].append(Z.reproj(Z.fuse(x0, v, cal["KC"], G, g, R), y)[0].cpu().half())
            out["x0"].append(x0[0].cpu().half())
    out = {k: torch.stack(v) for k, v in out.items()}
    for c in COND:
        print("ours", c, np.mean([Z.met(out[c][j:j + 1].float().to(dev), X[j:j + 1].to(dev)) for j in range(len(X))]), flush=True)
    torch.save(out, f"{ROOT}/results/FZ/fig1_ours.pt")

else:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42})
    GT = torch.load("../results/AI/gt.pt", weights_only=False)["kaist"].float().clamp(0, 1)
    A = torch.load("../results/FZ/fig1_adrnn.pt")
    O = torch.load("../results/FZ/fig1_ours.pt")
    P = {(m, c): [psnr_paper(D[c][j].float(), GT[j]) for j in range(len(GT))] for m, D in (("adrnn", A), ("ours", O)) for c in COND}
    rec = {f"{m}/{c}": dict(mean=float(np.mean(v)), per_scene=v) for (m, c), v in P.items()}
    # scene: the one whose ADRNN-minus-ours gaps over the three conditions are closest to the ten-scene means
    gaps = np.array([[P[("adrnn", c)][j] - P[("ours", c)][j] for c in COND] for j in range(len(GT))])
    s = int(np.argmin(((gaps - gaps.mean(0)) ** 2).sum(1)))
    rec["scene"] = s + 1
    WL = np.linspace(450, 650, 28)

    def _g(x, mu, s1, s2):
        return np.exp(-0.5 * ((x - mu) / np.where(x < mu, s1, s2)) ** 2)
    CMF = np.stack([1.056 * _g(WL, 599.8, 37.9, 31.0) + 0.362 * _g(WL, 442.0, 16.0, 26.7) - 0.065 * _g(WL, 501.1, 20.4, 26.2),
                    0.821 * _g(WL, 568.8, 46.9, 40.5) + 0.286 * _g(WL, 530.9, 16.3, 31.1),
                    1.217 * _g(WL, 437.0, 11.8, 36.0) + 0.681 * _g(WL, 459.0, 26.0, 13.8)])
    M = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]]) @ CMF
    M = M / M.sum(1, keepdims=True)
    g = GT[s].numpy()
    ex = 0.9 / np.percentile(np.einsum("kc,chw->hwk", M, g), 99.5)
    srgb = lambda c: np.clip(np.einsum("kc,chw->hwk", M, c) * ex, 0, 1) ** (1 / 2.2)
    # crop: the 80x80 window with the largest ground-truth gradient energy (no reconstruction involved)
    C = 80
    gy, gx = np.abs(np.diff(g.mean(0), axis=0))[:, :-1], np.abs(np.diff(g.mean(0), axis=1))[:-1]
    e = gy + gx
    best = max(((e[r:r + C, c:c + C].sum(), r, c) for r in range(0, 256 - C, 8) for c in range(0, 256 - C, 8)))
    _, r0, c0 = best
    rec["crop"] = [r0, c0, C]
    cubes = {(m, c): D[c][s].float().numpy() for m, D in (("adrnn", A), ("ours", O)) for c in COND}
    errs = {k: np.abs(v - g).mean(0)[r0:r0 + C, c0:c0 + C] for k, v in cubes.items()}
    vmax = np.percentile(np.concatenate([v.ravel() for v in errs.values()]), 99)
    fig = plt.figure(figsize=(6.87 / 1.13, 2.05 / 1.13))
    gs = fig.add_gridspec(2, 8, width_ratios=[2.1, 1.05, 1, 1, 1, 1, 1, 1], wspace=0.04, hspace=0.06,
                          left=0.005, right=0.995, top=0.79, bottom=0.02)
    ag = fig.add_subplot(gs[:, 0])
    ag.imshow(srgb(g), interpolation="none")
    ag.add_patch(Rectangle((c0 - 0.5, r0 - 0.5), C, C, fill=False, ec="red", lw=1.0))
    ag.set_title(f"Ground truth, scene {s + 1}", fontsize=6.6, pad=2)
    ag.set_xticks([]); ag.set_yticks([])
    HEAD = [("Original configuration", "flat PAN, noiseless"), ("Response change", "PAN$'$, noiseless"),
            ("More camera noise", "flat PAN, 20 dB")]
    ROWS = [("adrnn", "ADRNN-XST\ntrained for\nflat PAN\n(fixed weights)"), ("ours", "SSR-L\n+ ours\n(fixed weights)")]
    for ri, (m, lab) in enumerate(ROWS):
        for ci, c in enumerate(COND):
            a1, a2 = fig.add_subplot(gs[ri, 2 + 2 * ci]), fig.add_subplot(gs[ri, 3 + 2 * ci])
            a1.imshow(srgb(cubes[(m, c)])[r0:r0 + C, c0:c0 + C], interpolation="none")
            a2.imshow(errs[(m, c)], cmap="inferno", vmin=0, vmax=vmax, interpolation="none")
            a1.text(0.04, 0.05, f"{P[(m, c)][s]:.2f}", transform=a1.transAxes, color="w", fontsize=6.4,
                    fontweight="bold" if m == "ours" else "normal", bbox=dict(facecolor="k", alpha=0.5, pad=0.8, lw=0))
            for a in (a1, a2):
                a.set_xticks([]); a.set_yticks([])
            if ri == 0:
                b0, b1 = a1.get_position(), a2.get_position()
                fig.text((b0.x0 + b1.x1) / 2, b0.y1 + 0.115, HEAD[ci][0], ha="center", va="bottom", fontsize=6.8,
                         fontweight="bold")
                fig.text((b0.x0 + b1.x1) / 2, b0.y1 + 0.02, HEAD[ci][1] + "\ncrop  |  |error|", ha="center",
                         va="bottom", fontsize=6.1, linespacing=1.15)
            if ci == 0:
                a1.set_ylabel(lab, fontsize=6.4, rotation=0, ha="right", va="center", labelpad=3)
    rec["err_vmax"] = float(vmax)
    fig.savefig("../results/FZ/fig1_robust.pdf")
    fig.savefig("../results/FZ/fig1_robust.png", dpi=250)
    json.dump(rec, open("../results/FZ/fig1_robust.json", "w"), indent=1)
    print({k: round(v["mean"], 2) for k, v in rec.items() if isinstance(v, dict)}, "scene", s + 1, "crop", rec["crop"])
