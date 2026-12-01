"""Fig. 5 with spectral curves (2026-10-31): fz_fig4.py (KAIST scenes 2 and 7, noiseless cameras, sRGB + |error| rows)
plus a row of spectral curves for an RGB camera: ground truth, SSR-L alone, and SSR-L with the
isotropic update and our update (CASSI projection, as in Table 1).  Regions by the rule of fz_fig_spec.py (8x8 patches
brighter than the scene median with the largest spectral angle of SSR-L alone; two per scene, 64 px apart), marked on
the ground-truth panels.
Split 2026-11-01: main figure without spectra (colour bar per scene) and a supplement figure of the spectra.
Run (LRDUN root on 66): python ../experiments/probeFZ/fz_fig3_qual.py -> results/FZ/fig3_qual.{pdf,png},
results/FZ/figS_spectra.{pdf,png}"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "pdf.fonttype": 42})
WL = np.linspace(450, 650, 28)


def _g(x, mu, s1, s2):
    return np.exp(-0.5 * ((x - mu) / np.where(x < mu, s1, s2)) ** 2)


CMF = np.stack([1.056 * _g(WL, 599.8, 37.9, 31.0) + 0.362 * _g(WL, 442.0, 16.0, 26.7) - 0.065 * _g(WL, 501.1, 20.4, 26.2),
                0.821 * _g(WL, 568.8, 46.9, 40.5) + 0.286 * _g(WL, 530.9, 16.3, 31.1),
                1.217 * _g(WL, 437.0, 11.8, 36.0) + 0.681 * _g(WL, 459.0, 26.0, 13.8)])
A = np.array([[3.2406, -1.5372, -0.4986], [-0.9689, 1.8758, 0.0415], [0.0557, -0.2040, 1.0570]]) @ CMF
A = A / A.sum(1, keepdims=True)


def srgb(c, e):
    return np.clip(np.einsum("kc,chw->hwk", A, c) * e, 0, 1) ** (1 / 2.2)


def psnr(img, ref):
    img, ref = np.round(img * 256), np.round(ref * 256)
    return float((10 * np.log10(255 * 255 / ((img - ref) ** 2).mean((-1, -2)))).mean())


GT = torch.load("../results/AI/gt.pt", weights_only=False)["kaist"].float().clamp(0, 1).numpy()
Cu = torch.load("../results/FZ/cubes_SSR.pt", weights_only=False)
ad = torch.load("../results/FZ/out_adrnn_kaist.pt", weights_only=False).float().numpy()
i2 = torch.load("../results/FZ/out_in2set_kaist.pt", weights_only=False).float().numpy()
scenes = [1, 6]
# three noiseless cameras (RGB_N + MS + PAN, 60 dB variance floor), ours, computed here for the two scenes
import sys  # noqa: E402
sys.path.insert(0, "../experiments/probeFZ")
import fz_common as Z  # noqa: E402
_cal = Z.calibrate("SSR", log=lambda *a: None)
_X, _X0, _XP, _ = Z.load_set("SSR", "kaist")
three = np.zeros(np.asarray(Cu["x0"]).shape, dtype=np.float32)
with torch.no_grad():
    for s_ in scenes:
        _, vB = Z.variances(_cal, _X[s_:s_ + 1], _X0[s_:s_ + 1], _XP[s_:s_ + 1])
        xs, x0 = _X[s_:s_ + 1].to(Z.dev), _X0[s_:s_ + 1].to(Z.dev)
        G, g, R = Z.cameras(["rgbN", "ms6", "pan"], xs, "clean", 9000, s_)
        three[s_] = Z.reproj(Z.fuse(x0, vB.to(Z.dev), _cal["KC"], G, g, R), Z.Phi(xs, Z.M4))[0].cpu().numpy()
LAM = np.array([453.5, 457.5, 462, 466, 471.5, 476.5, 481.5, 487, 492.5, 498, 504, 510, 516, 522.5, 529.5, 536.5, 544,
                551.5, 558.5, 567.5, 575.5, 584.5, 594.5, 604, 614.5, 625, 636.5, 648])
P, MIND = 8, 64
from matplotlib.patches import Rectangle  # noqa: E402


def _ang(a, b):
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


def pick(s):
    g, x = GT[s], np.asarray(Cu["x0"][s], np.float32)
    bright = g.mean(0)
    med = np.median(bright)
    cand = sorted(((_ang(x[:, r:r + P, c:c + P].mean((1, 2)), g[:, r:r + P, c:c + P].mean((1, 2))), r, c)
                   for r in range(0, g.shape[1] - P + 1, P) for c in range(0, g.shape[2] - P + 1, P)
                   if bright[r:r + P, c:c + P].mean() > med), reverse=True)
    out = []
    for _, r, c in cand:
        if all(max(abs(r - r2), abs(c - c2)) >= MIND for r2, c2 in out):
            out.append((r, c))
        if len(out) == 2:
            break
    return out


cols = [("Ground truth", None), ("SSR-L", Cu["x0"]), ("ADRNN-XST\n(TIP'25)", ad), ("SSR-L\n+ ours", Cu["pan/C"]),
        ("In2SET-9\n(CVPR'24)", i2), ("SSR-L\n+ ours", Cu["in2set/C"]), ("SSR-L\n+ ours", Cu["rgbG/C"]),
        ("SSR-L\n+ ours", three)]
GROUPS = [(1, 1, "CASSI"), (2, 3, "CASSI + PAN"), (4, 5, "CASSI + PAN$'$"), (6, 6, "CASSI + RGB"), (7, 7, "3 cameras")]
from mpl_toolkits.axes_grid1.inset_locator import inset_axes  # noqa: E402
# ---------------- main figure: images and error maps only (spectra moved to the supplement, 2026-11-01)
fig = plt.figure(figsize=(6.87 / 1.13, 3.9 / 1.13 + 0.25))   # scaled up by LaTeX: 6.2 pt prints at 7 pt
gi = fig.add_gridspec(2 * len(scenes), len(cols), wspace=0.03, hspace=0.04, left=0.01, right=0.975, top=0.83,
                      bottom=0.005)
axs = np.array([[fig.add_subplot(gi[r, c]) for c in range(len(cols))] for r in range(2 * len(scenes))])
PTS = {s: sorted(pick(s), key=lambda rc: rc[1]) for s in scenes}
for si, s in enumerate(scenes):
    g = GT[s]
    ex = 0.9 / np.percentile(np.einsum("kc,chw->hwk", A, g), 99.5)
    errs = [np.abs(np.asarray(c[s], dtype=np.float32) - g).mean(0) for _, c in cols[1:]]
    vmax = np.percentile(np.concatenate([e.ravel() for e in errs]), 99.5)
    PS = {ci: psnr(np.asarray(c[s], dtype=np.float32), g) for ci, (_, c) in enumerate(cols) if c is not None}
    BEST = {ci for c0, c1, _ in GROUPS if c1 > c0 for ci in range(c0, c1 + 1)
            if PS[ci] == max(PS[k] for k in range(c0, c1 + 1))}      # bold: highest PSNR within an input group
    for ci, (name, cube) in enumerate(cols):
        a1, a2 = axs[2 * si, ci], axs[2 * si + 1, ci]
        img = g if cube is None else np.asarray(cube[s], dtype=np.float32)
        a1.imshow(srgb(img, ex), interpolation="none")      # full 256x256 pixels in the PDF
        if si == 0:
            a1.set_title(name, fontsize=6.3, fontweight="bold" if "ours" in name else "normal")
        if cube is not None:
            p_ = psnr(img, g)
            a1.text(0.97, 0.04, f"{p_:.2f}", transform=a1.transAxes, ha="right", va="bottom", color="w", fontsize=6.5,
                    fontweight="bold" if ci in BEST else "normal",
                    bbox=dict(facecolor="k", alpha=0.45, pad=1, lw=0))
            im = a2.imshow(errs[ci - 1], cmap="inferno", vmin=0, vmax=vmax, interpolation="none")
        else:
            a2.axis("off")
            a2.text(0.5, 0.80, f"scene {s + 1}\n|error|", ha="center", va="center", fontsize=6.3,
                    transform=a2.transAxes)
            cax = inset_axes(a2, width="62%", height="9%", loc="center", bbox_to_anchor=(-0.08, -0.12, 1, 1),
                             bbox_transform=a2.transAxes, borderpad=0)
        for a in (a1, a2):
            a.set_xticks([]); a.set_yticks([])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0, vmax])
    cbar.ax.set_xticklabels(["0", f"{vmax:.3f}"])
    cbar.ax.tick_params(labelsize=6.0, length=2, pad=1)
    cbar.outline.set_linewidth(0.5)
for c0, c1, txt in GROUPS:                     # input groups above the column titles: compare within a group
    b0, b1 = axs[0, c0].get_position(), axs[0, c1].get_position()
    yb = b0.y1 + 0.085
    fig.add_artist(plt.Line2D([b0.x0 + 0.004, b1.x1 - 0.004], [yb, yb], transform=fig.transFigure, color="0.3", lw=0.7))
    fig.text((b0.x0 + b1.x1) / 2, yb + 0.008, txt, ha="center", va="bottom", fontsize=6.6, fontweight="bold")
fig.savefig("../results/FZ/fig3_qual.pdf")
fig.savefig("../results/FZ/fig3_qual.png", dpi=220)

# ---------------- supplement: spectra of the marked regions, RGB camera
fig = plt.figure(figsize=(6.87 / 1.13, 1.95))
gs = fig.add_gridspec(1, 7, width_ratios=[1.05, 1, 1, 0.3, 1.05, 1, 1], wspace=0.62, left=0.005, right=0.975,
                      top=0.86, bottom=0.30)
CURVES = [("Ground truth", "k", "-", 1.3), ("SSR-L", "0.55", ":", 1.1), ("SSR-L + isotropic", "tab:orange", "--", 1.0),
          ("SSR-L + ours", "tab:red", "-", 1.3)]
for si, s in enumerate(scenes):
    g = GT[s]
    ex = 0.9 / np.percentile(np.einsum("kc,chw->hwk", A, g), 99.5)
    ag = fig.add_subplot(gs[0, 4 * si])
    ag.imshow(srgb(g, ex), interpolation="none")
    ag.set_title(f"scene {s + 1}", fontsize=6.5, pad=2)
    ag.set_xticks([]); ag.set_yticks([])
    cb = [g, np.asarray(Cu["x0"][s], np.float32), np.asarray(Cu["rgbG/A"][s], np.float32),
          np.asarray(Cu["rgbG/C"][s], np.float32)]
    for pi, (r, c) in enumerate(PTS[s]):
        lab = "abcd"[2 * si + pi]
        m_ = 4
        ag.add_patch(Rectangle((c - 0.5 - m_, r - 0.5 - m_), P + 2 * m_, P + 2 * m_, fill=False, ec="red", lw=1.0))
        xc = min(max(c + P / 2, 14), g.shape[2] - 14)
        above = r - m_ > 30
        ag.text(xc, r - m_ - 3 if above else r + P + m_ + 3, f"({lab})", color="w", fontsize=6.0, ha="center",
                va="bottom" if above else "top", bbox=dict(facecolor="k", alpha=0.6, pad=0.5, lw=0))
        ax = fig.add_subplot(gs[0, 4 * si + 1 + pi])
        for (name, col, ls, lw), cube in zip(CURVES, cb):
            ax.plot(LAM, cube[:, r:r + P, c:c + P].mean((1, 2)), color=col, ls=ls, lw=lw, label=name)
        ax.set_title(f"({lab})", fontsize=6.5, pad=2)
        ax.set_xlabel("wavelength (nm)", fontsize=6.3, labelpad=1)
        ax.tick_params(labelsize=6.2, pad=1, length=2)
        ax.set_xlim(450, 650)
        ax.set_xticks([500, 600])
        ax.yaxis.set_major_locator(plt.MaxNLocator(3))
h, l = fig.axes[-1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=6.3, handlelength=2.4, columnspacing=1.0,
           bbox_to_anchor=(0.5, -0.02))
fig.savefig("../results/FZ/figS_spectra.pdf")
fig.savefig("../results/FZ/figS_spectra.png", dpi=220)
print("done")
