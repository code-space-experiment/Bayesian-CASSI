"""Supplement Fig. S1 (spectra) only, legend relabelled 2026-11-08 (ours (Iso.) / ours (Struct.)).
Same data, regions and styles as fz_fig3_qual.py. Run from LRDUN root on 66 -> results/FZ/figS_spectra_v2.{pdf,png}"""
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
scenes = [1, 6]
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

PTS = {s: sorted(pick(s), key=lambda rc: rc[1]) for s in scenes}

# ---------------- supplement: spectra of the marked regions, RGB camera
fig = plt.figure(figsize=(6.87 / 1.13, 1.95))
gs = fig.add_gridspec(1, 7, width_ratios=[1.05, 1, 1, 0.3, 1.05, 1, 1], wspace=0.62, left=0.005, right=0.975,
                      top=0.86, bottom=0.30)
CURVES = [("Ground truth", "k", "-", 1.3), ("SSR-L", "0.55", ":", 1.1), ("SSR-L + ours (Iso.)", "tab:orange", "--", 1.0),
          ("SSR-L + ours (Struct.)", "tab:red", "-", 1.3)]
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
fig.savefig("../results/FZ/figS_spectra_v2.pdf")
fig.savefig("../results/FZ/figS_spectra_v2.png", dpi=220)
