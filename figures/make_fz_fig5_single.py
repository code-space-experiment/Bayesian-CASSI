"""Fig. 5 as a single-column figure (2026-11-01): (a) error correlation vs band separation, (b) true /
predicted error variance along PAN.  The calibration-image panel of make_fz_figs_v3.py moves to the supplement
(fz_figS_calib).  Same data and styles as make_fz_figs_v3.py.
Run: py -3 make_fz_fig5_single.py  (cwd = this folder; PDFs go to ../)"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path("../../../results/FZ")
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.2, "axes.labelsize": 7, "legend.fontsize": 6.4,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.3,
                     "lines.markersize": 3.6, "savefig.dpi": 300})
COL = 3.25 / 1.13
NORMAL = ["DPU", "SSR", "L9", "DAUHST", "RDLUF", "MSTPP"]   # 11-08: all six
NAMES = {"DPU": "DPU-9", "SSR": "SSR-L", "L9": "LRDUN-9", "DAUHST": "DAUHST-9", "RDLUF": "RDLUF-9", "MSTPP": "MST++"}
C_OURS, C_A, C_B = "#c0392b", "#7f8c8d", "#2e86c1"
m = lambda v: float(np.mean(v))  # noqa: E731
mech = {b: json.load(open(R / f"mech_{b}.json")) for b in NORMAL}
X3 = {b: json.load(open(R / f"x3_{b}.json")) for b in NORMAL}


def save(fig, name):
    fig.savefig(f"../{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 5, single column
fig, axs = plt.subplots(1, 2, figsize=(COL, 1.62), gridspec_kw=dict(width_ratios=[1, 1.15]))
ax = axs[0]
d = np.arange(1, 28)
cc = np.array([[np.mean(np.diag(np.array(mech[b]["K0_C"]), k)) for k in d] for b in NORMAL])
ax.fill_between(d, cc.min(0), cc.max(0), color=C_OURS, alpha=0.2, lw=0, label="range")
ax.plot(d, cc.mean(0), color=C_OURS, lw=1.3, label="mean")
ax.plot(d, np.zeros_like(d, dtype=float), "--", color=C_A, lw=1.1)
ax.text(27, 0.05, "isotropic,\nper-voxel", fontsize=6.2, color=C_A, ha="right", va="bottom")
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.02, 1.02), fontsize=6.2, handlelength=1.4,
          labelspacing=0.25)
ax.set_xlabel("band separation")
ax.set_ylabel("error correlation")
ax.set_ylim(-0.1, 1.0)
ax.set_xticks([1, 10, 20])
ax.set_title("(a) Error correlation", loc="left")
ax = axs[1]
yb = np.arange(len(NORMAL))[::-1]
for t, c, mk, nm in [("A", C_A, "s", "isotropic"), ("B", C_B, "^", "per-voxel"), ("C", C_OURS, "o", "structured")]:
    ax.plot([mech[b]["ratio"][f"pan/{t}"] for b in NORMAL], yb, mk, color=c, label=nm, ms=3.8)
ax.axvline(1, color="k", lw=0.7, ls="--")
ax.text(1, 7.75, "accurate", fontsize=6.2, ha="center", va="bottom", bbox=dict(fc="white", ec="none", pad=0.6))
ax.axvspan(1.6, 2000, color=C_A, alpha=0.08, lw=0)
ax.set_xscale("log")
ax.set_xlim(0.15, 2000)
ax.set_ylim(-0.6, 8.3)
ax.set_xticks([0.2, 1, 10, 100, 1000], ["0.2", "1", "10", "100", ""])
ax.set_yticks(yb, [NAMES[b] for b in NORMAL])
ax.set_xlabel("empirical / predicted variance")
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.04, 1.0), fontsize=6.2, handletextpad=0.1,
          labelspacing=0.3, borderaxespad=0.1)
ax.set_title("(b) Underestimation of error variance", loc="left")
fig.subplots_adjust(left=0.13, right=0.99, bottom=0.24, top=0.88, wspace=0.75)
save(fig, "fz_fig5_mechanism_col")

# ---------------------------------------------------------------- supplement: calibration images
fig, axs = plt.subplots(1, 2, figsize=(COL, 1.45))
for ax, cam, lab in ((axs[0], "rgbG", "RGB side camera"), (axs[1], "pan", "PAN side camera")):
    for t, c, nm in (("A", C_A, "isotropic"), ("C", C_OURS, "structured")):
        mu, lo, hi = [], [], []
        for k in range(1, 6):
            vals_ = [v[f"{cam}_{t}"] for bb in ("DPU", "SSR") for v in X3[bb]["subsets"].values() if v["k"] == k]
            mu.append(m(vals_)); lo.append(min(vals_)); hi.append(max(vals_))
        ax.fill_between(range(1, 6), lo, hi, color=c, alpha=0.18, lw=0)
        ax.plot(range(1, 6), mu, "-" if t == "C" else "--", color=c, marker="o" if t == "C" else "s", label=nm)
    ax.set_title(lab, loc="left")
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("calibration images")
axs[0].set_ylabel("PSNR (dB)")
axs[1].legend(frameon=False, loc="lower right", fontsize=6.2, handlelength=1.6, labelspacing=0.25)
fig.subplots_adjust(left=0.14, right=0.99, bottom=0.27, top=0.87, wspace=0.4)
save(fig, "fz_figS_calib")
print("done")
