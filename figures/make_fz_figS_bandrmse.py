"""Supplement figure of error per band (fz_figS_bandrmse), split from make_fz_figs_v2.py on 2026-11-08;
same data and style, legend "ours" relabelled "structured". Run: py -3 make_fz_figS_bandrmse.py (cwd = this folder)"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

R = Path("../../../results/FZ")
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.2, "axes.labelsize": 7, "legend.fontsize": 6.2,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "font.family": "DejaVu Sans",
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.2,
                     "lines.markersize": 3.5, "savefig.dpi": 300})
COL, FULL = 3.28 / 1.13, 6.87 / 1.13
NORMAL = ["DPU", "SSR", "DAUHST", "RDLUF", "MSTPP"]
C_OURS, C_A, C_B, C_R1, C_R2, C_X0 = "#c0392b", "#7f8c8d", "#2e86c1", "#16a085", "#d68910", "0.55"
mech = {b: json.load(open(R / f"mech_{b}.json")) for b in NORMAL}

def save(fig, name):
    fig.savefig(f"../{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)

fig, ax = plt.subplots(figsize=(COL, 1.8))
br = mech["SSR"]["band_rmse"]
bands = np.arange(1, 29)
ax.plot(bands, br["x0"], color=C_X0, label="SSR-L alone")
for t, c, nm in [("A", C_A, "+PAN, isotropic"), ("B", C_B, "+PAN, per-voxel variance"), ("C", C_OURS, "+PAN, structured")]:
    ax.plot(bands, br[f"pan/{t}"], color=c, label=nm, ls="--" if t != "C" else "-")
ax.set_xlabel("band"); ax.set_ylabel("RMSE")
ax.legend(frameon=False, fontsize=6.2)
save(fig, "figS_bandrmse")
save(fig, "fz_figS_bandrmse")
