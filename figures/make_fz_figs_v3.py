"""Figures of the paper (2026-10-31), redesign of make_fz_figs_v2.py; supersedes it for Figs. 4 and 5.
  fz_fig3_capability : 1 x 3  (a) absolute PSNR per side camera (response or noise), SSR-L with our update against
                       the two dual-camera networks, dashed line = SSR-L alone;  (b) cameras added in turn, 40 dB and
                       noiseless;  (c) frames up to 32, with 8 frames + RGB
  fz_fig5_mechanism  : 1 x 3  (a) error correlation vs band separation, mean and range of five reconstructors;
                       (b) true / predicted error variance along PAN;  (c) calibration images, RGB and PAN regions
  fz_figS_alpha      : supplement, shrinkage of the template (was Fig. 5d)
Outputs go to the parent folder (paper figs/); PNG previews stay here.
Run: py -3 make_fz_figs_v3.py  (cwd = this folder)"""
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
FULL = 6.87 / 1.13
NORMAL = ["DPU", "SSR", "DAUHST", "RDLUF", "MSTPP"]
ALL6 = ["DPU", "SSR", "L9", "DAUHST", "RDLUF", "MSTPP"]   # 11-08: panels (b, c) use all six
NAMES = {"DPU": "DPU-9", "SSR": "SSR-L", "DAUHST": "DAUHST-9", "RDLUF": "RDLUF-MixS2-9", "MSTPP": "MST++"}
C_OURS, C_A, C_B, C_R1, C_R2, C_X0 = "#c0392b", "#7f8c8d", "#2e86c1", "#16a085", "#d68910", "0.55"
m = lambda v: float(np.mean(v))  # noqa: E731
K = {b: json.load(open(R / f"x10_{b}_kaist.json")) for b in ALL6}
X3 = {b: json.load(open(R / f"x3_{b}.json")) for b in NORMAL}


def save(fig, name):
    fig.savefig(f"../{name}.pdf", bbox_inches="tight")
    fig.savefig(f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


# ================================================================ capability
fig, axs = plt.subplots(1, 3, figsize=(FULL, 2.25), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))

# (a) absolute PSNR per side camera; noisy rows use each network's training response, ours flat PAN
ad, i2 = json.load(open(R / "x7_adrnn.json")), json.load(open(R / "x7_in2set.json"))
told = json.load(open(R / "x31" / "eval_released.json"))   # ADRNN-XST told the actual response (fz_x31 eval)
a12, i12, o12 = json.load(open(R / "x12_adrnn.json")), json.load(open(R / "x12_in2set.json")), json.load(open(R / "x12_ours_SSR.json"))
ours = {c: m(K["SSR"]["single"][f"{c}/clean"]["C"]) for c in ("pan", "in2set", "mono", "gauss")}
rows = [("PAN", "pan", None), ("PAN$'$", "in2set", None), ("mono", "mono", None), ("Gaussian", "gauss", None),
        ("SNR 30 dB", None, 30), ("SNR 20 dB", None, 20)]
A0, I0, O0 = ad["kaist/pan"]["mean"]["psnr"], i2["kaist/in2set"]["mean"]["psnr"], ours["pan"]
vals = {"ADRNN-XST": [], "In2SET-9": [], "SSR-L + ours": []}
for lab, c, snr in rows:
    if c:
        vals["ADRNN-XST"].append(told[f"{c}/clean"] - told["pan/clean"])   # 11-05: response passed through PhiP
        vals["In2SET-9"].append(i2[f"kaist/{c}"]["mean"]["psnr"] - I0)
        vals["SSR-L + ours"].append(ours[c] - O0)
    else:
        vals["ADRNN-XST"].append(a12[f"pan/{snr}"] - a12["clean"])
        vals["In2SET-9"].append(i12[f"in2set/{snr}"] - i12["clean"])          # its own response, noisy
        vals["SSR-L + ours"].append(o12[f"pan/{snr}"]["C"] - O0)
ax = axs[0]
y = np.arange(len(rows))[::-1]
x0_ssr = m(K["SSR"]["x0"])
base = {"ADRNN-XST": A0, "In2SET-9": I0, "SSR-L + ours": O0}
ax.axvline(x0_ssr, color="0.45", lw=0.9, ls="--", zorder=1)
ax.text(x0_ssr + 0.35, 6.75, f"SSR-L alone\n{x0_ssr:.1f} dB", fontsize=6.2, color="0.35", ha="left", va="top")
for yy in y:
    ax.axhline(yy, color="0.92", lw=0.6, zorder=0)
for k, (nm, col, mk, lab) in enumerate([("ADRNN-XST", C_R1, "s", "ADRNN-XST"), ("In2SET-9", C_R2, "^", "In2SET-9"),
                                         ("SSR-L + ours", C_OURS, "o", "SSR-L + ours")]):
    v = base[nm] + np.array(vals[nm])
    ax.plot(v, y + (1 - k) * 0.18, mk, color=col, ms=4.2 if mk != "o" else 4.6, label=lab, zorder=3 + (k == 2))
ax.axhline(1.5, color="0.6", lw=0.6, ls=":")
ax.set_yticks(y, [r[0] for r in rows])
ax.tick_params(axis="y", length=0)
ax.set_xlabel("PSNR (dB)")
ax.set_xlim(28.5, 47)
ax.set_ylim(-0.6, 6.85)
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.01, 1.01), fontsize=6.2, handlelength=1.0,
          handletextpad=0.3, labelspacing=0.3)
ax.set_title("(a) Changing the side camera", loc="left")

# (b) adding cameras: 40 dB and noiseless, isotropic vs ours; CASSI-only start
SEQ = ["rgbN", "rgbN+ms6", "rgbN+ms6+pan"]
x0 = m([m(K[b]["x0"]) for b in ALL6])


def stack(noise, t):
    v = []
    for s in SEQ:
        per = []
        for b in ALL6:
            ks = [q for q in K[b]["stack"] if q.startswith(f"rgb_first/{s}/") and
                  ((noise == "40dB" and "40dB" in q) or (noise == "clean" and q.endswith("clean")))]
            per.append(m([m(K[b]["stack"][q][t]) for q in ks]))
        v.append(m(per))
    return v


ax = axs[1]
xs = [0, 1, 2]
o40, a40, oc, ac = stack("40dB", "C"), stack("40dB", "A"), stack("clean", "C"), stack("clean", "A")
ax.fill_between(xs, a40, o40, color=C_OURS, alpha=0.15, lw=0)
ax.plot(xs, o40, "-o", color=C_OURS)
ax.plot(xs, a40, "--s", color=C_A)
ax.plot(xs, oc, "-o", color=C_OURS, mfc="white")
ax.plot(xs, ac, "--s", color="0.25", mfc="white")
for yv, txt, col in ((o40[-1], "structured", C_OURS), (a40[-1], "isotropic", C_A), (oc[-1] - 0.15, "structured", C_OURS),
                     (ac[-1] + 0.15, "isotropic", "0.25")):
    ax.text(2.2, yv, txt, fontsize=6.2, color=col, va="center")
ax.text(-0.1, 50.45, "noiseless cameras", fontsize=6.2, color="0.25")
ax.text(0.05, 45.62, "cameras at 40 dB", fontsize=6.2, color="0.25", va="center")
ax.text(1.62, (o40[-1] + a40[-1]) / 2 - 0.2, f"+{o40[-1] - a40[-1]:.2f} dB", fontsize=6.4, color=C_OURS, ha="center",
        va="center")
ax.set_xticks(xs, ["RGB$_\\mathrm{N}$", "+MS", "+PAN"])
ax.set_xlabel("cameras (added in turn)")
ax.set_xlim(-0.2, 2.85)
ax.spines["bottom"].set_bounds(0, 2)
ax.set_ylim(44.2, 50.8)
ax.set_ylabel("PSNR (dB)")
ax.set_title("(b) Adding cameras", loc="left")

# (c) adding frames (noiseless), with 8 frames + RGB
T32 = {b: json.load(open(R / f"mf3g_trans32_{b}.json"))["rows"] for b in ALL6}
CAM = {b: json.load(open(R / f"mf3g_cam_{b}.json"))["rows"] for b in ALL6}
Ks = [1, 4, 8, 16, 32]
ax = axs[2]
curves = {}
for v, c, ls, mk, nm in [("avg", C_X0, ":", "v", "mean of frames"), ("const", C_A, "--", "s", "isotropic"),
                         ("diag", C_B, "--", "^", "per-voxel"), ("struct", C_OURS, "-", "o", "structured")]:
    ys = [m([m(T32[b][f"none/K{k}"][f"{v}.psnr" if k > 1 else "single.psnr"]) for b in ALL6]) for k in Ks]
    curves[v] = ys
    ax.plot(Ks, ys, ls, marker=mk, color=c, label=nm)
    ax.text(42, ys[-1] + {"avg": 0, "const": -0.9, "diag": 0.6, "struct": 0}[v], nm, fontsize=6.2, color=c, va="center")
ax.fill_between(Ks, curves["diag"], curves["struct"], color=C_OURS, alpha=0.12, lw=0)
rgb8 = m([m(CAM[b]["clean/K8"]["struct.psnr"]) for b in ALL6])
ax.plot([8], [rgb8], "D", color=C_OURS, ms=5)
ax.text(6.6, rgb8, f"8 frames\n+ RGB\n{rgb8:.1f} dB", fontsize=6.2, color=C_OURS, ha="right", va="center")
ax.text(33, curves["struct"][-1] + 1.3, f"+{curves['struct'][-1] - curves['struct'][0]:.1f} dB", fontsize=6.4,
        color=C_OURS, ha="right", va="bottom")
ax.set_xscale("log", base=2)
ax.set_xticks(Ks, [str(k) for k in Ks])
ax.minorticks_off()
ax.set_xlim(0.85, 75)
ax.spines["bottom"].set_bounds(1, 32)
ax.set_ylim(38, 56)
ax.set_xlabel("frames")
ax.set_ylabel("PSNR (dB)")
ax.set_title("(c) Adding frames", loc="left")
fig.tight_layout(w_pad=1.0)
save(fig, "fz_fig3_capability")

# ================================================================ mechanism
LAM = np.array([453.5, 457.5, 462, 466, 471.5, 476.5, 481.5, 487, 492.5, 498, 504, 510, 516, 522.5, 529.5, 536.5, 544,
                551.5, 558.5, 567.5, 575.5, 584.5, 594.5, 604, 614.5, 625, 636.5, 648])
mech = {b: json.load(open(R / f"mech_{b}.json")) for b in NORMAL}
fig = plt.figure(figsize=(FULL - 0.22, 2.1))
gs = fig.add_gridspec(2, 3, width_ratios=[1, 1.1, 1], hspace=0.12)
axs = [fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[:, 1])]
axs.append(fig.add_subplot(gs[0, 2]))
axs.append(fig.add_subplot(gs[1, 2], sharex=axs[2]))
ax = axs[0]
d = np.arange(1, 28)
cc = np.array([[np.mean(np.diag(np.array(mech[b]["K0_C"]), k)) for k in d] for b in NORMAL])
ax.fill_between(d, cc.min(0), cc.max(0), color=C_OURS, alpha=0.2, lw=0, label="range")
ax.plot(d, cc.mean(0), color=C_OURS, lw=1.4, label="mean of 5 networks")
ax.plot(d, np.zeros_like(d, dtype=float), "--", color=C_A, lw=1.2, label="isotropic, per-voxel")
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.07), fontsize=6.2, handlelength=1.6)
ax.set_xlabel("band separation (bands)")
ax.set_ylabel("error correlation")
ax.set_ylim(-0.1, 1.0)
ax.set_title("(a) Error correlation", loc="left")
ax = axs[1]
yb = np.arange(len(NORMAL))[::-1]
for t, c, mk, nm in [("A", C_A, "s", "isotropic"), ("B", C_B, "^", "per-voxel"), ("C", C_OURS, "o", "ours")]:
    ax.plot([mech[b]["ratio"][f"pan/{t}"] for b in NORMAL], yb, mk, color=c, label=nm, ms=4.5)
ax.axvline(1, color="k", lw=0.7, ls="--")
ax.axvspan(1.6, 200, color=C_A, alpha=0.08, lw=0)
ax.text(11, -0.75, "underestimated 8\u201317\xd7", fontsize=6.2, color="0.3", ha="center", va="center")
ax.set_xscale("log")
ax.set_xlim(0.5, 200)
ax.set_ylim(-1.1, 4.6)
ax.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
ax.set_yticks(yb, [NAMES[b] for b in NORMAL])
ax.set_xlabel("true / predicted variance along PAN")
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.09, 1.02), fontsize=6.2, handletextpad=0.2,
          labelspacing=0.3)
ax.set_title("(b) Error variance along PAN", loc="left")
for ax, cam, lab in ((axs[2], "rgbG", "RGB side camera"), (axs[3], "pan", "PAN side camera")):
    lo_all, hi_all = [], []
    for t, c, nm in (("A", C_A, "isotropic"), ("C", C_OURS, "ours")):
        mu, lo, hi = [], [], []
        for k in range(1, 6):
            vals_ = [v[f"{cam}_{t}"] for bb in ("DPU", "SSR") for v in X3[bb]["subsets"].values() if v["k"] == k]
            mu.append(m(vals_)); lo.append(min(vals_)); hi.append(max(vals_))
        ax.fill_between(range(1, 6), lo, hi, color=c, alpha=0.18, lw=0)
        ax.plot(range(1, 6), mu, "-" if t == "C" else "--", color=c, marker="o" if t == "C" else "s", label=nm)
        lo_all += lo; hi_all += hi + mu
    ax.set_ylim(min(lo_all) - 0.3, max(hi_all) + 0.9)
    ax.text(0.02, 0.97, lab, transform=ax.transAxes, fontsize=6.2, color="0.2", ha="left", va="top")
    ax.set_facecolor("#f6f6f4")
axs[2].tick_params(labelbottom=False)
axs[2].set_title("(c) Calibration images", loc="left")
axs[3].set_xticks(range(1, 6))
axs[3].set_xlabel("calibration images")
axs[3].set_ylabel("PSNR (dB)")
axs[3].yaxis.set_label_coords(-0.17, 1.06)
axs[2].legend(frameon=False, loc="lower right", fontsize=6.2, handlelength=1.8, labelspacing=0.3)
fig.subplots_adjust(left=0.07, right=0.995, bottom=0.19, top=0.9, wspace=0.62)
save(fig, "fz_fig5_mechanism")

# ================================================================ supplement: template shrinkage
fig, ax = plt.subplots(figsize=(3.28 / 1.13 - 0.1, 1.75))
al = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
for key, nm, mk, ls, c in (("pan", "PAN", "o", "-", C_OURS), ("rgbG", "RGB", "s", "--", "#7b241c"),
                           ("rgbN+ms6+pan", "three cameras", "^", ":", "0.3")):
    ax.plot(al, [m([X3[bb]["alpha"][key][str(v)] - X3[bb]["alpha"][key]["A"] for bb in NORMAL]) for v in al], ls,
            marker=mk, color=c, label=nm)
ax.axhline(0, color=C_A, ls="--", lw=0.9)
ax.text(0.0, 0.04, "isotropic", fontsize=6.2, color=C_A, va="bottom")
ax.set_xlabel(r"shrinkage $\alpha$ (1: no band correlation)")
ax.set_ylabel("gain over isotropic (dB)")
ax.legend(frameon=False, fontsize=6.2, loc="lower left", bbox_to_anchor=(0.0, 0.12), handlelength=1.8, labelspacing=0.3)
fig.tight_layout()
save(fig, "fz_figS_alpha")
print("done", {k: [round(x, 2) for x in v] for k, v in vals.items()})
