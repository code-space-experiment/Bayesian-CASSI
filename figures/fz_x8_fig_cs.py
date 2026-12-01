"""Supplement figure for X8-D (2026-10-31): the crops of Fig. 1 with component substitution (fz_x8_cs.py) next to our
update, for every reconstructor of Fig. 1.  Columns: PAN | (reconstructor + CS, reconstructor + ours) x 3.
Derived from fz_x8_fig_crop.py (same crops, zooms, normalization).
Run (LRDUN root on 66): python ../experiments/probeFZ/fz_x8_fig_cs.py <real_dir>
"""
import sys

import matplotlib
import numpy as np
import scipy.io as sio
import torch
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

D = sys.argv[1]
GAPTV = False
LAM = np.array([463, 466, 470, 473, 477, 479, 481, 485, 490, 493, 495, 501, 505, 509, 513, 517, 522, 526, 530, 535, 541,
                546, 550, 553, 559, 563, 570, 575, 582, 589, 596, 607, 613, 618, 627, 637, 648, 659, 671, 684], float)
Wt = np.stack([np.exp(-0.5 * ((LAM - c) / 25) ** 2) for c in (610, 550, 470)])
Wt /= Wt.sum(1, keepdims=True)
T = "isotropic + template"
# crop (r0, r1, c0, c1) and enlarged detail (r, c, h, w) in scene pixels; iw: inset width / panel width
ROWS = [dict(meas="meas_indoor04", crop=(520, 975, 560, 1080), zoom=(595, 680, 100, 130), corner="tr", iw=0.40,
             bbs=[("x8_outputs", "DAUHST", "DAUHST"), ("x8_outputs_mst", "MST", "MST")]
             + [("x8b_outputs_scenei4", "GAP-TV", "GAP-TV")] * GAPTV + [("x8_outputs_adrnn_in", "ADRNN_a_1028", "ADRNN-XST")]),
        dict(meas="meas_outdoor01", crop=(70, 648, 40, 700), zoom=(350, 60, 80, 320), corner="br", iw=0.62,
             bbs=[("x8_outputs_rdluf_out", "RDLUF", "RDLUF"), ("x8_outputs_lnet_out", "LNET", "L-Net")]
             + [("x8b_outputs_sceneo1", "GAP-TV", "GAP-TV")] * GAPTV + [("x8_outputs_adrnn_out", "ADRNN_outdoor", "ADRNN-XST")])]
NB = len(ROWS[0]["bbs"])
NCOL = 1 + 2 * NB
CS = torch.load(f"{D}/x8_cs_outputs.pt")
FULL = {"RDLUF": "RDLUF-MixS2", "L-Net": "\u03bb-net"}


def norm(img):
    return np.clip(img / np.percentile(img, 99.5), 0, 1)


def place(ax, img, box, corner, iwf, label=None):
    h, w = img.shape[:2]
    r, c, bh, bw = box
    iw = int(iwf * w)
    ih = int(iw * bh / bw)
    crop = Image.fromarray((img[r:r + bh, c:c + bw] * 255).astype(np.uint8)).resize((iw, ih), Image.LANCZOS)
    out = img.copy()
    m = 5
    y0 = m if corner[0] == "t" else h - ih - m
    x0 = m if corner[1] == "l" else w - iw - m
    out[y0:y0 + ih, x0:x0 + iw] = np.asarray(crop) / 255.0
    ax.imshow(out, interpolation="lanczos", aspect="auto")
    ax.add_patch(Rectangle((c, r), bw, bh, fill=False, ec="red", lw=0.6))
    ax.add_patch(Rectangle((x0, y0), iw, ih, fill=False, ec="red", lw=0.7))
    if label:
        lx = 0.03 if corner[1] == "r" else 0.97
        ax.text(lx, 0.04, label, transform=ax.transAxes, color="white", fontsize=7, ha="left" if lx < 0.5 else "right",
                va="bottom")


plt.rcParams.update({"font.size": 7, "font.family": "STIXGeneral", "mathtext.fontset": "stix"})
Wd = 174.6 / 25.4
R0, R1, C0, C1 = ROWS[0]["crop"]
assert all(abs((r["crop"][1] - r["crop"][0]) / (r["crop"][3] - r["crop"][2]) - (R1 - R0) / (C1 - C0)) < 0.005 for r in ROWS)
ph = Wd / NCOL * (R1 - R0) / (C1 - C0)
top = 0.25                                  # two-line title above every row
fig, ax = plt.subplots(len(ROWS), NCOL, figsize=(Wd, (ph + top) * len(ROWS)), squeeze=False)
for i, row in enumerate(ROWS):
    m = sio.loadmat(f"{D}/{row['meas']}.mat", variable_names=["panInput"])
    R0, R1, C0, C1 = row["crop"]
    box = (row["zoom"][0] - R0, row["zoom"][1] - C0, row["zoom"][2], row["zoom"][3])

    def rgb(f, key):
        return norm(np.einsum("rc,chw->hwr", Wt, torch.load(f"{D}/{f}.pt")[key].float().numpy()[:, R0:R1, C0:C1]))
    panels = [(np.repeat(norm(m["panInput"][R0:R1, C0:C1])[..., None], 3, 2), "PAN\n(input)")]
    for f, key, name in row["bbs"]:
        name = FULL.get(name, name)
        cs = norm(np.einsum("rc,chw->hwr", Wt, CS[f"{f}/{key} + component substitution"].float().numpy()[:, R0:R1, C0:C1]))
        panels += [(cs, f"{name}\n+ comp. subst."), (rgb(f, f"{key} + {T}"), f"{name}\n+ ours")]
    for k, (img, label) in enumerate(panels):
        a = ax[i, k]
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
        place(a, img, box, row["corner"], row["iw"])
        a.set_title(label, fontsize=7, pad=1.5, linespacing=1.0)
plt.subplots_adjust(left=0.002, right=0.998, top=1 - top / ((ph + top) * len(ROWS)), bottom=0.002, wspace=0.02,
                    hspace=top / ph)
plt.savefig(f"{D}/fz_fig_real_cs.pdf", dpi=300)
plt.savefig(f"{D}/fz_fig_real_cs.png", dpi=300)
print("ok")
