"""Main real-data figure, crop version v4 (11-06): titles on the top row only (Input (CASSI), Input (PAN), A / A', B / B',
GAP-TV, ADRNN-XST, Ours), no CS column; Ours uses reconstructor A of the row.  Derived from fz_x8_fig_crop.py; data, crops and
normalisation unchanged.  Run on 66: python fz_x8_fig_crop_v4.py <real_dir>
Main real-data figure, crop version (in the paper): each panel is the object crop (the whole doll / the sign), with a
detail of it enlarged in a corner.  Derived from fz_x8_fig_2scenes.py; same rows and columns (no GAP-TV).
Original docstring of fz_x8_fig_2scenes.py follows.

Main real-data figure (8-column version in the paper: nogaptv): the two scenes with released reconstructions, one per row, full frames with a red box and a
zoomed inset (full width).
Columns: PAN (input) | CASSI (input) | backbone | + ours | ... | ADRNN-XST | ADRNN-XST + ours; "+ ours" is the panel to its left
with our update (isotropic + template, no projection).  ADRNN-XST and L-Net are not among our calibrated backbones and
borrow the DAUHST template (run_x8c.sh).
  indoor 4  : DAUHST, MST (released), GAP-TV (training-free), ADRNN-XST
  outdoor 1 : RDLUF-MixS2, L-Net (released), GAP-TV, ADRNN-XST
Pseudo-RGB with Gaussian weights at 610 / 550 / 470 nm, each panel scaled by its own 99.5th percentile.
Run (LRDUN root on 66): python ../experiments/probeFZ/fz_x8_fig_2scenes.py <real_dir> [nogaptv]"""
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
GAPTV = len(sys.argv) > 2 and sys.argv[2] == "gaptv"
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
FULL = {"RDLUF": "RDLUF-MixS2", "L-Net": "\u03bb-net"}
GT = {"meas_indoor04": "x8b_outputs_scenei4", "meas_outdoor01": "x8b_outputs_sceneo1"}
AD = {"meas_indoor04": ("x8_outputs_adrnn_in", "ADRNN_a_1028"), "meas_outdoor01": ("x8_outputs_adrnn_out", "ADRNN_outdoor")}
HEAD = ["Input (CASSI)", "Input (PAN)", "DAUHST / RDLUF-MixS2", "MST / \u03bb-net", "GAP-TV", "ADRNN-XST", "Ours"]
NCOL = len(HEAD)


def norm(img):
    return np.clip(img / np.percentile(img, 99.5), 0, 1)


def place(ax, img, box, corner, iwf):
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


import matplotlib.patheffects as pe  # noqa: E402
plt.rcParams.update({"font.size": 7, "font.family": "STIXGeneral", "mathtext.fontset": "stix"})
Wd = 174.6 / 25.4
R0, R1, C0, C1 = ROWS[0]["crop"]
ph = Wd / NCOL * (R1 - R0) / (C1 - C0)
top, gap = 0.14, 0.03
H = top + ph * len(ROWS) + gap * (len(ROWS) - 1)
fig, ax = plt.subplots(len(ROWS), NCOL, figsize=(Wd, H), squeeze=False)
for i, row in enumerate(ROWS):
    m = sio.loadmat(f"{D}/{row['meas']}.mat", variable_names=["panInput", "cassiInput"])
    R0, R1, C0, C1 = row["crop"]
    box = (row["zoom"][0] - R0, row["zoom"][1] - C0, row["zoom"][2], row["zoom"][3])

    def rgb(f, key, cube=None):
        x = (torch.load(f"{D}/{f}.pt")[key] if cube is None else cube).float().numpy()[:, R0:R1, C0:C1]
        return norm(np.einsum("rc,chw->hwr", Wt, x))
    cas = norm(m["cassiInput"][R0:R1, C0:C1 + 39])
    cas = np.asarray(Image.fromarray((cas * 255).astype(np.uint8)).resize((C1 - C0, R1 - R0), Image.LANCZOS)) / 255.0
    (fa, ka, na), (fb, kb, nb) = row["bbs"][0], row["bbs"][1]
    na, nb = FULL.get(na, na), FULL.get(nb, nb)
    panels = [(np.repeat(cas[..., None], 3, 2), None),
              (np.repeat(norm(m["panInput"][R0:R1, C0:C1])[..., None], 3, 2), None),
              (rgb(fa, ka), None), (rgb(fb, kb), None),
              (rgb(GT[row["meas"]], "GAP-TV"), None), (rgb(*AD[row["meas"]]), None),
              (rgb(fa, f"{ka} + {T}"), None)]
    for k, (img, inner) in enumerate(panels):
        a = ax[i, k]
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
        place(a, img, box, row["corner"], row["iw"])
        if i == 0 and HEAD[k]:
            a.set_title(HEAD[k], fontsize=7, pad=1.5)
        if inner:
            a.text(0.04, 0.04 if row["corner"][0] == "t" else 0.27, inner, transform=a.transAxes, color="white",
                   fontsize=7, ha="left", va="bottom", path_effects=[pe.withStroke(linewidth=1.5, foreground="black")])
plt.subplots_adjust(left=0.002, right=0.998, top=1 - top / H, bottom=0.002, wspace=0.02, hspace=gap / ph)
plt.savefig(f"{D}/fz_fig_real_crop_v4.pdf", dpi=300)
plt.savefig(f"{D}/fz_fig_real_crop_v4.png", dpi=300)
print("ok", round(H * 25.4, 1), "mm tall")
