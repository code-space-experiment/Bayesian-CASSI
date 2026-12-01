"""Supplement figure: real dual-camera scenes of ADRNN-XST with the training-free GAP-TV reconstructor, one row per
scene: CASSI (input) | PAN (input) | GAP-TV (CASSI) | GAP-TV + ours (CASSI + PAN).  Full width; pseudo-RGB with
Gaussian weights at 610 / 550 / 470 nm, each panel scaled by its own 99.5th percentile.
Run (LRDUN root on 66): python ../experiments/probeFZ/fz_x8_supp_fig.py <real_dir> 1,2,3,i5,o2,o3,o4,o5"""
import sys

import matplotlib
import numpy as np
import scipy.io as sio
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D, SC = sys.argv[1], sys.argv[2].split(",")
LAM = np.array([463, 466, 470, 473, 477, 479, 481, 485, 490, 493, 495, 501, 505, 509, 513, 517, 522, 526, 530, 535, 541,
                546, 550, 553, 559, 563, 570, 575, 582, 589, 596, 607, 613, 618, 627, 637, 648, 659, 671, 684], float)
Wt = np.stack([np.exp(-0.5 * ((LAM - c) / 25) ** 2) for c in (610, 550, 470)])
Wt /= Wt.sum(1, keepdims=True)
COLS = ["CASSI (input)", "PAN (input)", "GAP-TV (CASSI)", "GAP-TV + ours (CASSI + PAN)"]


def label(tok):
    return f"Outdoor {int(tok[1:])}" if tok[0] == "o" else f"Indoor {int(tok.lstrip('i'))}"


def meas(tok):
    kind, n = ("outdoor", int(tok[1:])) if tok[0] == "o" else ("indoor", int(tok.lstrip("i")))
    return f"{D}/meas_{kind}{n:02d}.mat"


plt.rcParams.update({"font.size": 7, "font.family": "serif"})
Wd = 174.6 / 25.4
fig, ax = plt.subplots(len(SC), 4, figsize=(Wd, Wd / 4 * 0.69 * len(SC) + 0.25), squeeze=False)
for r, tok in enumerate(SC):
    O = torch.load(f"{D}/x8b_outputs_scene{tok}.pt")
    m = sio.loadmat(meas(tok), variable_names=["panInput", "cassiInput"])
    rr, cc = slice(12, 980), slice(12, 1524)          # same border crop for every panel (GAP-TV edge artifacts, PAN dark rows)
    imgs = [np.repeat(m["cassiInput"][rr, 12:1563][..., None], 3, 2), np.repeat(m["panInput"][rr, cc][..., None], 3, 2),
            np.einsum("rc,chw->hwr", Wt, O["GAP-TV"].float().numpy()[:, rr, cc]),
            np.einsum("rc,chw->hwr", Wt, O["GAP-TV + isotropic + template"].float().numpy()[:, rr, cc])]
    for k, img in enumerate(imgs):
        a = ax[r, k]
        a.imshow(np.clip(img / np.percentile(img, 99.5), 0, 1), interpolation="lanczos", aspect="auto")
        a.set_xticks([])
        a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(False)
        if r == 0:
            a.set_title(COLS[k], fontsize=7, pad=2)
        if k == 0:
            a.set_ylabel(label(tok), fontsize=7)
plt.subplots_adjust(left=0.025, right=0.999, top=1 - 0.25 / (Wd / 4 * 0.69 * len(SC) + 0.25), bottom=0.002,
                    wspace=0.02, hspace=0.03)
plt.savefig(f"{D}/fz_fig_real_supp.pdf", dpi=300)
plt.savefig(f"{D}/fz_fig_real_supp.png", dpi=150)
print("ok")
