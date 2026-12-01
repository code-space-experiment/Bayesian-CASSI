"""FZ X8-D (2026-10-31): training-free fusion rival on the real dual-camera scenes of Fig. 1.
Component substitution (GSA-type global regression, fz_common.cs_inject with the measured PAN response) applied to the
same released reconstructions that Fig. 1 updates, in the same scale (PAN gain a fitted against the reconstruction, as in
fz_x8_real.py).  Also recomputes the CASSI / PAN relative residuals of the reconstruction, our update (isotropic +
template, no projection, rows of fz_x8_real.py) and the substitution, for the supplement table.
Run (LRDUN root on 66): python ../experiments/probeFZ/fz_x8_cs.py <real_dir> -> results/FZ/x8_cs.json,
<real_dir>/x8_cs_outputs.pt (key "<file>/<backbone> + component substitution")."""
import json
import sys

import numpy as np
import scipy.io as sio
import torch

D = sys.argv[1]
dev = "cuda" if torch.cuda.is_available() else "cpu"
NC, STEP = 40, 1
T = "isotropic + template"
RUNS = [("meas_indoor04", "x8_outputs", "DAUHST"), ("meas_indoor04", "x8_outputs_mst", "MST"),
        ("meas_indoor04", "x8_outputs_adrnn_in", "ADRNN_a_1028"),
        ("meas_outdoor01", "x8_outputs_rdluf_out", "RDLUF"), ("meas_outdoor01", "x8_outputs_lnet_out", "LNET"),
        ("meas_outdoor01", "x8_outputs_adrnn_out", "ADRNN_outdoor")]


def loadmat(f):
    try:
        d = sio.loadmat(f)
        return {k: v for k, v in d.items() if not k.startswith("__")}
    except NotImplementedError:
        import h5py
        h = h5py.File(f, "r")
        return {k: np.array(h[k]) for k in h.keys()}


def t(a):
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)


res, outs = {}, {}
for meas, f, bb in RUNS:
    m = loadmat(f"{D}/{meas}.mat")
    y, p, Mk = t(m["cassiInput"]), t(m["panInput"]), t(m["Mask"]).permute(2, 0, 1)
    w = t(m["cameraSpectralResponse"].ravel())
    rows = torch.load(f"{D}/{f}.pt")
    x0 = rows[bb].float().to(dev)
    H, W = x0.shape[1:]

    def Phi(x):
        out = torch.zeros(H, W + (NC - 1) * STEP, device=dev)
        for c in range(NC):
            out[:, STEP * c:STEP * c + W] += Mk[c, :, STEP * c:STEP * c + W] * x[c]
        return out

    def met(x):
        yx = Phi(x)
        bx = float((yx * y).sum() / (yx * yx).sum())
        px = torch.einsum("c,chw->hw", w, x)
        ax = float((px * p).sum() / (px * px).sum())
        return dict(cassi_rel_resid=float((y - bx * yx).norm() / y.norm()),
                    pan_rel_resid=float((p - ax * px).norm() / p.norm()))

    pp = torch.einsum("c,chw->hw", w, x0)
    a = float((pp * p).sum() / (pp * pp).sum())
    g = p / a
    xc = (x0.reshape(NC, -1) - x0.reshape(NC, -1).mean(1, keepdim=True)).double()
    ic = (pp.reshape(1, -1) - pp.mean()).double()
    B = (xc @ ic.t() / (ic @ ic.t())).float()                       # [NC, 1] = Cov(x0, w^T x0) / Var(w^T x0)
    xcs = x0 + B[:, :, None] * (g - pp)[None]
    key = f"{f}/{bb}"
    outs[f"{key} + component substitution"] = xcs.half().cpu()
    res[key] = {"backbone": met(x0), "component substitution": met(xcs), "ours": met(rows[f"{bb} + {T}"].float().to(dev))}
    print(key, {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in res[key].items()}, flush=True)
torch.save(outs, f"{D}/x8_cs_outputs.pt")
json.dump(res, open("../results/FZ/x8_cs.json", "w"), indent=1)
