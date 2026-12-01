"""T1 (2026-10-23): can the calibration data predict, before any test, how much
the spectral template adds to the frozen-backbone fusion step?  Inference only.

For a backbone B (results/AL/dump_<B>.pt, results/AL/cal_<B>.pt, unchanged) and a camera G (k x 28, rows sum to 1),
per pixel p of KAIST x10 (x* = clip(gt, 0, 1), camera at 40 dB with the noise seeds of probeBB/bb_inputs.py):

prediction (uses vA, vB, KC and the camera noise variance Rg only, no KAIST truth):
    true error covariance assumed S_p = D_p^1/2 KC D_p^1/2,  D_p = diag(vB_p);
    fusion with model M (A: diag vA, B: diag vB, C: S) has gain K_M = M G^T (G M G^T + Rg I)^-1 and expected error
    MSE_M = tr S - 2 tr(K_M G S) + tr(K_M (G S G^T + Rg I) K_M^T);
    predicted dB of C over X = 10 log10(sum_p MSE_X / sum_p MSE_C), per scene, then the scene mean.
measured: ai_calib.fuse (unchanged) with A (vA, K = I), B (vB, K = I), C (vB, KC) on the same noisy camera image;
    PSNR (psnr_paper) differences, scene mean.
also: the diagonal underestimation along the camera, rho = sum_p tr(G S_p G^T) / sum_p tr(G D_p G^T) (predicted) and
    sum_p ||G e_p||^2 / sum_p tr(G D_p G^T) with the actual KAIST errors e = x* - x0 (measured);
    the Gaussian total correlation of the template TC = -1/2 log det KC (nats per pixel).
Run (LRDUN root): python ../experiments/probeNT/t1_predict.py out.json"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, ".")
sys.path.insert(0, "../experiments")
from ai_calib import dev, fuse  # noqa: E402  (unchanged)
from kp_utils import psnr_paper, side_weights  # noqa: E402

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
out_path = sys.argv[1]
GT = torch.load("../results/AI/gt.pt", weights_only=False)
X = GT["kaist"].float().clamp(0, 1).to(dev)
RESP = {"pan": side_weights("pan").to(dev), "rgbG": side_weights("rgb").to(dev),
        "rgbN": torch.from_numpy(np.load("../experiments/probeMM/rgb_ntire_28.npy")).float().to(dev),
        "in2set": side_weights("in2set").to(dev),
        "ms6": torch.from_numpy(np.load("../experiments/probeMM/ms_ntire_28.npy")).float().to(dev)}
CI = {"pan": 0, "rgbG": 1, "rgbN": 2, "in2set": 3}          # bb_inputs.py camera index (seed); ms6 was index 0 of 'more'
BASES = ["DPU", "SSR", "L9", "C4k", "DAUHST", "RDLUF", "MSTPP"]


def pred_mse(d, K, G, Rg, model):
    """d: (P, 28) variances (float64), K: (28, 28), G: (k, 28). Returns sum_p MSE_model and sum_p tr S."""
    sd = d.sqrt()
    U = G[None] * sd[:, None, :]                                    # P, k, 28  (G D^1/2)
    GS = (U @ K) * sd[:, None, :]                                    # P, k, 28  (G S)
    GSG = (U @ K) @ U.transpose(1, 2)                                # P, k, k
    k = G.shape[0]
    I = torch.eye(k, dtype=d.dtype, device=d.device)
    if isinstance(model, str) and model == "C":
        GM, GMG = GS, GSG
    else:
        m = d if isinstance(model, str) else model                  # "B": diag vB; a tensor: diag of that tensor (A)
        GM = G[None] * m[:, None, :]
        GMG = GM @ G.T[None]
    Kg = torch.linalg.solve(GMG + Rg * I, GM).transpose(1, 2)       # P, 28, k   (= M G^T (G M G^T + R)^-1)
    trS = d.sum(1)
    t1 = (Kg * GS.transpose(1, 2)).sum((1, 2))
    t2 = ((Kg @ (GSG + Rg * I)) * Kg).sum((1, 2))
    return float((trS - 2 * t1 + t2).sum()), float(trS.sum())


res = {}
with torch.no_grad():
    for base in BASES:
        D = torch.load(f"../results/AL/dump_{base}.pt", weights_only=False)
        X0 = D["kaist"]["x0"].float().to(dev)
        C = torch.load(f"../results/AL/cal_{base}.pt", weights_only=False)
        vA, vB, KC = C["vA"].to(dev), C["vB"].to(dev), C["KC"].to(dev)
        K64 = KC.double()
        tc = float(-0.5 * torch.logdet(K64))
        rb = res[base] = {"TC_nats": tc, "offdiag_mean": float((K64.sum() - K64.trace()) / (28 * 27))}
        for cam in ["pan", "rgbG", "rgbN", "in2set", "ms6"]:
            G = RESP[cam]
            G64 = G.double()
            ci = CI.get(cam, 0)
            rows = {t: [] for t in ("meas_A", "meas_B", "meas_C", "pred_CA", "pred_CB")}
            num_p = den = num_e = 0.0
            for s in range(3):
                for j in range(len(X)):
                    xg = X[j:j + 1]
                    gc = torch.einsum("kc,nchw->nkhw", G, xg)
                    gen = torch.Generator(device=dev).manual_seed(7000 + 1000 * s + 100 * ci + j)
                    sig = float(gc.pow(2).mean().sqrt()) * 1e-2
                    g = gc + sig * torch.randn(gc.shape, device=dev, generator=gen)
                    Rg = sig ** 2
                    xa = fuse(X0[j:j + 1], vA[j:j + 1], None, G, g, Rg)
                    xb = fuse(X0[j:j + 1], vB[j:j + 1], None, G, g, Rg)
                    xc = fuse(X0[j:j + 1], vB[j:j + 1], KC, G, g, Rg)
                    rows["meas_A"].append(psnr_paper(xa[0], xg[0]))
                    rows["meas_B"].append(psnr_paper(xb[0], xg[0]))
                    rows["meas_C"].append(psnr_paper(xc[0], xg[0]))
                    if s == 0:   # prediction does not depend on the noise draw
                        d = vB[j].permute(1, 2, 0).reshape(-1, 28).double()
                        a = vA[j].permute(1, 2, 0).reshape(-1, 28).double()
                        mC, trS = 0.0, 0.0
                        mA = mB = 0.0
                        for c0 in range(0, d.shape[0], 16384):
                            dd, aa = d[c0:c0 + 16384], a[c0:c0 + 16384]
                            mC += pred_mse(dd, K64, G64, Rg, "C")[0]
                            mB += pred_mse(dd, K64, G64, Rg, "B")[0]
                            mA += pred_mse(dd, K64, G64, Rg, aa)[0]
                            sd = dd.sqrt()
                            U = G64[None] * sd[:, None, :]
                            num_p += float(((U @ K64) @ U.transpose(1, 2)).diagonal(dim1=1, dim2=2).sum())
                            den += float((U * U).sum())
                        e = (xg[0] - X0[j]).permute(1, 2, 0).reshape(-1, 28).double()
                        num_e += float(((e @ G64.T) ** 2).sum())
                        rows["pred_CA"].append(10 * np.log10(mA / mC))
                        rows["pred_CB"].append(10 * np.log10(mB / mC))
            m = {t: float(np.mean(v)) for t, v in rows.items()}
            rb[cam] = dict(meas_CA=m["meas_C"] - m["meas_A"], meas_CB=m["meas_C"] - m["meas_B"],
                           pred_CA=m["pred_CA"], pred_CB=m["pred_CB"], meas_C=m["meas_C"],
                           rho_pred=num_p / den, rho_meas=num_e / den)
            print(f"{base:6s} {cam:7s} C-A meas {rb[cam]['meas_CA']:+.3f} pred {rb[cam]['pred_CA']:+.3f} | "
                  f"C-B meas {rb[cam]['meas_CB']:+.3f} pred {rb[cam]['pred_CB']:+.3f} | rho pred {rb[cam]['rho_pred']:.2f} "
                  f"meas {rb[cam]['rho_meas']:.2f} | C {rb[cam]['meas_C']:.2f}", flush=True)
        print(f"{base:6s} TC {tc:.2f} nats, template off-diagonal mean {rb['offdiag_mean']:.3f}", flush=True)
        json.dump(res, open(out_path, "w"), indent=1)

P = [(res[b][c]["pred_CB"], res[b][c]["meas_CB"], res[b][c]["pred_CA"], res[b][c]["meas_CA"])
     for b in BASES for c in ["pan", "rgbG", "rgbN", "in2set", "ms6"]]
P = np.array(P)
res["summary"] = dict(
    n=len(P),
    r_CB=float(np.corrcoef(P[:, 0], P[:, 1])[0, 1]), mad_CB=float(np.median(np.abs(P[:, 0] - P[:, 1]))),
    r_CA=float(np.corrcoef(P[:, 2], P[:, 3])[0, 1]), mad_CA=float(np.median(np.abs(P[:, 2] - P[:, 3]))))
print("SUMMARY", res["summary"], flush=True)
json.dump(res, open(out_path, "w"), indent=1)
print("DONE", flush=True)
